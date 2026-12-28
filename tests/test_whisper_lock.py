"""Lock-scope tests for WhisperBackend.transcribe — the "No model replica" fix.

The defect (#86): transcribe() captured the model via get_model() BEFORE
acquiring self._lock, so the idle sweeper could win the lock in between and
unload() (detaching the CTranslate2 replica) while a job was mid-flight —
the job then ran against a dead model object and raised
"RuntimeError: No model replica is available in this thread".

The fix holds self._lock across the WHOLE operation, revalidates/reloads
the model under the lock, and refreshes last_used at both start and end.

These tests stub _load_sync / _transcribe_sync — no ML deps required —
and drive the async paths through asyncio.run() so no async plugin is
needed.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from talkies.models.whisper import WhisperBackend


class FakeModel:
    """Stand-in for a faster_whisper WhisperModel — identity is what matters."""

    def __init__(self, tag: str) -> None:
        self.tag = tag


def _make_backend(tmp_path: Path) -> WhisperBackend:
    return WhisperBackend(
        model_id="whisper-test",
        repo="org/fake-whisper",
        model_path=tmp_path / "whisper-test",
        device="cpu",
    )


def _patch_sync(backend: WhisperBackend, *, hook=None) -> list[FakeModel]:
    """Stub _load_sync + _transcribe_sync. Returns the load-order list.

    `hook(backend)` runs inside _transcribe_sync — use it to observe lock
    state mid-transcription. The stub also asserts the transcription body
    never runs concurrently with itself (which would mean the lock is not
    held across the operation).
    """
    loaded: list[FakeModel] = []
    state = {"active": 0}

    def fake_load_sync() -> FakeModel:
        model = FakeModel(f"m{len(loaded)}")
        loaded.append(model)
        return model

    def fake_transcribe_sync(model, audio_path, source_lang, task, with_timestamps):
        state["active"] += 1
        try:
            assert state["active"] == 1, "two transcriptions ran concurrently"
            if hook is not None:
                hook(backend)
            return "transcript"
        finally:
            state["active"] -= 1

    backend._load_sync = fake_load_sync  # type: ignore[method-assign]
    backend._transcribe_sync = fake_transcribe_sync  # type: ignore[method-assign]
    return loaded


async def _transcribe(backend: WhisperBackend, audio: str = "/tmp/unused.wav"):
    return await backend.transcribe(
        audio, source_lang="en", target_lang=None, task="asr"
    )


def test_transcribe_holds_lock_for_whole_operation(tmp_path):
    """The backend lock is held while the transcription itself runs."""

    async def scenario() -> None:
        backend = _make_backend(tmp_path)
        lock_states: list[bool] = []

        def observe(b: WhisperBackend) -> None:
            lock_states.append(b._lock.locked())

        _patch_sync(backend, hook=observe)
        result = await _transcribe(backend)
        assert result == "transcript"
        assert lock_states == [True], "lock was not held during transcription"

    asyncio.run(scenario())


def test_transcribe_reloads_evicted_model_inline(tmp_path):
    """Model evicted between load and transcribe → reload happens under the
    lock and the job runs against the NEW model. No dead-model failure."""

    async def scenario() -> None:
        backend = _make_backend(tmp_path)
        loaded = _patch_sync(backend)

        # First job loads the model.
        await _transcribe(backend)
        assert len(loaded) == 1

        # Evict — the sweeper unloaded the model right before the next job.
        await backend.unload()
        assert not backend.loaded()

        # The next job must reload inline and succeed, never raising
        # "No model replica is available in this thread".
        models_seen: list[FakeModel] = []
        real_sync = backend._transcribe_sync

        def spy(model, *args, **kwargs):
            models_seen.append(model)
            return real_sync(model, *args, **kwargs)

        backend._transcribe_sync = spy  # type: ignore[method-assign]
        await _transcribe(backend)

        assert len(loaded) == 2, "evicted model was not reloaded"
        assert models_seen[-1] is loaded[-1], "job ran against a stale model"
        assert backend.loaded()

    asyncio.run(scenario())


def test_unload_cannot_interleave_with_running_job(tmp_path):
    """unload() queued while a job is mid-flight must run only AFTER the job
    finished — the model is never detached out from under a live job."""

    async def scenario() -> None:
        import threading
        import time

        backend = _make_backend(tmp_path)
        loaded = _patch_sync(backend)
        in_transcription = asyncio.Event()
        release = threading.Event()

        real_sync = backend._transcribe_sync

        def blocking_sync(model, *args, **kwargs):
            in_transcription.set()
            deadline = time.monotonic() + 10
            while not release.is_set() and time.monotonic() < deadline:
                time.sleep(0.01)
            return real_sync(model, *args, **kwargs)

        backend._transcribe_sync = blocking_sync  # type: ignore[method-assign]

        job = asyncio.create_task(_transcribe(backend))
        await asyncio.wait_for(in_transcription.wait(), timeout=5)

        # Sweeper fires mid-job: unload() must block on the lock, NOT detach.
        unload_task = asyncio.create_task(backend.unload())
        await asyncio.sleep(0.1)
        assert backend.loaded(), "model was unloaded while a job was mid-flight"
        assert not unload_task.done(), "unload completed during a live job"

        release.set()
        await asyncio.wait_for(job, timeout=5)
        await asyncio.wait_for(unload_task, timeout=5)
        assert not backend.loaded()
        assert len(loaded) == 1, "unload mid-job forced an unexpected reload"

    asyncio.run(scenario())


def test_second_job_queues_and_uses_live_model(tmp_path):
    """Two overlapping jobs serialize through the lock; each runs against the
    resident model object, not a reference captured before queuing."""

    async def scenario() -> None:
        backend = _make_backend(tmp_path)
        loaded = _patch_sync(backend)
        models_seen: list[FakeModel] = []
        real_sync = backend._transcribe_sync

        def spy(model, *args, **kwargs):
            models_seen.append(model)
            return real_sync(model, *args, **kwargs)

        backend._transcribe_sync = spy  # type: ignore[method-assign]

        job_a = asyncio.create_task(_transcribe(backend, "/tmp/a.wav"))
        job_b = asyncio.create_task(_transcribe(backend, "/tmp/b.wav"))
        await asyncio.gather(job_a, job_b)

        assert len(loaded) == 1, "second job reloaded an already-resident model"
        assert models_seen == [
            loaded[0],
            loaded[0],
        ], "a job ran against a model object that was not the resident one"

    asyncio.run(scenario())


def test_last_used_refreshed_at_start_of_job(tmp_path):
    """last_used must be set BEFORE the transcription runs (start-of-job
    refresh) so a long job never looks idle to the sweeper mid-flight."""

    async def scenario() -> None:
        backend = _make_backend(tmp_path)
        seen_secs_ago: list[float | None] = []

        def observe(b: WhisperBackend) -> None:
            seen_secs_ago.append(b.last_used_secs_ago())

        _patch_sync(backend, hook=observe)
        await _transcribe(backend)

        assert seen_secs_ago == [
            pytest.approx(0.0, abs=1.0)
        ], "last_used was not refreshed at start-of-job"
        assert backend.last_used_secs_ago() is not None
        assert backend.last_used_secs_ago() < 5.0

    asyncio.run(scenario())


def test_eviction_during_lock_wait_still_transcribes(tmp_path):
    """The production race replayed: the model is evicted while a job is
    queued on the lock — the job then reloads inline and succeeds instead of
    raising 'No model replica is available in this thread'."""

    async def scenario() -> None:
        backend = _make_backend(tmp_path)
        loaded = _patch_sync(backend)

        # Resident model, as after preload.
        await backend.get_model()
        assert len(loaded) == 1

        # Hold the lock like an in-progress sweeper unload, queue the job
        # behind it, then detach the model — the exact window the old
        # get_model()-then-lock shape lost transcripts in.
        async with backend._lock:
            job = asyncio.create_task(_transcribe(backend))
            await asyncio.sleep(0)  # job is now queued on the lock
            backend._model = None  # sweeper detaches the replica
            backend._last_used = None

        # Lock released → the job must reload inline, never raise.
        await asyncio.wait_for(job, timeout=5)
        assert backend.loaded()
        assert len(loaded) == 2, "job did not reload the evicted model"

    asyncio.run(scenario())
