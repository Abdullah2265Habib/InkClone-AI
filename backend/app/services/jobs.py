"""Background job execution for preprocessing and document generation.

Jobs are persisted as JSON records so the UI can poll status after reloads.
On startup, interrupted jobs are marked failed instead of leaving the UI
spinning forever.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from app.core.config import Settings
from app.core.errors import AppError
from app.core.logging import get_logger
from app.store.local_store import LocalStore, utcnow_iso

logger = get_logger(__name__)

ProgressCallback = Callable[[float, str], None]


class JobRunner:
    def __init__(self, store: LocalStore, settings: Settings) -> None:
        self.store = store
        self.settings = settings
        self._executor = ThreadPoolExecutor(
            max_workers=settings.job_workers, thread_name_prefix="inkclone-job"
        )
        self._shutdown = False
        self._lock = threading.Lock()

    def submit(self, job_id: str, work: Callable[[ProgressCallback], dict[str, Any]]) -> None:
        if self._shutdown:
            raise RuntimeError("Job runner is shutting down")
        future = self._executor.submit(self._execute, job_id, work)
        future.add_done_callback(lambda fut: self._on_done(job_id, fut))

    def _on_done(self, job_id: str, future) -> None:
        """Never leave a job stuck in queued/running if the worker itself dies."""
        try:
            error = future.exception()
        except Exception:  # pragma: no cover - cancelled future
            error = None
        if error is not None:
            logger.error(
                "job worker crashed before completion",
                exc_info=(type(error), error, error.__traceback__),
                extra={"job_id": job_id},
            )
            self._fail(
                job_id,
                "Processing failed unexpectedly. Check the server log for details, "
                "then retry. Your uploaded file is still available.",
            )

    def _execute(self, job_id: str, work: Callable[[ProgressCallback], dict[str, Any]]) -> None:
        try:
            job = self.store.get_job(job_id)
            job["status"] = "running"
            job["started_at"] = utcnow_iso()
            job["stage"] = "Starting"
            job["progress"] = 0.01
            self.store.save_job(job)
        except Exception:
            logger.exception("could not start job", extra={"job_id": job_id})
            self._fail(job_id, "The background job could not be started.")
            return
        last_write = 0.0
        last_stage = ""

        def progress(value: float, stage: str) -> None:
            nonlocal last_write, last_stage
            now = time.monotonic()
            clamped = max(0.0, min(0.99, float(value)))
            if now - last_write < 0.25 and stage == last_stage:
                return
            last_write = now
            last_stage = stage
            record = self.store.get_job(job_id)
            record["progress"] = round(clamped, 3)
            record["stage"] = stage[:160]
            self.store.save_job(record)

        try:
            result = work(progress) or {}
            job = self.store.get_job(job_id)
            job["status"] = "succeeded"
            job["progress"] = 1.0
            job["stage"] = "Completed"
            job["result"] = result
            job["finished_at"] = utcnow_iso()
            job["error"] = None
            self.store.save_job(job)
            logger.info(
                "job completed", extra={"job_id": job_id, "stage": job.get("kind")}
            )
        except AppError as exc:
            self._fail(job_id, exc.message)
            logger.warning("job failed: %s", exc.message, extra={"job_id": job_id})
        except Exception:  # noqa: BLE001 - boundary must never crash the worker
            logger.exception("job crashed", extra={"job_id": job_id})
            self._fail(
                job_id,
                "Processing failed unexpectedly. Check the server log for details, "
                "then retry. Your uploaded file is still available.",
            )

    def _fail(self, job_id: str, message: str) -> None:
        try:
            job = self.store.get_job(job_id)
            job["status"] = "failed"
            job["stage"] = "Failed"
            job["error"] = message[:1000]
            job["finished_at"] = utcnow_iso()
            self.store.save_job(job)
            profile_id = job.get("profile_id")
            if profile_id:
                try:
                    profile = self.store.get_profile(profile_id)
                    if profile.get("status") in {"processing", "uploading"}:
                        profile["status"] = "failed"
                        profile["error"] = message[:500]
                        self.store.save_profile(profile)
                except Exception:  # noqa: BLE001
                    pass
            document_id = job.get("document_id")
            if document_id:
                try:
                    document = self.store.get_generated(document_id)
                    if document.get("status") in {"queued", "generating"}:
                        document["status"] = "failed"
                        document["error"] = message[:500]
                        self.store.save_generated(document)
                except Exception:  # noqa: BLE001
                    pass
        except Exception:  # pragma: no cover - defensive
            logger.exception("could not mark job failed", extra={"job_id": job_id})

    def shutdown(self) -> None:
        self._shutdown = True
        self._executor.shutdown(wait=False, cancel_futures=True)
