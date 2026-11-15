"""Application service container (local single-process instance)."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from functools import lru_cache

from app.core.config import Settings, get_settings
from app.services.jobs import JobRunner
from app.services.storage import Storage
from app.store.local_store import LocalStore


@dataclass
class AppContext:
    settings: Settings
    storage: Storage
    store: LocalStore
    jobs: JobRunner


@lru_cache(maxsize=1)
def get_context() -> AppContext:
    settings = get_settings()
    storage = Storage(settings.storage_dir)
    store = LocalStore(settings.storage_dir)
    store.recover_interrupted_jobs()
    jobs = JobRunner(store, settings)
    return AppContext(settings=settings, storage=storage, store=store, jobs=jobs)


def reset_context() -> None:
    if get_context.cache_info().currsize:
        with contextlib.suppress(Exception):
            get_context().jobs.shutdown()
    get_context.cache_clear()
