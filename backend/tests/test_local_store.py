"""Local filesystem store behaviour."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.core.errors import ConflictError, NotFoundError, StorageError
from app.store.local_store import LocalStore


def test_profile_lifecycle_round_trip(tmp_path: Path) -> None:
    store = LocalStore(tmp_path / "storage")
    profile = store.create_profile("  Notes  ")
    assert profile["name"] == "Notes"
    assert profile["status"] == "draft"
    assert (tmp_path / "storage" / "profiles" / profile["id"] / "profile.json").exists()

    profile["status"] = "ready"
    store.save_profile(profile)
    reloaded = store.get_profile(profile["id"])
    assert reloaded["status"] == "ready"
    assert [item["id"] for item in store.list_profiles()] == [profile["id"]]

    store.delete_profile(profile["id"])
    with pytest.raises(NotFoundError):
        store.get_profile(profile["id"])


def test_profile_name_validation(tmp_path: Path) -> None:
    store = LocalStore(tmp_path / "storage")
    with pytest.raises(ConflictError):
        store.create_profile("   ")


def test_invalid_identifier_rejected(tmp_path: Path) -> None:
    store = LocalStore(tmp_path / "storage")
    with pytest.raises(NotFoundError):
        store.get_profile("../escape")
    with pytest.raises(NotFoundError):
        store.get_profile("prf_../../etc")


def test_job_records_and_recovery(tmp_path: Path) -> None:
    store = LocalStore(tmp_path / "storage")
    profile = store.create_profile("Jobs")
    job = store.create_job(kind="build", profile_id=profile["id"])
    job["status"] = "running"
    store.save_job(job)

    assert store.recover_interrupted_jobs() == 1
    recovered = store.get_job(job["id"])
    assert recovered["status"] == "failed"
    assert "stopped" in recovered["error"]

    store.delete_profile(profile["id"])
    with pytest.raises(NotFoundError):
        store.get_job(job["id"])


def test_corrupt_record_raises_storage_error(tmp_path: Path) -> None:
    store = LocalStore(tmp_path / "storage")
    profile = store.create_profile("Corrupt")
    path = tmp_path / "storage" / "profiles" / profile["id"] / "profile.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(StorageError):
        store.get_profile(profile["id"])


def test_settings_defaults_and_updates(tmp_path: Path) -> None:
    store = LocalStore(tmp_path / "storage")
    settings = store.get_settings_doc()
    assert settings["default_page_size"] in {"A4", "LETTER"}
    updated = store.save_settings_doc({"default_seed": 99})
    assert updated["default_seed"] == 99
    assert store.get_settings_doc()["default_seed"] == 99


def test_purge_all_keeps_models(tmp_path: Path) -> None:
    store = LocalStore(tmp_path / "storage")
    profile = store.create_profile("Purge")
    store.create_generated({"id": "gdoc_1234567890", "profile_id": profile["id"]})
    store.purge_all()
    assert store.list_profiles() == []
    assert store.list_generated() == []
