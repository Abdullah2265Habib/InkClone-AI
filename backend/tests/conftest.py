"""Shared pytest fixtures.

Every test runs against a temporary storage directory so the developer's real
profiles and documents are never touched.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

TEST_STORAGE = Path(tempfile.mkdtemp(prefix="inkclone-tests-"))
os.environ["INKCLONE_STORAGE_DIR"] = str(TEST_STORAGE)
# Never write uploaded test PDFs into the developer's real dataset folder.
os.environ["INKCLONE_DATASET_DIR"] = str(TEST_STORAGE / "dataset")
# Tests must not start minutes-long CPU training after each upload.
os.environ["INKCLONE_AUTO_TRAIN_ON_UPLOAD"] = "false"
os.environ["INKCLONE_ENVIRONMENT"] = "test"
os.environ["INKCLONE_OCR_ENGINE"] = "none"
os.environ["INKCLONE_TEACHER_LINES_BUDGET"] = "0"
os.environ["INKCLONE_LOG_LEVEL"] = "WARNING"
os.environ["INKCLONE_SERVE_FRONTEND"] = "false"


@pytest.fixture(scope="session")
def storage_root() -> Path:
    return TEST_STORAGE


@pytest.fixture()
def sample_pdf(tmp_path: Path) -> Path:
    from scripts.make_sample_pdf import build_pdf

    return build_pdf(tmp_path / "sample.pdf")


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient

    from app.context import reset_context
    from app.main import create_app

    reset_context()
    app = create_app()
    with TestClient(app) as test_client:
        yield test_client
    reset_context()
