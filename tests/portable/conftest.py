"""Make the bundle's pure modules importable outside ChimeraX.

src/__init__.py imports chimerax, so the package is registered as "cxngff" with its
path set and its __init__ never run; store.py and ngff.py then import normally
(ngff.py's relative import of store resolves to cxngff.store).
"""

import sys
import types
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src"

if "cxngff" not in sys.modules:
    pkg = types.ModuleType("cxngff")
    pkg.__path__ = [str(SRC)]
    sys.modules["cxngff"] = pkg


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _no_shared_cache_by_default(monkeypatch, tmp_path):
    """The shared scratch cache is on by default (cache.cache_status), and on a lab machine its
    folder exists: a test must never write there. Two guards: the default folder is a folder that
    does not exist, and NGFF_CACHE_DIR is empty (which turns the cache off). Tests that want a
    cache set NGFF_CACHE_DIR to a folder under tmp_path."""
    from cxngff import cache

    monkeypatch.setattr(cache, "DEFAULT_CACHE_DIR", str(tmp_path / "no-default-cache"))
    monkeypatch.setenv("NGFF_CACHE_DIR", "")


@pytest.fixture(autouse=True)
def _no_lab_credentials_by_default(monkeypatch, tmp_path):
    """The lab-wide read-only credentials file exists on Argus: a test must never read it. The
    default path is one that does not exist and its variable is unset. Tests that want the lab
    file set CHIMERAX_NGFF_S3_SHARED_CREDENTIALS (or patch the default) to a file in tmp_path."""
    from cxngff import s3

    monkeypatch.setattr(s3, "DEFAULT_SHARED_CREDENTIALS", str(tmp_path / "no-lab-credentials"))
    monkeypatch.delenv("CHIMERAX_NGFF_S3_SHARED_CREDENTIALS", raising=False)


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    """The AWS environment of the cache tests (fake keys, no config files, no cache variables).
    Not autouse: test_cache.py and test_cache_shared.py ask for it with pytestmark."""
    from cachekit import ACCESS, SECRET, _reset

    for name in (
        "AWS_ENDPOINT_URL_S3",
        "AWS_SESSION_TOKEN",
        "AWS_PROFILE",
        "AWS_REGION",
        "AWS_DEFAULT_REGION",
        "CHIMERAX_NGFF_S3_TIMEOUT",
        "CHIMERAX_NGFF_S3_CONNECTIONS",
        "CHIMERAX_NGFF_S3_CA_BUNDLE",
        "NGFF_CACHE_DIR",
        "NGFF_CACHE_FILL_CONNECTIONS",
        "NGFF_CACHE_FILL_PROCS",
        "NGFF_CACHE_DEFER_MB",
        "NGFF_CACHE_MAX_GB",
        "NGFF_CACHE_MAX_DAYS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-aws-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-aws-credentials"))
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", ACCESS)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", SECRET)
    _reset()
    yield
    _reset()


@pytest.fixture
def bucket(tmp_path):
    root = tmp_path / "bucket"
    root.mkdir()
    return root


@pytest.fixture
def server(bucket, monkeypatch):
    from cachekit import ACCESS, BUCKET, SECRET
    from s3standin import S3StandIn

    srv = S3StandIn(bucket, bucket=BUCKET, access_key=ACCESS, secret_key=SECRET).start()
    monkeypatch.setenv("AWS_ENDPOINT_URL", srv.endpoint)
    yield srv
    srv.stop()


@pytest.fixture
def cdir(tmp_path, monkeypatch):
    """The mirror is on, in tmp_path/cache; fill workers: 8."""
    path = tmp_path / "cache"
    monkeypatch.setenv("NGFF_CACHE_DIR", str(path))
    monkeypatch.setenv("NGFF_CACHE_FILL_CONNECTIONS", "8")
    return path


@pytest.fixture(params=["child", "inproc"])
def engine(request, monkeypatch):
    """Which fill engine a test runs on: the child processes (the default) or the in-process
    engine (NGFF_CACHE_FILL_PROCS=0, which is also the fallback when a child cannot start)."""
    monkeypatch.setenv("NGFF_CACHE_FILL_PROCS", "2" if request.param == "child" else "0")
    return request.param
