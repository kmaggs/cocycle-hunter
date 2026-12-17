"""Verify transient-failure recovery and refusal of corrupt downloads offline."""

import gzip
import hashlib
import io
import time
import urllib.error
import urllib.request

import pytest

from chunter.data_utils import download_verified


def test_verified_fallback(tmp_path, monkeypatch):
    data = b"test payload"
    digest = hashlib.sha256(data).hexdigest()
    dst = tmp_path / "data.bin"
    seen = []

    def fetch(url, timeout):
        seen.append(url)
        assert not dst.exists()
        if url == "first":
            raise urllib.error.HTTPError(url, 504, "timeout", {}, None)
        return io.BytesIO(gzip.compress(data))

    monkeypatch.setattr(urllib.request, "urlopen", fetch)
    monkeypatch.setattr(time, "sleep", lambda _: None)
    for _ in range(2):
        result = download_verified(["first", "second"], dst, digest, uncompress=True)
        assert result.read_bytes() == data
    assert seen == ["first", "second"]


def test_bad_hash_preserves_old_contents(tmp_path, monkeypatch):
    dst = tmp_path / "file"
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: io.BytesIO(b"corrupt"))
    monkeypatch.setattr(time, "sleep", lambda _: None)
    with pytest.raises(RuntimeError):
        download_verified(["source"], dst, "0" * 64)
    assert not dst.exists() and not list(tmp_path.iterdir())
    dst.write_bytes(b"old")
    with pytest.raises(ValueError, match="Existing file"):
        download_verified(["source"], dst, "0" * 64)
    assert dst.read_bytes() == b"old"
