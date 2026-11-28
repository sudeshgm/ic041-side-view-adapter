"""Streaming verification: curl exit code, byte count against the server's size, published checksum."""
from pathlib import Path
import hashlib
import pytest

from ic041 import netstream as N
from synth_job1 import serve


@pytest.fixture(autouse=True)
def fast_retries(monkeypatch):
    monkeypatch.setattr(N, "DEFAULT_RETRY", 0)
    monkeypatch.setattr(N, "DEFAULT_RETRY_DELAY", 1)


def _blob(tmp_path, n=2_000_000):
    d = tmp_path / "srv"; d.mkdir()
    data = (bytes(range(256)) * (n // 256 + 1))[:n]
    (d / "a.bin").write_bytes(data)
    return d, data


def test_nonzero_curl_exit_is_raised(tmp_path):
    s = N.CurlStream("file:///nonexistent/never.tgz")
    with pytest.raises(N.CurlError) as e:
        s.finish()
    assert e.value.info["returncode"] == 37
    s2 = N.CurlStream("file:///nonexistent/never.tgz")
    assert s2.finish(strict=False)["returncode"] == 37


def test_cut_stream_exit_code_and_size_mismatch(tmp_path):
    d, data = _blob(tmp_path)
    with serve(d, cut=-1) as S:
        head = N.head_info(S.url + "/a.bin")
        assert head["size"] == len(data) and head["sha256"] == hashlib.sha256(data).hexdigest()
        s = N.CurlStream(S.url + "/a.bin")
        with pytest.raises(N.CurlError) as e:
            s.finish()
        assert e.value.info["returncode"] != 0 and e.value.info["bytes"] < len(data)
        v = N.verify(e.value.info, head, False, str(e.value))
        assert not v["verified"] and not v["size_ok"]


def test_retry_all_errors_duplicates_prefix_and_is_detected(tmp_path, monkeypatch):
    """curl retried to a pipe re-sends the prefix with exit code 0: only the byte count shows it."""
    monkeypatch.setattr(N, "DEFAULT_RETRY", 2)
    d, data = _blob(tmp_path)
    with serve(d, cut=1) as S:
        head = N.head_info(S.url + "/a.bin")
        s = N.CurlStream(S.url + "/a.bin")
        info = s.finish(strict=False)
    assert info["returncode"] == 0 and info["bytes"] > len(data)
    v = N.verify(info, head, False)
    assert not v["verified"] and not v["size_ok"] and v["sha256_ok"] is False


def test_verified_stream_and_file_scheme(tmp_path):
    d, data = _blob(tmp_path)
    with serve(d) as S:
        head = N.head_info(S.url + "/a.bin")
        s = N.CurlStream(S.url + "/a.bin"); info = s.finish()
    v = N.verify(info, head, False)
    assert v["verified"] and v["sha256_ok"] is True and info["bytes"] == len(data)
    # without a published checksum, the byte count alone decides
    with serve(d, sha_headers=False) as S:
        head = N.head_info(S.url + "/a.bin")
        assert head["sha256"] is None and head["size"] == len(data)
        info = N.CurlStream(S.url + "/a.bin").finish()
    assert N.verify(info, head, False)["verified"]
    h = N.head_info(f"file://{d}/a.bin"); assert h["size"] == len(data)
    # unknown size => never verified
    assert not N.verify(info, {"size": None, "sha256": None}, False)["verified"]
    # a truncated tar stream is never verified, even if the byte count matches
    assert not N.verify(info, head, True)["verified"]


def test_range_stream_returns_prefix(tmp_path):
    d, data = _blob(tmp_path)
    with serve(d, cut=-1) as S:
        s = N.CurlStream(S.url + "/a.bin", 1000)
        got = s.read(1000); s.finish()
    assert got == data[:1000]
