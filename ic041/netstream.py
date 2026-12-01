"""Streaming download with an exit-code check, byte count and running SHA-256, plus the server's published size/checksum.

Why: a stream that ends early (for example ``curl: (92) HTTP/2 stream ... INTERNAL_ERROR``) looks like a short archive to
the tar reader. Nothing may be scored from an archive whose byte count and (if published) checksum were not verified.

Note on ``--retry-all-errors``: when curl writes to a pipe and retries after part of the body was already written, it
restarts the transfer at byte 0 and writes the prefix again, with exit code 0. The byte count therefore exceeds the
server's size, which the verification detects; the archive is then retried from the start.
"""
from __future__ import annotations

import hashlib
import re
import subprocess
import tempfile
from typing import Dict, List, Optional


class CurlError(RuntimeError):
    def __init__(self, msg: str, info: Optional[Dict] = None):
        super().__init__(msg)
        self.info = info or {}


DEFAULT_RETRY = 5          # curl --retry (used with --retry-all-errors)
DEFAULT_RETRY_DELAY = 5    # seconds


def curl_args(retry: Optional[int] = None, retry_delay: Optional[int] = None) -> List[str]:
    retry = DEFAULT_RETRY if retry is None else retry
    retry_delay = DEFAULT_RETRY_DELAY if retry_delay is None else retry_delay
    return ["curl", "-sS", "-L", "--http1.1", "--connect-timeout", "30", "--retry", str(retry), "--retry-all-errors",
            "--retry-delay", str(retry_delay)]


_SHA = re.compile(r"^[0-9a-f]{64}$")


def head_info(url: str, retry: Optional[int] = None, retry_delay: Optional[int] = None, timeout: int = 180) -> Dict:
    """HEAD request following redirects. ``size``: the Hub's ``X-Linked-Size`` if present, else the final response's
    Content-Length. ``sha256``: the Hub's ``X-Linked-ETag`` (the LFS SHA-256) if it is a 64-hex string, else None."""
    r = subprocess.run(curl_args(retry, retry_delay) + ["-I", url], capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise CurlError(f"HEAD failed (curl exit {r.returncode}): {r.stderr.strip()[-200:]}", {"returncode": r.returncode})
    blocks = [b for b in re.split(r"\r?\n\r?\n", r.stdout.strip()) if b.strip()]
    hdrs: List[Dict[str, str]] = []
    for b in blocks:
        d = {}
        for line in b.splitlines():
            if ":" in line and not line.upper().startswith("HTTP/"):
                k, v = line.split(":", 1)
                d[k.strip().lower()] = v.strip()
        hdrs.append(d)
    last = hdrs[-1] if hdrs else {}
    linked = next((h["x-linked-size"] for h in hdrs if "x-linked-size" in h), None)
    etag = next((h["x-linked-etag"].strip('"') for h in hdrs if "x-linked-etag" in h), None)
    cl = last.get("content-length")
    size = int(linked) if linked and linked.isdigit() else (int(cl) if cl and cl.isdigit() else None)
    return {"size": size, "content_length_last": int(cl) if cl and cl.isdigit() else None,
            "sha256": etag if etag and _SHA.match(etag) else None}


class CurlStream:
    """File-like stdout of a curl process. ``finish()`` drains the rest, then checks the exit code."""

    def __init__(self, url: str, nbytes: Optional[int] = None, retry: Optional[int] = None, retry_delay: Optional[int] = None):
        cmd = curl_args(retry, retry_delay) + (["-r", f"0-{int(nbytes) - 1}"] if nbytes else []) + [url]
        self._err = tempfile.TemporaryFile()
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=self._err, bufsize=1 << 20)
        self.bytes = 0
        self._sha = hashlib.sha256()

    def read(self, n: int = -1) -> bytes:
        data = self.proc.stdout.read(n) if n is not None and n >= 0 else self.proc.stdout.read()
        self.bytes += len(data)
        self._sha.update(data)
        return data

    def _stderr(self) -> str:
        try:
            self._err.seek(0)
            return self._err.read().decode(errors="replace")[-500:]
        except (OSError, ValueError):
            return ""

    def finish(self, strict: bool = True) -> Dict:
        """Drain the stream, wait for curl and return {bytes, sha256, returncode, stderr}; raise CurlError on a non-zero
        exit code when ``strict``."""
        while self.read(1 << 22):
            pass
        rc = self.proc.wait()
        info = {"bytes": self.bytes, "sha256": self._sha.hexdigest(), "returncode": rc, "stderr": self._stderr()}
        self.close()
        if strict and rc != 0:
            raise CurlError(f"curl exit {rc}: {info['stderr'].strip()[-200:]}", info)
        return info

    def snapshot(self) -> Dict:
        return {"bytes": self.bytes, "sha256": self._sha.hexdigest(), "returncode": self.proc.poll(), "stderr": self._stderr()}

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                self.proc.kill()
            self.proc.wait()
            self.proc.stdout.close()
        except (OSError, ValueError):
            pass
        try:
            self._err.close()
        except OSError:
            pass


def verify(info: Dict, head: Dict, truncated: bool, curl_error: Optional[str] = None) -> Dict:
    """Verification record: byte count equals the server's size, checksum equals the published one if there is one."""
    size_ok = head.get("size") is not None and info["bytes"] == head["size"]
    sha_ok = None if head.get("sha256") is None else (info["sha256"] == head["sha256"])
    return {"bytes": info["bytes"], "expected_size": head.get("size"), "size_ok": bool(size_ok),
            "expected_sha256": head.get("sha256"), "sha256": info["sha256"], "sha256_ok": sha_ok,
            "returncode": info.get("returncode"), "curl_error": curl_error, "tar_truncated": bool(truncated),
            "verified": bool(curl_error is None and size_ok and sha_ok is not False and not truncated)}


class StreamLimitExceeded(CurlError):
    """A further attempt would bill past the job stream cap; retried bytes so far are in ``billed``."""

    def __init__(self, msg: str, billed: int, info: Optional[Dict] = None):
        super().__init__(msg, info)
        self.billed = int(billed)


def _curl_download(url: str, dest, retry: int = 0, retry_delay: int = 0) -> Dict:
    """Write ``url`` to ``dest`` with HTTP/1.1 curl (``--retry`` left to the caller; Job 3 uses 0)."""
    dest = dest if hasattr(dest, "write_bytes") else __import__("pathlib").Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        dest.unlink()
    cmd = curl_args(retry=retry, retry_delay=retry_delay) + ["-o", str(dest), url]
    r = subprocess.run(cmd, capture_output=True)
    nbytes = dest.stat().st_size if dest.is_file() else 0
    digest = None
    if dest.is_file():
        h = hashlib.sha256()
        with open(dest, "rb") as f:
            while True:
                b = f.read(1 << 20)
                if not b:
                    break
                h.update(b)
        digest = h.hexdigest()
    return {
        "returncode": r.returncode,
        "bytes": nbytes,
        "sha256": digest,
        "stderr": (r.stderr or b"").decode(errors="replace")[-500:],
        "cmd": cmd,
    }


def download_verified(
    url: str,
    dest,
    expected_size: Optional[int] = None,
    expected_sha256: Optional[str] = None,
    already_streamed: int = 0,
    cap: Optional[int] = None,
    reserved_after: int = 0,
    max_attempts: int = 3,
) -> Dict:
    """Download one asset with the verified curl path.

    HTTP/1.1, curl exit 0, byte count equal to ``expected_size`` when it is set, SHA-256 equal to
    ``expected_sha256`` when pinned (otherwise the digest is recorded, not compared). At most
    ``max_attempts`` tries; every attempt's bytes are billed. A try is not started if
    ``already_streamed + billed + expected_size + reserved_after`` would exceed ``cap``.
    """
    from pathlib import Path as _Path

    dest = _Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    billed = 0
    attempts: List[Dict] = []
    last: Optional[Dict] = None
    need = (0 if expected_size is None else int(expected_size)) + int(reserved_after or 0)
    for attempt in range(1, int(max_attempts) + 1):
        if cap is not None and already_streamed + billed + need > cap:
            raise StreamLimitExceeded(
                f"a further attempt of {dest.name} would bill {need} B more "
                f"(already streamed {already_streamed + billed} B) and exceed the {cap} byte cap",
                billed,
                {"bytes": billed, "attempts": attempts, "reason": "stream_limit"},
            )
        part = dest.with_name(dest.name + f".part{attempt}")
        info = _curl_download(url, part, retry=0, retry_delay=0)
        billed += int(info["bytes"])
        rec = dict(info)
        rec["attempt"] = attempt
        attempts.append(rec)
        last = info
        curl_error = None if info["returncode"] == 0 else (info.get("stderr") or f"curl exit {info['returncode']}")
        if expected_size is None:
            size_ok = info["returncode"] == 0
            sha_ok = None if expected_sha256 is None else (info["sha256"] == expected_sha256)
            verified = bool(curl_error is None and size_ok and sha_ok is not False)
        else:
            v = verify(info, {"size": expected_size, "sha256": expected_sha256}, False, curl_error)
            verified = bool(v["verified"])
        if verified:
            if dest.exists():
                dest.unlink()
            part.replace(dest)
            return {
                "bytes": billed,
                "sha256": info["sha256"],
                "attempts": attempt,
                "verified": True,
                "size": info["bytes"],
                "cmd": info.get("cmd"),
            }
        if part.exists():
            part.unlink()
    raise CurlError(
        f"download of {url} failed after {max_attempts} attempts "
        f"(last exit {None if last is None else last.get('returncode')})",
        {"bytes": billed, "attempts": attempts, "sha256": None if last is None else last.get("sha256")},
    )
