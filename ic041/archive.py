"""Streaming reader for the navtrain camera archives (gzip tar streams): read once, keep only needed members."""
from __future__ import annotations

import tarfile
import zlib
from typing import Callable, Dict, Iterable, Iterator, Optional, Set, Tuple


def relpath(member_name: str) -> str:
    """Map an archive member name to the metadata path ``<log>/<CAM>/<hash>.jpg``.

    Navtrain members are ``<top>/<log>/<CAM>/<hash>.jpg`` (``navtrain_current_4``, ``current_split_1``, ...).
    Navtest camera members are ``openscene-v1.1/sensor_blobs/test/<log>/<CAM>/<hash>.jpg``. The camera directory
    starts with ``CAM_``; the log name is the path component immediately before it.
    """
    parts = [p for p in member_name.split("/") if p]
    for i, p in enumerate(parts):
        if p.startswith("CAM_") and i >= 1 and i + 1 < len(parts):
            return "/".join(parts[i - 1 :])
    return parts[1] if len(parts) >= 2 else (parts[0] if parts else "")


def scan(fileobj, needed: Optional[Set[str]] = None, handler: Optional[Callable[[str, bytes], None]] = None,
         max_bytes: Optional[int] = None) -> Dict:
    """Stream ``fileobj`` (``tarfile`` mode ``r|gz``). For every regular file whose relative path is in ``needed``
    (all files if None) call ``handler(relpath, data)``. Returns an inventory: logs seen, camera counts, hits.
    A truncated stream (``max_bytes`` reached or partial download) ends the scan without error."""
    logs: Dict[str, int] = {}
    log_order: list = []
    cams: Dict[str, int] = {}
    hits = 0
    n_members = 0
    truncated = False
    try:
        tf = tarfile.open(fileobj=fileobj, mode="r|gz")
        for m in tf:
            n_members += 1
            if not m.isfile():
                continue
            rp = relpath(m.name)
            p = rp.split("/")
            if len(p) >= 3:
                if p[0] not in logs:
                    log_order.append(p[0])
                logs[p[0]] = logs.get(p[0], 0) + 1
                cams[p[1]] = cams.get(p[1], 0) + 1
            if needed is None or rp in needed:
                data = tf.extractfile(m).read() if handler is not None else b""
                if handler is not None:
                    handler(rp, data)
                hits += 1
    except (tarfile.ReadError, EOFError, OSError, zlib.error):
        truncated = True
    return {"n_members": n_members, "logs": sorted(logs), "log_order": log_order, "files_per_log": logs, "camera_counts": cams, "hits": hits,
            "truncated": truncated}


class BoundedStream:
    """File-like wrapper that stops after ``max_bytes`` have been *read* from ``inner``.

    ``bytes`` is the count of bytes actually read (the quantity that is billed to the stream cap).
    Used for Step 0 archive heads, so the caller can close the underlying stream without draining
    a pre-requested range.
    """

    def __init__(self, inner, max_bytes: int):
        self.inner = inner
        self.max_bytes = int(max_bytes)
        self.bytes = 0
        self.hit_max = False

    def read(self, n=-1):
        if self.bytes >= self.max_bytes:
            self.hit_max = True
            return b""
        remain = self.max_bytes - self.bytes
        if n is None or n < 0:
            n = remain
        else:
            n = min(int(n), remain)
        data = self.inner.read(n)
        self.bytes += len(data)
        if self.bytes >= self.max_bytes:
            self.hit_max = True
        return data

    def close(self):
        close = getattr(self.inner, "close", None)
        if close is not None:
            close()

    def finish(self, strict: bool = True):
        """Do not drain the inner stream (that would pull the rest of a range request)."""
        return {"bytes": self.bytes, "sha256": None, "returncode": 0, "stderr": ""}


def _camera_of(rel: str) -> Optional[str]:
    parts = rel.split("/")
    for part in parts:
        if part.startswith("CAM_"):
            return part
    if len(parts) >= 2 and parts[1].startswith("CAM_"):
        return parts[1]
    return None


def scan_until_cameras(fileobj, needed=("CAM_F0", "CAM_L0", "CAM_R0"),
                       max_bytes: Optional[int] = None, handler: Optional[Callable[[str, bytes], None]] = None,
                       bytes_fn: Optional[Callable[[], int]] = None, min_per_camera: int = 1,
                       stop_fn: Optional[Callable[[], Optional[str]]] = None) -> Dict:
    """Scan a ``tar.gz`` stream until ``min_per_camera`` frames of every camera in ``needed`` have been counted,
    or ``max_bytes`` have been read, whichever comes first. If ``stop_fn`` is given, it is called after each
    regular file is handled; a non-empty string stops the scan and is used as ``stopped_reason`` (and
    ``min_per_camera`` is not used for stopping).

    ``bytes_fn`` returns the number of underlying stream bytes read so far; by default it uses ``fileobj.bytes``
    (as on ``BoundedStream`` or ``CurlStream``) or ``fileobj.tell()``. Members after the stopping condition are
    not read. If ``fileobj`` is not already a ``BoundedStream`` with this cap, it is wrapped so the cap is enforced.

    Returns the usual inventory plus ``first_offset`` (stream bytes when each camera first appeared),
    ``bytes_read``, and ``stopped_reason`` (``needed_frames_stored``, ``max_bytes``, or ``eof``).
    """
    needed = tuple(needed)
    min_per_camera = int(min_per_camera)
    already = getattr(fileobj, "max_bytes", None)
    stream = fileobj if already == max_bytes or max_bytes is None else BoundedStream(fileobj, max_bytes)

    def _pos() -> int:
        if bytes_fn is not None:
            return int(bytes_fn())
        b = getattr(stream, "bytes", None)
        if b is not None:
            return int(b)
        tell = getattr(stream, "tell", None)
        if tell is not None:
            try:
                return int(tell())
            except (OSError, ValueError):
                pass
        return 0

    logs: Dict[str, int] = {}
    log_order: list = []
    cams: Dict[str, int] = {}
    first_offset: Dict[str, int] = {}
    hits = 0
    n_members = 0
    truncated = False
    stopped = "eof"
    try:
        tf = tarfile.open(fileobj=stream, mode="r|gz")
        for m in tf:
            if max_bytes is not None and _pos() >= max_bytes:
                stopped, truncated = "max_bytes", True
                break
            n_members += 1
            if not m.isfile():
                continue
            rp = relpath(m.name)
            cam = _camera_of(rp)
            pth = rp.split("/")
            if len(pth) >= 3:
                if pth[0] not in logs:
                    log_order.append(pth[0])
                logs[pth[0]] = logs.get(pth[0], 0) + 1
                cams[pth[1]] = cams.get(pth[1], 0) + 1
            elif cam is not None:
                cams[cam] = cams.get(cam, 0) + 1
            if cam is not None and cam not in first_offset:
                first_offset[cam] = _pos()
            if handler is not None:
                data = tf.extractfile(m).read()
                handler(rp, data)
                hits += 1
            elif m.size:
                tf.extractfile(m).read()
            if stop_fn is not None:
                why = stop_fn()
                if why:
                    stopped = why
                    break
            elif all(cams.get(c, 0) >= min_per_camera for c in needed):
                stopped = "needed_frames_stored"
                break
        else:
            if getattr(stream, "hit_max", False) or (max_bytes is not None and _pos() >= max_bytes):
                stopped, truncated = "max_bytes", True
            else:
                stopped = "eof"
    except (tarfile.ReadError, EOFError, OSError, zlib.error):
        truncated = True
        if getattr(stream, "hit_max", False) or (max_bytes is not None and _pos() >= max_bytes):
            stopped = "max_bytes"
        elif stop_fn is not None:
            why = stop_fn()
            if why:
                stopped = why
        elif all(cams.get(c, 0) >= min_per_camera for c in needed):
            stopped = "needed_frames_stored"
    return {"n_members": n_members, "logs": sorted(logs), "log_order": log_order, "files_per_log": logs,
            "camera_counts": cams, "hits": hits, "truncated": truncated, "first_offset": first_offset,
            "bytes_read": _pos(), "stopped_reason": stopped,
            "has_needed_cameras": all(c in first_offset or c in cams for c in needed)}
