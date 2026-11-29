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
