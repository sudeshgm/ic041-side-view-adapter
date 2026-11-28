"""Environment report for the start of a notebook run: internet, GPU, disk, memory, session timing."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import time
from typing import Dict, Iterable, Optional

URLS = {
    "huggingface": "https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/navsim/navtrain_history_4.tgz",
    "aws_s3": "https://s3.eu-central-1.amazonaws.com/avg-projects-2/navsim/navtrain_history_1.tgz",
    "github": "https://github.com/linhanwang/Drive-JEPA",
}


def head_ok(url: str, timeout: int = 20) -> Dict:
    try:
        r = subprocess.run(["curl", "-sSIL", "--connect-timeout", str(timeout), "-m", str(timeout * 2), "-o", "/dev/null",
                            "-w", "%{http_code} %{size_download}", url], capture_output=True, text=True)
        code = r.stdout.strip().split()[0] if r.stdout.strip() else "000"
        return {"http": code, "ok": code.startswith("2") or code.startswith("3")}
    except Exception as e:  # curl missing, etc.
        return {"http": "error", "ok": False, "error": str(e)}


def gpu_info() -> Dict:
    info: Dict = {"cuda_available": False}
    try:
        import torch
        info["torch"] = torch.__version__
        info["torch_cuda"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            p = torch.cuda.get_device_properties(0)
            info.update(name=p.name, total_memory_gb=round(p.total_memory / 2**30, 2), count=torch.cuda.device_count(),
                        capability=f"{p.major}.{p.minor}")
    except Exception as e:
        info["error"] = str(e)
    return info


def disk_info(paths: Iterable[str]) -> Dict:
    out = {}
    for p in paths:
        if os.path.exists(p):
            u = shutil.disk_usage(p)
            out[p] = {"free_gb": round(u.free / 1e9, 1), "total_gb": round(u.total / 1e9, 1)}
    return out


def mem_info() -> Dict:
    try:
        d = {}
        for line in open("/proc/meminfo"):
            if line.startswith(("MemTotal", "MemAvailable")):
                k, v = line.split(":"); d[k] = round(int(v.split()[0]) / 1e6, 1)
        return {"mem_total_gb": d.get("MemTotal"), "mem_available_gb": d.get("MemAvailable")}
    except OSError:
        return {}


def env_report(disk_paths=("/kaggle/working", "/kaggle/temp", "/tmp", "."), check_internet: bool = True,
               session_seconds: Optional[int] = None) -> Dict:
    rep = {
        "start_time_epoch": time.time(), "start_time_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
        "python": platform.python_version(), "platform": platform.platform(), "cpu_count": os.cpu_count(),
        "kaggle_env": {k: v for k, v in os.environ.items() if k.startswith("KAGGLE_") and "KEY" not in k and "TOKEN" not in k and "SECRET" not in k},
        "session_seconds_budget": session_seconds, "gpu": gpu_info(), "disk": disk_info(disk_paths), "memory": mem_info(),
    }
    if check_internet:
        rep["internet"] = {k: head_ok(u) for k, u in URLS.items()}
        rep["internet_ok"] = bool(rep["internet"]["huggingface"]["ok"] and rep["internet"]["github"]["ok"])  # aws_s3 is informational
    return rep
