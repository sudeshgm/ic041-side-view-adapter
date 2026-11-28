#!/usr/bin/env python3
"""Stream an OpenScene metadata tarball (URL or local path) once and keep only the per-log pickles of the logs listed
in a NAVSIM scene-filter YAML. Usage:
  python tools/fetch_navtrain_meta.py --src <url-or-path> --filter-yaml navtrain.yaml --out-dir meta/trainval
"""
import argparse, subprocess, sys, tarfile
from pathlib import Path
import yaml


def extract(fileobj, keep_logs, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    seen = kept = 0
    tf = tarfile.open(fileobj=fileobj, mode="r|gz")
    for m in tf:
        if not (m.isfile() and m.name.endswith(".pkl")):
            continue
        seen += 1
        stem = Path(m.name).stem
        if stem in keep_logs:
            (out_dir / f"{stem}.pkl").write_bytes(tf.extractfile(m).read())
            kept += 1
    return {"pickles_seen": seen, "pickles_kept": kept, "logs_wanted": len(keep_logs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--filter-yaml", required=True); ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    keep = set(yaml.safe_load(open(a.filter_yaml))["log_names"])
    if a.src.startswith("http"):
        p = subprocess.Popen(["curl", "-sSL", "--connect-timeout", "30", "--retry", "3", a.src], stdout=subprocess.PIPE, bufsize=1 << 20)
        res = extract(p.stdout, keep, Path(a.out_dir))
    else:
        with open(a.src, "rb") as f:
            res = extract(f, keep, Path(a.out_dir))
    print(res)
    if res["pickles_kept"] != res["logs_wanted"]:
        sys.exit(f"missing logs: kept {res['pickles_kept']} of {res['logs_wanted']}")


if __name__ == "__main__":
    main()
