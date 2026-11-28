#!/usr/bin/env python3
"""Training / validation manifests (pre-registration section 5) from OpenScene trainval *metadata only*.

Candidates are navtrain-filter scenes (tokens + logs from the pinned NAVSIM ``navtrain.yaml``). If
``--available-paths`` is given (one image path per line, relative to the sensor root, i.e. ``<log>/CAM_F0/<hash>.jpg``),
a scene is a candidate only if all six of its image paths (F0/L0/R0 at t and t-1) are listed.
Writes manifest_train.csv / manifest_val.csv (token, log, timestamp, map, command, image paths) and a counts JSON.
Only the counts JSON is committed.
"""
import argparse, csv, json, sys
from pathlib import Path
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ic041.scene_meta import iter_scenes
from ic041 import subsets as S

FIELDS = ["token", "log_name", "timestamp", "map_location", "driving_command", "prev_token",
          "path_F0", "path_L0", "path_R0", "path_F0_prev", "path_L0_prev", "path_R0_prev"]


def build(meta_dir, filter_yaml, available=None, train_n=S.TRAIN_N, val_n=S.VAL_N, only_logs=None):
    flt = yaml.safe_load(open(filter_yaml))
    logs = set(flt["log_names"]) if only_logs is None else set(flt["log_names"]) & set(only_logs)
    recs = []
    n_filter_scenes = 0
    for r in iter_scenes(Path(meta_dir), logs, flt["tokens"]):
        n_filter_scenes += 1
        if available is not None and not all(r[k] in available for k in FIELDS[6:]):
            continue
        recs.append(r)
    train, val = S.select_train_val(recs, train_n, val_n)
    return recs, train, val, n_filter_scenes


def write_csv(path, recs):
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(FIELDS)
        for r in recs:
            w.writerow([r[k] if k != "driving_command" else "".join(map(str, r[k].tolist())) for k in FIELDS])


def counts(recs, train, val, n_filter_scenes):
    def c(rs):
        return {"scenes": len(rs), "logs": len({r["log_name"] for r in rs}), "maps": sorted({r["map_location"] for r in rs}),
                "ts_min": min((r["timestamp"] for r in rs), default=None), "ts_max": max((r["timestamp"] for r in rs), default=None)}
    return {"navtrain_filter_scenes_found_in_metadata": n_filter_scenes, "candidates": len(recs), "train": c(train), "val": c(val),
            "train_val_log_overlap": len({r["log_name"] for r in train} & {r["log_name"] for r in val})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta-dir", required=True); ap.add_argument("--filter-yaml", required=True)
    ap.add_argument("--available-paths"); ap.add_argument("--out-dir", required=True)
    ap.add_argument("--train-n", type=int, default=S.TRAIN_N); ap.add_argument("--val-n", type=int, default=S.VAL_N)
    a = ap.parse_args()
    avail = set(Path(a.available_paths).read_text().split()) if a.available_paths else None
    recs, train, val, n = build(a.meta_dir, a.filter_yaml, avail, a.train_n, a.val_n)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "manifest_train.csv", train); write_csv(out / "manifest_val.csv", val)
    cj = counts(recs, train, val, n)
    json.dump(cj, open(out / "manifest_counts.json", "w"), indent=1); print(json.dumps(cj, indent=1))


if __name__ == "__main__":
    main()
