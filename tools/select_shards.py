#!/usr/bin/env python3
"""Cut train_*.npz / val_*.npz out of the per-pair shards according to the manifests (values are not modified)."""
import argparse, csv, sys, json, hashlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ic041.data import load_shards, select_by_tokens, write_shards, file_sha256

ap = argparse.ArgumentParser()
ap.add_argument("--shards", required=True, help="glob of pair shards, e.g. 'out/pair*_[0-9][0-9].npz'")
ap.add_argument("--manifest-train", required=True); ap.add_argument("--manifest-val", required=True); ap.add_argument("--out-dir", required=True)
a = ap.parse_args()
data = load_shards(a.shards)
out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
sums = []
for name, mf in (("train", a.manifest_train), ("val", a.manifest_val)):
    toks = [r["token"] for r in csv.DictReader(open(mf))]
    for fn in write_shards(select_by_tokens(data, toks), str(out / name)):
        sums.append(f"{file_sha256(fn)}  {Path(fn).name}")
(out / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n")
print(len(sums), "shards written")
