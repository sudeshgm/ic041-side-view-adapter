#!/usr/bin/env python3
"""Fix the navtest archive list (Hugging Face tree + official shard-to-log index + the navtest scene filter).

No frames are read. Writes evidence/navtest_plan.json, which job 2 reads (so the archive list and byte counts are
fixed, not recomputed on the notebook).
  python tools/plan_navtest.py --filter-yaml navtest.yaml
"""
import argparse, hashlib, json, sys
from pathlib import Path
import yaml

REPO = Path(__file__).resolve().parents[1]
HF_TEST_CAM = "https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1/openscene_sensor_test_camera"
META_BYTES = 476_034_809
META_SHA256 = "871ba786da584e03f5151924674ab006e83782f796a979ee5dd144b5c6dca1ab"
CKPT_BYTES = 3_720_285_081
CKPT_SHA256 = "982960aed9e82900584d20c676ba9a7498add912bed94a3e7fa5f4d22bff6237"
HEAD_BYTES_EACH = 300_000_000
N_HEADS = 2
JOB1_STREAMED_GB = 160.8
STUDY_CAP_GB = 295.0
JOB2_CAP_GB = 130.0
METRIC_CACHE_BYTES = 3_182_510_080
MAPS_BYTES = 970_997_691
SCORING_ASSETS_BYTES = METRIC_CACHE_BYTES + MAPS_BYTES  # 4,153,507,771 B ≈ 4.15 GB


def piece_from_tree_item(item, index, navtest_logs):
    fn = item["path"].rsplit("/", 1)[-1]
    n = int(fn.replace("openscene_sensor_test_camera_", "").replace(".tgz", ""))
    key = f"openscene_sensor_test_{n}"
    if key not in index:
        raise SystemExit(f"tree file {fn} has no entry {key} in the 0-31 index")
    lfs = item.get("lfs") or {}
    size = int(lfs.get("size") or item["size"])
    sha = lfs.get("oid")
    if not sha:
        raise SystemExit(f"no LFS sha256 for {fn}")
    shard_logs = list(index[key])
    nav = [l for l in shard_logs if l in navtest_logs]
    return {
        "kind": "test_camera",
        "n": n,
        "filename": fn,
        "url": f"{HF_TEST_CAM}/{fn}",
        "size": size,
        "sha256_lfs": sha,
        "logs": shard_logs,
        "navtest_logs": nav,
        "n_logs": len(shard_logs),
        "n_navtest_logs": len(nav),
    }


def make_plan(tree, index, filter_yaml_text, log_names, tokens):
    navtest_logs = set(log_names)
    pieces = [piece_from_tree_item(item, index, navtest_logs) for item in tree]
    pieces.sort(key=lambda p: p["n"])
    ns = [p["n"] for p in pieces]
    if ns != list(range(32)) or len(pieces) != 32:
        raise SystemExit(f"expected 32 shards numbered 0..31, got {ns}")
    covered = {l for p in pieces for l in p["navtest_logs"]}
    missing = sorted(navtest_logs - covered)
    if missing:
        raise SystemExit(f"{len(missing)} navtest logs are not in any shard, e.g. {missing[:5]}")
    bytes_archives = sum(p["size"] for p in pieces)
    bytes_heads = N_HEADS * HEAD_BYTES_EACH
    bytes_expected = bytes_archives + META_BYTES + bytes_heads  # checkpoint is attached, not streamed
    yaml_sha = hashlib.sha256(filter_yaml_text).hexdigest()
    return {
        "rule": {
            "text": "Every camera shard of OpenScene navtest (openscene_sensor_test_camera_{0..31}.tgz) is streamed once. "
                    "The official shard-to-log index and the navtest scene filter fix the list; no shard is dropped, "
                    "and the eval set is the full 12,146-token navtest filter (frozen pre-registration §5).",
        },
        "filter": "navtest",
        "navtest_logs": len(log_names),
        "navtest_tokens": len(tokens),
        "navtest_yaml_bytes": len(filter_yaml_text),
        "navtest_yaml_sha256": yaml_sha,
        "index_logs_total": sum(len(v) for v in index.values()),
        "n_pieces": len(pieces),
        "bytes_archives": bytes_archives,
        "pieces": pieces,
        "budget": {
            "study_cap_gb": STUDY_CAP_GB,
            "job1_streamed_gb": JOB1_STREAMED_GB,
            "remaining_gb": round(STUDY_CAP_GB - JOB1_STREAMED_GB, 1),
            "job2_stream_limit_gb": JOB2_CAP_GB,
            "bytes_archives": bytes_archives,
            "bytes_metadata": META_BYTES,
            "metadata_sha256": META_SHA256,
            "bytes_checkpoint": CKPT_BYTES,
            "checkpoint_sha256": CKPT_SHA256,
            "checkpoint_streamed": False,
            "bytes_step0_heads": bytes_heads,
            "n_step0_heads": N_HEADS,
            "head_bytes_each": HEAD_BYTES_EACH,
            "bytes_expected_stream": bytes_expected,
            "bytes_expected_stream_gb": bytes_expected / 1e9,
            "bytes_metric_cache": METRIC_CACHE_BYTES,
            "bytes_maps": MAPS_BYTES,
            "bytes_scoring_assets": SCORING_ASSETS_BYTES,
            "bytes_scoring_assets_gb": SCORING_ASSETS_BYTES / 1e9,
            "study_with_job2_cap_and_scoring_gb": JOB1_STREAMED_GB + JOB2_CAP_GB + SCORING_ASSETS_BYTES / 1e9,
            "note": "The released checkpoint is attached from a private input and is not streamed in this job. "
                    "metric_cache.tar and the nuPlan maps are not part of this job (PDM scoring is later). "
                    "Step 0 reads the first 300 MB of the first two shards, then those shards are streamed in full. "
                    "If a retry would exceed the 130 GB cap, the job stops and reports; the cap is not raised.",
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--filter-yaml", required=True)
    ap.add_argument("--tree", default=str(REPO / "evidence/hf_openscene_test_camera_tree.json"))
    ap.add_argument("--index", default=str(REPO / "evidence/openscene_sensor_test_0-31.json"))
    ap.add_argument("--out", default=str(REPO / "evidence/navtest_plan.json"))
    a = ap.parse_args()
    raw = Path(a.filter_yaml).read_bytes()
    flt = yaml.safe_load(raw)
    tree = json.loads(Path(a.tree).read_text())
    index = json.loads(Path(a.index).read_text())
    plan = make_plan(tree, index, raw, flt["log_names"], flt["tokens"])
    json.dump(plan, open(a.out, "w"), indent=1)
    b = plan["budget"]
    print(json.dumps({
        "n_pieces": plan["n_pieces"],
        "bytes_archives": plan["bytes_archives"],
        "bytes_expected_stream": b["bytes_expected_stream"],
        "bytes_expected_stream_gb": b["bytes_expected_stream_gb"],
        "job2_stream_limit_gb": b["job2_stream_limit_gb"],
        "navtest_logs": plan["navtest_logs"],
        "navtest_tokens": plan["navtest_tokens"],
    }, indent=1))
    if b["bytes_expected_stream_gb"] > b["job2_stream_limit_gb"]:
        sys.exit("expected stream exceeds the job-2 cap")


if __name__ == "__main__":
    main()
