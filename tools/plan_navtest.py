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
HEAD_BYTES_V1_EACH = 300_000_000
HEAD_MAX_BYTES = 500_000_000
N_HEADS = 2
# Job 2 v1 streamed the test metadata and two 300 MB heads, then stopped at Step 0.
JOB2_V1_HEAD_BYTES = N_HEADS * HEAD_BYTES_V1_EACH
JOB2_V1_STREAM_BYTES = META_BYTES + JOB2_V1_HEAD_BYTES  # 1,076,034,809 B ≈ 1.08 GB
JOB2_V1_STREAM_GB = JOB2_V1_STREAM_BYTES / 1e9  # 1.076034809
JOB2_V2_STREAM_BYTES = 1_053_366_009  # metadata + named-shard heads of the second attempt, stopped at Step 0
JOB2_V2_STREAM_GB = JOB2_V2_STREAM_BYTES / 1e9  # 1.053366009
JOB2_V3_HEAD_BYTES = 589_752_320  # named-shard heads of the third attempt (billed; pass not started)
JOB2_V3_STREAM_BYTES = META_BYTES + JOB2_V3_HEAD_BYTES  # 1,065,787,129 B
JOB2_V3_STREAM_GB = JOB2_V3_STREAM_BYTES / 1e9  # 1.065787129
CKPT_GB = 3.72  # 3,720,285,081 B, attached (hashed, not streamed in this job) and counted in the study total
JOB1_STREAMED_GB = 160.8
STUDY_CAP_GB = 304.0
# Locked study bytes before the third attempt: job 1 + checkpoint + v1 + v2 + later scoring.
LOCKED_PRE_V3_BYTES = int(160.8e9 + 3.72e9 + JOB2_V1_STREAM_BYTES + JOB2_V2_STREAM_BYTES + 4_153_507_771)  # 170,802,908,589
JOB2_V4_HEAD_BYTES = 316_774_400  # named-shard heads of the fourth attempt (billed; pass not started)
JOB2_V4_STREAM_BYTES = META_BYTES + JOB2_V4_HEAD_BYTES  # 792,809,209 B
JOB2_V4_STREAM_GB = JOB2_V4_STREAM_BYTES / 1e9  # 0.792809209
LOCKED_AFTER_V4_BYTES = LOCKED_PRE_V3_BYTES + JOB2_V3_STREAM_BYTES + JOB2_V4_STREAM_BYTES  # 172,661,504,927
# Hard cap of this job: 304e9 minus locked bytes through the fourth attempt.
JOB2_CAP_BYTES = 131_338_495_073  # 304_000_000_000 - 172_661_504_927
JOB2_CAP_GB = JOB2_CAP_BYTES / 1e9  # 131.338495073
METRIC_CACHE_BYTES = 3_182_510_080
MAPS_BYTES = 970_997_691
SCORING_ASSETS_BYTES = METRIC_CACHE_BYTES + MAPS_BYTES  # 4,153,507,771 B
METRIC_CACHE_SHA256 = "9107c2ce88e62e75c2e5cbdcf5d8417a6ebb4acdc4ff1c4caa850a27239d88d5"
# Job 2 v5 measured stream (complete): metadata + heads + 32 archives.
JOB2_V5_HEAD_BYTES = 722_944_000  # 316,600,320 + 406,343,680
JOB2_V5_ARCHIVE_BYTES = 127_882_665_618
JOB2_V5_STREAM_BYTES = META_BYTES + JOB2_V5_HEAD_BYTES + JOB2_V5_ARCHIVE_BYTES  # 129,081,644,427 B
JOB2_V5_STREAM_GB = JOB2_V5_STREAM_BYTES / 1e9  # 129.081644427
STUDY_CAP_BYTES = 304_000_000_000
# Locked through v5 includes the reserved scoring assets already in LOCKED_PRE_V3.
LOCKED_AFTER_V5_BYTES = LOCKED_AFTER_V4_BYTES + JOB2_V5_STREAM_BYTES  # 301,743,149,354
STUDY_REMAINING_BYTES = STUDY_CAP_BYTES - LOCKED_AFTER_V5_BYTES  # 2,256,850,646
JOB3_PLANNED_STREAM_BYTES = SCORING_ASSETS_BYTES  # already reserved; not added twice
JOB3_STREAM_LIMIT_BYTES = JOB3_PLANNED_STREAM_BYTES + STUDY_REMAINING_BYTES  # 6,410,358,417
# Named-shard heads store the first 32 complete F0/L0/R0 frames in pickle order, or until 500 MB;
# billed bytes are the bytes actually read. Do not stop at the first CAM_R0.
HEAD_BYTES_ILLUSTRATIVE = HEAD_BYTES_V1_EACH + HEAD_MAX_BYTES  # 800,000,000
HEAD_BYTES_WORST = N_HEADS * HEAD_MAX_BYTES  # 1,000,000,000
JOB2_V2_HEAD_BYTES = 577_331_200
# Lower-bound head bill of this run if heads are re-read at the third-attempt size. Path-targeted
# store may read more (still at most 500 MB per shard). Worst-case heads fit under the cap.
# camera_0 of the fourth attempt stored its targets in 316,600,320 B; camera_1 is at most 500 MB.
HEAD_BYTES_CAMERA_0_V4 = 316_600_320
HEAD_BYTES_EXPECTED = HEAD_BYTES_CAMERA_0_V4 + HEAD_MAX_BYTES  # 816,600,320


def step0_head_logs(plan, n_heads=N_HEADS):
    """First log of each named Step 0 head archive, from the plan's shard-to-log list.

    The official index records every log of a shard; the first entry is the head log
    observed at the start of that archive. A head log may be absent from the navtest filter.
    """
    out = []
    for piece in (plan.get("pieces") or [])[:int(n_heads)]:
        logs = piece.get("logs") or []
        if logs:
            out.append(logs[0])
    return out


def metadata_keep_logs(navtest_logs, plan, n_heads=N_HEADS):
    """Navtest-filter logs plus Step 0 head logs, even when a head log is not in the eval set."""
    keep = set(navtest_logs)
    keep.update(step0_head_logs(plan, n_heads))
    return keep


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
    bytes_archives_plus_metadata = bytes_archives + META_BYTES
    bytes_expected_illustrative = bytes_archives + META_BYTES + HEAD_BYTES_ILLUSTRATIVE
    bytes_expected_worst = bytes_archives + META_BYTES + HEAD_BYTES_WORST
    bytes_expected_this_run = bytes_archives + META_BYTES + HEAD_BYTES_EXPECTED
    bytes_over_cap_archives_plus_metadata = bytes_archives_plus_metadata - JOB2_CAP_BYTES
    bytes_over_cap_this_run = bytes_expected_this_run - JOB2_CAP_BYTES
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
            "checkpoint_gb": CKPT_GB,
            "job2_v1_streamed_gb": JOB2_V1_STREAM_GB,
            "job2_v1_streamed_bytes": JOB2_V1_STREAM_BYTES,
            "job2_v2_streamed_gb": JOB2_V2_STREAM_GB,
            "job2_v2_streamed_bytes": JOB2_V2_STREAM_BYTES,
            "job2_v3_streamed_gb": JOB2_V3_STREAM_GB,
            "job2_v3_streamed_bytes": JOB2_V3_STREAM_BYTES,
            "job2_v4_streamed_gb": JOB2_V4_STREAM_GB,
            "job2_v4_streamed_bytes": JOB2_V4_STREAM_BYTES,
            "job2_stream_limit_gb": JOB2_CAP_GB,
            "job2_stream_limit_bytes": JOB2_CAP_BYTES,
            "bytes_archives": bytes_archives,
            "bytes_metadata": META_BYTES,
            "metadata_sha256": META_SHA256,
            "bytes_checkpoint": CKPT_BYTES,
            "checkpoint_sha256": CKPT_SHA256,
            "checkpoint_streamed": False,
            "n_step0_heads": N_HEADS,
            "head_bytes_v1_each": HEAD_BYTES_V1_EACH,
            "head_bytes_max_each": HEAD_MAX_BYTES,
            "bytes_heads_v1": JOB2_V1_HEAD_BYTES,
            "bytes_heads_v3": JOB2_V3_HEAD_BYTES,
            "bytes_heads_v4": JOB2_V4_HEAD_BYTES,
            "bytes_heads_illustrative": HEAD_BYTES_ILLUSTRATIVE,
            "bytes_heads_worst": HEAD_BYTES_WORST,
            "bytes_heads_expected": HEAD_BYTES_EXPECTED,
            "bytes_archives_plus_metadata": bytes_archives_plus_metadata,
            "bytes_over_cap_archives_plus_metadata": bytes_over_cap_archives_plus_metadata,
            "bytes_expected_stream": bytes_expected_this_run,
            "bytes_expected_stream_gb": bytes_expected_this_run / 1e9,
            "bytes_expected_stream_this_run": bytes_expected_this_run,
            "bytes_expected_stream_this_run_gb": bytes_expected_this_run / 1e9,
            "bytes_expected_stream_illustrative": bytes_expected_illustrative,
            "bytes_expected_stream_illustrative_gb": bytes_expected_illustrative / 1e9,
            "bytes_expected_stream_worst": bytes_expected_worst,
            "bytes_expected_stream_worst_gb": bytes_expected_worst / 1e9,
            "bytes_headroom_this_run": JOB2_CAP_BYTES - bytes_expected_this_run,
            "bytes_headroom_illustrative": JOB2_CAP_BYTES - bytes_expected_illustrative,
            "bytes_over_cap_this_run": bytes_over_cap_this_run,
            "bytes_over_cap_worst": bytes_expected_worst - JOB2_CAP_BYTES,
            "bytes_headroom_worst": JOB2_CAP_BYTES - bytes_expected_worst,
            "this_run_fits_under_cap": bytes_expected_this_run <= JOB2_CAP_BYTES,
            "bytes_metric_cache": METRIC_CACHE_BYTES,
            "bytes_maps": MAPS_BYTES,
            "bytes_scoring_assets": SCORING_ASSETS_BYTES,
            "bytes_scoring_assets_gb": SCORING_ASSETS_BYTES / 1e9,
            "job2_v5_streamed_gb": JOB2_V5_STREAM_GB,
            "job2_v5_streamed_bytes": JOB2_V5_STREAM_BYTES,
            "bytes_heads_v5": JOB2_V5_HEAD_BYTES,
            "locked_after_v5_bytes": LOCKED_AFTER_V5_BYTES,
            "study_remaining_bytes": STUDY_REMAINING_BYTES,
            "job3_planned_stream_bytes": JOB3_PLANNED_STREAM_BYTES,
            "job3_stream_limit_bytes": JOB3_STREAM_LIMIT_BYTES,
            "study_identity_gb": (
                JOB1_STREAMED_GB + CKPT_GB + JOB2_V1_STREAM_GB + JOB2_V2_STREAM_GB + JOB2_V3_STREAM_GB
                + JOB2_V4_STREAM_GB + JOB2_CAP_GB + SCORING_ASSETS_BYTES / 1e9
            ),
            "study_identity_after_v5_gb": (
                JOB1_STREAMED_GB + CKPT_GB + JOB2_V1_STREAM_GB + JOB2_V2_STREAM_GB + JOB2_V3_STREAM_GB
                + JOB2_V4_STREAM_GB + JOB2_V5_STREAM_GB + SCORING_ASSETS_BYTES / 1e9
                + STUDY_REMAINING_BYTES / 1e9
            ),
            "locked_pre_v3_bytes": LOCKED_PRE_V3_BYTES,
            "locked_after_v4_bytes": LOCKED_AFTER_V4_BYTES,
            "note": "The released checkpoint is attached from a private input and is not streamed in this job; "
                    "it is counted in the study total (3.72 GB). Job 2 already streamed 1,076,034,809 B "
                    "(first attempt), 1,053,366,009 B (second attempt), 1,065,787,129 B (third attempt: "
                    "test metadata 476,034,809 B + heads 589,752,320 B), and 792,809,209 B (fourth attempt: "
                    "test metadata 476,034,809 B + heads 316,774,400 B). All four stopped at Step 0. "
                    "None of those attempts started the 32-archive pass (0 of 32 archives read); there is no "
                    "resume state. A later run that starts at archive 0 is the first pass, not a restart. "
                    "This run bills the bytes actually read from each head (store the first 32 complete "
                    "F0/L0/R0 frames in pickle order, or stop at 500 MB; do not stop at the first CAM_R0). "
                    "Metadata extraction keeps the navtest-filter pickles and the Step 0 head-log pickles "
                    "(even when a head log is not in the 136-log eval set). Item 3 and the eval set still use "
                    "only the 12,146-token / 136-log navtest filter. "
                    "The hard cap of this job is 131,338,495,073 B (131.338495073 GB). "
                    "Study identity: 160.8 + 3.72 + 1.076034809 + 1.053366009 + 1.065787129 + 0.792809209 + 131.338495073 + 4.153507771 = 304.000 GB. "
                    "The total compute stream budget is 304 GB (304,000,000,000 B). "
                    "The fourth attempt billed 792,809,209 B (metadata 476,034,809 B + heads 316,774,400 B) and stopped at Step 0. "
                    "Fit check: archives 127,882,665,618 + metadata 476,034,809 + worst-case heads 1,000,000,000 "
                    "= 129,358,700,427 B, under the cap by 1,979,794,646 B (about 1.98 GB), which is larger than the "
                    "smallest archive (1,629,921,998 B), so one retry fits. If the running total would exceed the cap, "
                    "the job stops and reports. "
                    "metric_cache.tar and the nuPlan maps are not part of this job. If a retry would exceed the "
                    "cap, the job stops and reports. The 32-archive pass is never restarted from archive 0 "
                    "after a session loss mid-pass. "
                    "Job 2 v5 completed: billed 129,081,644,427 B (metadata 476,034,809 + heads 722,944,000 "
                    "+ archives 127,882,665,618), under the 131,338,495,073 B cap by 2,256,850,646 B. "
                    "Study identity after the measured bill: 160.8 + 3.72 + 1.076034809 + 1.053366009 + "
                    "1.065787129 + 0.792809209 + 129.081644427 + 4.153507771 + 2.256850646 = 304.000 GB. "
                    "Job 3 streams the reserved scoring assets under cap 6,410,358,417 B.",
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
        "bytes_expected_stream_illustrative": b["bytes_expected_stream_illustrative"],
        "bytes_expected_stream_illustrative_gb": b["bytes_expected_stream_illustrative_gb"],
        "bytes_expected_stream_worst": b["bytes_expected_stream_worst"],
        "bytes_expected_stream_worst_gb": b["bytes_expected_stream_worst_gb"],
        "bytes_headroom_illustrative": b["bytes_headroom_illustrative"],
        "job2_stream_limit_gb": b["job2_stream_limit_gb"],
        "job2_stream_limit_bytes": b["job2_stream_limit_bytes"],
        "navtest_logs": plan["navtest_logs"],
        "navtest_tokens": plan["navtest_tokens"],
    }, indent=1))


if __name__ == "__main__":
    main()
