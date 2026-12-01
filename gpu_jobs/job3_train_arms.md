# GPU job 3: V0 / V2 gates, then train and score arms A1–A5 (Kaggle notebook recipe)

**What it does.** On a free Kaggle T4, this job first runs the two remaining pre-registered validity checks (PREREG.md §8) on the **cached navtest features from the completed Job 2 v5 extraction**, then — only if both pass — trains arms A1, A1b, A2, A3, A4 and A5 exactly as `PREREG.md` §4 specifies (seeds, learning rates chosen on the validation split by L1 only, subsets, shuffled-view rule) and scores them on navtest. A6 is **not** run. Per-scene features stay in the attached private kernel outputs and are never copied off the host or written into this job's small outputs.

**Why V0 and V2 run here, not on a CPU box.** V0 (identity) needs A0 / A2 / A3 with *g* = 0 on 256 random navtest scenes, hence the private per-scene features. V2 (reproduction) needs A0's PDMS on **all 12,146** navtest scenes, hence those features, the official PDM metric cache, the nuPlan maps, and the Drive-JEPA planner. The scoring assets are 4,153,507,771 B, which is over the 1 GB copy limit of the CPU work box, and per-scene features must not come to that box. Neither check is run as a subset, a partial pass, or a stand-in. A0 is the untrained frozen baseline; its PDMS is allowed after the freeze. No trained-arm metric is computed until V0 and V2 have both passed.

**Order (fixed).** V0, then V2. If either fails, the job **stops and reports** with `stopped:V0` or `stopped:V2` and validity verdict **INVALID** (PREREG.md §8: a failed validity check is INVALID, not KILL). It does **not** train or score A1–A5. If both pass, it trains A1–A5, scores every arm including A0, applies the pre-registered KILL / GO / INCONCLUSIVE rule (PREREG.md §10), and writes only small outputs.

## Inputs (attached, not re-streamed, except scoring assets)

1. **Navtest cached features** from **the v5 extraction kernel output** (Job 2 v5, evidence `evidence/job2_v5/`, status `final=complete`, 12,146 scenes, 13 shards `pass01_00.npz` … `pass01_12.npz` whose SHA-256 values are in `evidence/job2_v5/SHA256SUMS.txt`). Attach that kernel's output as a notebook source. The v5 small-output tarball and `run_meta.json` do not record a Kaggle kernel slug, so this spec does not name one; use the output of the run that produced tarball SHA-256 `dfa1812a0b2a4c3bfc6ec37af8a57e754b6b35a2eae2bd1f93837c10eaedc278`. Per-scene features stay private.
2. **Training and validation cached features** from **the job 1 extraction kernel output** (Job 1 run 3, evidence `evidence/job1_v3/`: 16,293 training scenes, 2,000 validation scenes; shard SHA-256 values in `evidence/job1_v3/SHA256SUMS.txt`). Attach that output as a notebook source. Do not re-stream the 29 training archives.
3. **Released checkpoint**, attached from the same private input used by Job 2 v5, typically `/kaggle/input/notebooks/hiddenslave/ic041-job2-ckpt/drive_jepa_perception_free_agent_vitl.ckpt`. 3,720,285,081 B, SHA-256 `982960aed9e82900584d20c676ba9a7498add912bed94a3e7fa5f4d22bff6237`. Hashed before any check. Not streamed. On mismatch: `stopped:ckpt_hash`.
4. **Scoring assets, streamed under the cap below** (already reserved in the 304 GB study identity; not counted a second time when the first successful stream completes):
   - `metric_cache.tar` from `https://huggingface.co/datasets/LinhanWang/Drive-JEPA/resolve/main/metric_cache.tar`, **3,182,510,080 B**, SHA-256 `9107c2ce88e62e75c2e5cbdcf5d8417a6ebb4acdc4ff1c4caa850a27239d88d5`.
   - nuPlan maps v1.1 from `https://motional-nuplan.s3-ap-northeast-1.amazonaws.com/public/nuplan-v1.1/nuplan-maps-v1.1.zip`, **970,997,691 B**. Size is pinned; SHA-256 is recorded after the download (no published hash was pinned in this repository at the time of writing).
5. **Pinned code:** this repository (HEAD pin below), Drive-JEPA `548bb8215e3aae18e162a0f12f1ba83b4d3eb57e`, NAVSIM `0a380a9063d7162ec93d0f51e9990ebac585f720`.

## Compute, study budget, stream cap

Free Kaggle notebook only: one T4 GPU (16 GB), internet on, **$0**. No paid compute is used or required.

```
Study cap (whole study):                         304.000 GB = 304,000,000,000 B
Job 1, measured:                                 160.8 GB
Checkpoint (attached; counted):                    3.72 GB          (3,720,000,000 B in the identity)
Job 2 v1 (stopped at Step 0):                      1,076,034,809 B
Job 2 v2 (stopped at Step 0):                      1,053,366,009 B
Job 2 v3 (stopped at Step 0):                      1,065,787,129 B
Job 2 v4 (stopped at Step 0):                        792,809,209 B
Job 2 v5 (complete, measured):                   129,081,644,427 B
  metadata                     476,034,809 B
  Step 0 heads                 722,944,000 B
  32 archives              127,882,665,618 B
Later scoring assets (reserved; streamed here):
  metric_cache.tar           3,182,510,080 B
  nuPlan maps                  970,997,691 B
  subtotal                   4,153,507,771 B
Remaining unallocated:           2,256,850,646 B
------------------------------------------------
Study identity:
  160.8 + 3.72 + 1.076034809 + 1.053366009 + 1.065787129
    + 0.792809209 + 129.081644427 + 4.153507771 + 2.256850646
    = 304.000 GB
  = 304,000,000,000 B

Job 3 planned stream:            4,153,507,771 B   (scoring assets only)
Job 3 stream cap:                6,410,358,417 B   (planned + remaining)
  CLI: --stream-limit-bytes 6410358417
  Enforced as that integer, not as a rounded GB value.
```

Features and the checkpoint are attached and do not count against this job's stream cap. Extra billed bytes (failed attempts, retries) count toward the 304 GB study total and toward the 6,410,358,417 B cap. If a retry would exceed the cap, the job **stops and reports**; the cap and the 304 GB study total are **not** raised. After a fully billed failed download of `metric_cache.tar` (3,182,510,080 B), a second full copy of that file plus the maps would not fit under the cap; the job must stop and report rather than start a retry that cannot finish both assets. Maps alone (970,997,691 B) fit in the 2,256,850,646 B remainder.

The same download checks as Jobs 1 and 2 apply: curl exit code 0, byte count equal to the published size, SHA-256 equal to the pinned value where one exists, archive not truncated; at most 3 attempts per asset, then stop and report. Retried bytes are billed.

**Time.** Estimated wall time **2–5 T4-hours** on one T4 (stream ≈ 4.15 GB; V0 on 256 scenes; A0 PDMS on 12,146 scenes; then up to 24 trained runs: seeds 0–4 for A1, A2, A4 and 0–2 for A1b, A3, A5, each with a 3-LR selection on seed 0 by validation L1 only; scoring). This is under a 12 h Kaggle session and is sized for the free weekly T4 quota. Do not enable a paid accelerator.

**Disk plan.** `/kaggle/working` (20 GB): small outputs only (metrics JSON, run_meta, logs, checksums, compact per-scene PDMS tables, training L1 histories). Scratch (`/tmp/ic041_scratch` or the large `/tmp` of the container): extracted metric cache and maps (about 4–8 GB after unpack), temporary planner states. Attached feature shards and the checkpoint stay under `/kaggle/input` and are not copied into `/kaggle/working`.

## Validity checks (before any trained arm)

- **V0 identity** (PREREG.md §8): A2 and A3 with *g* = 0 reproduce A0's trajectories (max abs difference < 1e-5 in fp32) on 256 random navtest scenes. Scenes are drawn without replacement after sorting tokens by SHA-256(token + "ic041"), with seed 0 (`ic041/validity.py`). The 256 tokens are recorded in `v0.json`.
- **V1 cache fidelity** already passed in Job 2 v5 as C1 (64 scenes, max |x|,|y| difference 0.0053691864013671875 m, tolerance 0.01 m; `evidence/job2_v5/c1.json`). It is not re-run here and does not block this job.
- **V2 reproduction** (PREREG.md §8): A0's PDMS on **full** navtest (12,146 scenes) is within 1.0 of the published 89.0 (Drive-JEPA, arXiv:2601.22032 v2, Tables 1 and 2, perception-free ViT-L). A subset or a different scene count is a failure, not a pass. Report overall PDMS and the NC, DAC, EP, TTC, C components. Official scoring uses the streamed metric cache, the maps, and the pinned Drive-JEPA / NAVSIM PDM path, returning per-scene PDMS of length 12,146.

CPU-testable implementations and synthetic unit tests live in `ic041/validity.py`, `tests/test_validity_v0_v2.py` and `tests/test_job3_pipeline.py`. Those tests do not use real features or the scoring assets.

## Training and decision rule (only after V0 and V2 pass)

Exactly as `PREREG.md` §4, §5, §6, §9, §10 and `ic041/train.py` / `ic041/analysis.py`:

- Arms: A1 (LoRA, rank chosen so trainable parameters match A2 within ±10%), A1b (rank 4×), A2 (method, learned pooling), A3 (average pooling, K=8), A4 (A2 with shuffled L/R tokens, fixed permutation per seed, train and eval), A5 (planner-only multi-camera upper bound). **A6 is excluded.** A0 is not trained; it is scored once as the frozen baseline.
- Seeds: 0–4 for A1, A2, A4; 0–2 for A1b, A3, A5. Learning rate chosen per arm from {3e-4, 1e-3, 3e-3} on the validation split by L1 only (seed 0), never on navtest. Default 20 epochs, batch size 128, AdamW + cosine schedule, length-normalised L1 (α = 5).
- Primary subset labels are the pre-registered kinematic rule (`ic041/subsets.py`) applied to the cached ground-truth future poses; counts must match `out_meta/navtest_subset_counts.json` (TURN 2,418, LCM 150, primary 2,568).
- Decision: G = m(A2) − m(A1best); **KILL** if G < 2·s*; **GO** if not KILL and m(A2) − m(A4) ≥ 2·max(s(A2), s(A4)) and overall PDMS m(A2) ≥ m(A0) − 0.5; otherwise **INCONCLUSIVE**. Scene-level paired bootstrap 95% CIs of G (10,000 resamples, seeds averaged) are reported and do not enter the rule. Near/far stratification and predicted effects are reported as specified.

## Session-loss rule

**If a session is lost partway: stop and report. Do not silently restart.** Same-session continuation of a later phase is allowed when scratch and `status.json` progress remain. Scratch does not survive a new session. A new session must not re-stream scoring assets already billed, must not redo a finished V0/V2, and must not restart training from scratch in a way that would bill a second stream against the 6,410,358,417 B cap or the 304.000 GB study total. The incomplete `small_outputs.tar.gz` is the report. A new session is used only to read a *finished* earlier run (`status.json` `final=complete` or a completed gate stop).

## Notebook settings

- Accelerator: **GPU T4** (one GPU is used even if "T4 x2" is offered). Internet: **On**. Visibility: **Private**.
- Run with **Save Version → Save & Run All (Commit)**.
- Read the session length and GPU quota on the Kaggle page and pass the session length minus a margin as `SESSION_SECONDS` (default 32400 = 9 h).
- Do not enable a paid accelerator.
- Add Input: the v5 extraction kernel output, the job 1 extraction kernel output, and the private checkpoint dataset.

## HEAD pin

The notebook asserts `git -C ic041 rev-parse HEAD` equals **JOB3_HEAD**. The value is the cpu-agent commit that lands this spec and `tools/run_job3.py`; it is written into `tools/run_job3.py` (`JOB3_HEAD`) after that commit is pushed, and passed as `--assert-head`. A mismatch stops with `stopped:head_mismatch` before any stream or check. Until the pin string is filled, the orchestrator still records HEAD in `run_meta.json`.

## Run command

```
python /kaggle/working/code/ic041/tools/run_job3.py \
  --work /kaggle/working/job3 \
  --drivejepa-dir /kaggle/working/code/Drive-JEPA \
  --navsim-dir /kaggle/working/code/navsim \
  --navtest-features /kaggle/input/<v5-extraction-kernel-output> \
  --train-features /kaggle/input/<job1-extraction-kernel-output> \
  --checkpoint-path /kaggle/input/notebooks/hiddenslave/ic041-job2-ckpt/drive_jepa_perception_free_agent_vitl.ckpt \
  --stream-limit-bytes 6410358417 \
  --session-seconds 32400 \
  --scratch /tmp/ic041_scratch \
  --assert-head <JOB3_HEAD>
```

`--navtest-features` and `--train-features` must point at the directories that contain the `*.npz` shards (adjust if the kernel output nests them). The official PDM scorer is wired on this host from the extracted metric cache, the maps, and the pinned Drive-JEPA / NAVSIM scoring path; it must return overall PDMS, components, `n_scenes = 12146`, and a per-scene PDMS vector of that length. The CPU tests inject a stand-in scorer and never stream the assets.

A planned stop (`stopped:V0`, `stopped:V2`, `stopped:stream_limit`, `stopped:session`, …) is not a notebook error: the cell does not fail on the orchestrator's non-zero exit code. Write `small_outputs.tar.gz` in every case.

## Small outputs (the only files that come back)

`status.json` / `status.txt`, `run_meta.json`, `log.txt`, `ckpt_sha256.txt`, `v0.json`, `v2.json`, `validity.json`, `metrics.json`, `decision.json`, `scores_pdms.npz` (per-scene PDMS only, not features), `lr_*.json`, SHA-256 of those files. **No per-scene features, no raw images, no metric-cache extract, no maps.**

The job **passes the gate phase** if V0 and V2 both pass. It **completes training** if `status.json` has `final=complete` and `decision.json` records a KILL, GO or INCONCLUSIVE verdict under the pre-registered rule (or INVALID if a validity check could not be kept). If V0 or V2 fails, stop; do not train; do not change the eval set; do not raise the stream cap; do not restart.
