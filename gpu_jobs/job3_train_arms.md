# GPU job 3: V0, preflight, V2, then train and score arms A1–A5 (Kaggle notebook recipe)

**What it does.** On a free Kaggle T4, this job first runs the two remaining pre-registered validity checks (PREREG.md §8) on the **cached navtest features from the completed Job 2 v5 extraction**, then — only if both pass — trains arms A1, A1b, A2, A3, A4 and A5 exactly as `PREREG.md` §4 specifies (seeds, learning rates chosen on the validation split by L1 only, subsets, shuffled-view rule) and scores them on navtest. A6 is **not** run. Per-scene features stay in the attached private kernel outputs and are never copied off the host or written into this job's small outputs.

**Why V0 and V2 run here, not on a CPU box.** V0 (identity) needs A0 / A2 / A3 with *g* = 0 on 256 random navtest scenes, hence the private per-scene features. V2 (reproduction) needs A0's PDMS on **all 12,146** navtest scenes, hence those features, the official PDM metric cache, the nuPlan maps, and the Drive-JEPA planner. The scoring assets are 4,153,507,771 B, which is over the 1 GB copy limit of the CPU work box, and per-scene features must not come to that box. Neither check is run as a subset, a partial pass, or a stand-in. A0 is the untrained frozen baseline; its PDMS is allowed after the freeze. No trained-arm metric is computed until V0 and V2 have both passed.

**Order (fixed).** Env gate (official scorer imports and a tiny synthetic construction), then a training-path smoke (LR selection including the g_lr grid, one truncated-seed epoch per arm, mocked PDM export, verdict/analysis, tarball) on the job device with tiny synthetic shards, then V0, then the navtest scene-count check, then the scoring-asset stream, then official PDM scorer preflight (8 scenes), then V2. The env gate, the training smoke, the feature-dir and checkpoint checks, and V0 do not need the metric cache or maps and run **before any stream**; a failure there is `stopped:env`, `stopped:smoke`, `stopped:features_missing` / `stopped:features_ambiguous`, `stopped:ckpt_*`, or `stopped:V0` with **0 bytes billed**. A wrong scene count stops with `stopped:V2` after V0 and before the stream. If V0, preflight, or V2 fails, the job **stops and reports** with `stopped:V0`, `stopped:scorer_preflight` / `stopped:scorer_import`, or `stopped:V2` and validity verdict **INVALID** (PREREG.md §8: a failed validity check is INVALID, not KILL). It does **not** train or score A1–A5. If V0 and V2 both pass, it trains A1–A5, scores every arm including A0, applies the pre-registered KILL / GO / INCONCLUSIVE rule (PREREG.md §10), and writes only small outputs.

## Inputs (attached, not re-streamed, except scoring assets)

1. **Navtest cached features** from **the v5 extraction kernel output** (Job 2 v5, evidence `evidence/job2_v5/`, status `final=complete`, 12,146 scenes, 13 shards `pass01_00.npz` … `pass01_12.npz` whose SHA-256 values are in `evidence/job2_v5/SHA256SUMS.txt`). Attach that kernel's output as a notebook source. The v5 tarball SHA-256 is `dfa1812a0b2a4c3bfc6ec37af8a57e754b6b35a2eae2bd1f93837c10eaedc278`. The kernel slug is `hiddenslave/ic041-job2-extract-v5`. The v5 run used `--work /kaggle/working/job2` (`private_dir` unset), so shards were written under `/kaggle/working/job2/private/` as `pass01_00.npz` … `pass01_12.npz`, with `SHA256SUMS.txt` in the sibling `/kaggle/working/job2/small/`. Kaggle remounts that tree as `/kaggle/input/notebooks/hiddenslave/ic041-job2-extract-v5/job2/private/` or `/kaggle/input/ic041-job2-extract-v5/job2/private/`. The job accepts either mount form and searches the mount root, `private/`, `job1/private`, `job2/private`, and `*/private`; it stops with `stopped:features_missing` (0 bytes billed) if the shards are not found, or `stopped:features_ambiguous` if more than one directory matches. Feature dirs and SHA256SUMS are verified **before** any scoring-asset stream. Per-scene features stay private.
2. **Training and validation cached features** from **the job 1 extraction kernel output** (Job 1 run 3, evidence `evidence/job1_v3/`: 16,293 training scenes, 2,000 validation scenes; shard SHA-256 values in `evidence/job1_v3/SHA256SUMS.txt`). Attach that output as a notebook source. The kernel slug is `hiddenslave/ic041-job1-extract`. Job 1 run 3 used `--work /kaggle/working/job1` (`private_dir` unset), so shards were written under `/kaggle/working/job1/private/` as `train_*.npz` and `val_*.npz` after the train/val cut (plus the earlier `pass01_*.npz` extract), with `SHA256SUMS.txt` in the sibling `/kaggle/working/job1/small/`. Kaggle remounts that tree as `/kaggle/input/notebooks/hiddenslave/ic041-job1-extract/job1/private/` or `/kaggle/input/ic041-job1-extract/job1/private/`. The same search, pre-stream verification, and missing/ambiguous stops as for navtest apply. Do not re-stream the 29 training archives.
3. **Released checkpoint**, attached from the same private input used by Job 2 v5, typically `/kaggle/input/notebooks/hiddenslave/ic041-job2-ckpt/drive_jepa_perception_free_agent_vitl.ckpt`. 3,720,285,081 B, SHA-256 `982960aed9e82900584d20c676ba9a7498add912bed94a3e7fa5f4d22bff6237`. Hashed before any check. Not streamed. On mismatch: `stopped:ckpt_hash`.
4. **Scoring assets, streamed under the cap below** (already reserved in the 304 GB study identity; not counted a second time when the first successful stream completes):
   - `metric_cache.tar` from `https://huggingface.co/datasets/LinhanWang/Drive-JEPA/resolve/main/metric_cache.tar`, **3,182,510,080 B**, SHA-256 `9107c2ce88e62e75c2e5cbdcf5d8417a6ebb4acdc4ff1c4caa850a27239d88d5`.
   - nuPlan maps v1.1 from `https://motional-nuplan.s3-ap-northeast-1.amazonaws.com/public/nuplan-v1.1/nuplan-maps-v1.1.zip`, **970,997,691 B**. Size is pinned. SHA-256 is computed at download and written to `maps_sha256.txt` and `run_meta.json`. If `CHECKSUMS.md` (or `--maps-sha256`) lists a 64-hex pin for `nuplan-maps-v1.1.zip`, the download must match it (`stopped:maps_hash` otherwise). The pin in `CHECKSUMS.md` is `444860429f9a3bcf89a6459d683fa82eb9219aa259d8d9b8cdefdb37f0b56b05` (recorded from the Job 3 v1 download). After unzip, follow Drive-JEPA `download_maps.sh`: the archive contains `nuplan-maps-v1.0`, which is renamed to `maps` and used as `NUPLAN_MAPS_ROOT`, with `NUPLAN_MAP_VERSION=nuplan-maps-v1.0`.
5. **Pinned code:** this repository (HEAD pin below), Drive-JEPA `548bb8215e3aae18e162a0f12f1ba83b4d3eb57e`, NAVSIM `0a380a9063d7162ec93d0f51e9990ebac585f720`.

## Compute, study budget, stream cap

Free Kaggle notebook only: one T4 GPU (16 GB), internet on, **$0**. No paid compute is used or required.

```
Study cap (whole study, after Job 3 v6 session C): 324.767538855 GB = 324,767,538,855 B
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
Job 3 v1 (stopped before V0; measured, no retries):
  metric_cache.tar           3,182,510,080 B
  nuPlan maps                  970,997,691 B
  subtotal                   4,153,507,771 B
Job 3 v2 (stopped:scorer_preflight after V0; measured, no retries):
  metric_cache.tar           3,182,510,080 B
  nuPlan maps                  970,997,691 B
  subtotal                   4,153,507,771 B
Job 3 v3 (stopped:error after V2, during LoRA attach; measured, no retries):
  metric_cache.tar           3,182,510,080 B
  nuPlan maps                  970,997,691 B
  subtotal                   4,153,507,771 B
Job 3 v4 (stopped:smoke; measured):                      0 B
Job 3 v5 (stopped:session after all training; measured, no retries):
  metric_cache.tar           3,182,510,080 B
  nuPlan maps                  970,997,691 B
  subtotal                   4,153,507,771 B
Job 3 v6 session C (cache_complete; measured, no retries; packed as kernel output):
  metric_cache.tar           3,182,510,080 B
  nuPlan maps                  970,997,691 B
  subtotal                   4,153,507,771 B
  (status.json recorded streamed_bytes 0; the measured bill is the log value 4,153,507,771 B)
Remaining unallocated:           2,256,850,646 B
------------------------------------------------
Study identity after v6 session C:
  160.8 + 3.72 + 1.076034809 + 1.053366009 + 1.065787129
    + 0.792809209 + 129.081644427 + 4.153507771
    + 4.153507771 + 4.153507771 + 4.153507771 + 4.153507771
    + 4.153507771 + 2.256850646
    = 324.767538855 GB
  = 324,767,538,855 B
Later train and score sessions attach this kernel output and bill 0 B if they do not re-stream.
Their cap checks count the 4,153,507,771 B already billed by C, reading a positive
status.json streamed_bytes when present, or the packed assets manifest if that field is 0.

Job 3 planned stream:            4,153,507,771 B   (scoring assets only)
Job 3 stream cap (per run):      6,410,358,417 B   (planned + remaining; unchanged)
  CLI: --stream-limit-bytes 6410358417
  Enforced as that integer, not as a rounded GB value.
```

Features and the checkpoint are attached and do not count against this job's stream cap. Extra billed bytes (failed attempts, retries) count toward the study total and toward the 6,410,358,417 B per-run cap. If a retry would exceed the per-run cap, the job **stops and reports**; the per-run cap is **not** raised. After a fully billed failed download of `metric_cache.tar` (3,182,510,080 B), a second full copy of that file plus the maps would not fit under the per-run cap; the job must stop and report rather than start a retry that cannot finish both assets. Maps alone (970,997,691 B) fit in the 2,256,850,646 B remainder.

The same download checks as Jobs 1 and 2 apply: curl exit code 0, byte count equal to the published size, SHA-256 equal to the pinned value where one exists, archive not truncated; at most 3 attempts per asset, then stop and report. Retried bytes are billed.

**Time (measured on Job 3 v5, one T4).** Training plus V2 does not leave enough of a 9 h session to score every arm × seed. Measured walls:

- Stream + extract scoring assets: 1.9 min (0.03 T4-h).
- V0: < 1 s. Training smoke: 11 s.
- V2 (A0 official PDM on 12,146 scenes): **23 min 25 s (1,405 s, 0.390 T4-h)**.
- All LR selection + all 24 seed trainings: **7 h 11 min (7.184 T4-h)**.
- Serial official scoring of 25 tables (A0 + 24 trained) at that V2 rate: **9 h 45 min (9.757 T4-h)**, which does not fit with training in one 9 h session.

The job is therefore split into sessions that each fit 8.5 h usable (`SESSION_SECONDS=32400`, reserve 300–600 s). Estimates below use the measured serial V2 rate and do not assume a worker speedup (workers are allowed only as a same-metric implementation; token order is preserved).

| Session | What it does | T4-h (measured / conservative) | Stream |
| C (cache-prep) | Stream metric cache + maps, pack tars and extract under `/kaggle/working/job3/scoring_assets` | 0.05–0.15 (CPU kernel preferred) | 4,153,507,771 B once |
| T (train) | Env, smoke, V0, train every adapter, write sha256-manifested checkpoints | ~7.75 (7.18 train + 0.1 setup/save; no V2) | 0 B |
| S1 | Attach C + A1/A1b/A2/A3 checkpoints; preflight + V2; score A0 and A1, A1b, A2, A3 (17 runs). Restartable. Does not need `final=train_complete` or A4/A5. | ~6.9 (V2 + 17 × 0.390 + 0.25 overhead) | 0 B |
| T-resume | Default resume: accept A1–A4 checkpoints whose sha256 matches `evidence/job3_v6_train/expected_ckpt_sha256.txt`, then train A5 seeds 0–2 only | ~1.5 h if `lr_A5.json` is reused; ~2.9 h if A5 LR is rerun (v5 T4: 1,769 s/seed after LR, 5,285 s LR) | 0 B |
| S2A4 | Attach C + A4 checkpoints; score A4 seeds 0–4 (5 runs). Restartable. Does not need A5. | ~2.6 (V2 + 5 × 0.390 + 0.25 overhead); ~2.0 T4-h for the five A4 tables alone | 0 B |
| S2 | Attach C + T (including A5); score A4 and A5 (8 runs). Restartable. Not launched: A5 is not trained. | ~3.4 (8 × 0.390 + 0.25 overhead) | 0 B |
| merge (CPU) | Union of flushed S1 + S2A4 scores + labels; frozen section 10 rule on A0–A4. A5 is optional. | none (CPU) | 0 B |

Session C is already packed; do not launch another session C. A5 will not be trained (compute limits; see `PREREG_ADDENDA.md`, 2026-12-03). Remaining work is launched in this order: **S1, then S2A4, then the CPU merge**. S1 can run first because every S1 trained checkpoint already exists and is pinned in `evidence/job3_v6_train/expected_ckpt_sha256.txt`. S2A4 scores only the existing A4 checkpoints. T-resume and S2 are kept below as the A5 path and are not part of the remaining plan. Do not enable a paid accelerator.

v6 train volume times for later seeds (IST, intervals between flushed `.pt` files) match the v5 T4 measurements: A1 about 8 min 40 s–9 min, A1b about 8 min 44 s–8 min 48 s, A2 about 4 min 35 s, A4 about 4 min 28 s–4.5 min. Implied A5 later-seed time on the same host is about 26–30 min (v5 ratio 1,769 / 302 ≈ 5.9 × ~4.5 min), well under 2.5 h.

**Disk plan.** `/kaggle/working` (20 GB kernel output limit): session C writes `scoring_assets/` (compressed 4,153,507,771 B plus the extract, well under 20 GB). Session T writes `checkpoints/` (24 full planner state dicts, about 0.6–0.8 GB total, each with a sha256 in `checkpoints_manifest.json`) and small outputs. Scoring sessions write flushed `scores_ARM_seedN.json/.npz` (per-scene PDMS only) into `small/` and pack `small_outputs.tar.gz` after every run. Scratch may still hold a temporary extract if a session attaches only the compressed tars. Attached feature shards and the released checkpoint stay under `/kaggle/input`.

## Validity checks (before any trained arm)

- **Env gate (before any stream).** `ic041/pdm_score.py:run_env_gate` imports the official chain from Drive-JEPA `navsim_v1` (`navsim.evaluate.pdm_score.pdm_score`, `PDMSimulator`, `PDMScorer`, `MetricCacheLoader`, and the nuplan map API `NuPlanMapFactory` / `get_maps_api` / `MAP_LOCATIONS`, plus whatever `pdm_score` imports transitively) and constructs a tiny synthetic `Trajectory`, a `PDMScorer` config, a `PDMSimulator`, and a `StateSE2`. It does not read metric-cache or map files. Any failure stops with `stopped:env`, **0 bytes billed**, the traceback in `log.txt`, and `env_gate.json`.
- **Training smoke (before any stream).** `run_training_smoke` (also `--cpu-smoke` to stop after it) runs learning-rate selection including the frozen g_lr grid, one epoch for each trained arm with the seed loop truncated, then a mocked PDM export, the decision/analysis writers and tarball packing, on the job device with tiny synthetic shards in the real key format. A crash is `stopped:smoke` with **0 bytes billed** and the traceback in `log.txt` / `training_smoke.json`. `--skip-smoke` is for tests only.
- **V0 identity** (PREREG.md §8): A2 and A3 with *g* = 0 reproduce A0's trajectories (max abs difference < 1e-5 in fp32) on 256 random navtest scenes. Scenes are drawn without replacement after sorting tokens by SHA-256(token + "ic041"), with seed 0 (`ic041/validity.py`). The 256 tokens are recorded in `v0.json`. V0 needs only the attached features and the checkpoint, so it runs **before** the scoring-asset stream.
- **V1 cache fidelity** already passed in Job 2 v5 as C1 (64 scenes, max |x|,|y| difference 0.0053691864013671875 m, tolerance 0.01 m; `evidence/job2_v5/c1.json`). It is not re-run here and does not block this job.
- **Official PDM scorer** (`ic041/pdm_score.py`). Wired to Drive-JEPA `548bb8215e3aae18e162a0f12f1ba83b4d3eb57e` `navsim_v1` — the same path as `navsim_v1/scripts/evaluation/eval_drive_jepa_perception_free.sh` (`PYTHONPATH` = `navsim_v1` first, then `navsim.evaluate.pdm_score.pdm_score`, `MetricCacheLoader`, `PDMSimulator`, `PDMScorer`). The standalone NAVSIM pin `0a380a9063d7162ec93d0f51e9990ebac585f720` remains the study's devkit pin but is not first on `sys.path` for v1 PDMS. Planner poses (N, 8, 3) in the ego frame become `navsim.common.dataclasses.Trajectory` with `TrajectorySampling(time_horizon=4, interval_length=0.5)` (8 poses). The simulator/scorer use the official proposal sampling (40 poses, 0.1 s) and `PDMScorerConfig` defaults, which match `default_scoring_parameters.yaml`. Metric-cache metadata CSV paths are rewritten to the local extract (Drive-JEPA README). `NUPLAN_MAPS_ROOT` and `NUPLAN_MAP_VERSION` are set as in `navsim_v1/scripts/env.sh`. Raw PDM `score` is in [0, 1] and is reported as PDMS on the pre-registered 0–100 scale (× 100). A missing or invalid token is a failure, not a skipped subset. There is no stand-in on the host; CPU tests inject one.
- **Scorer preflight (before V2, after the stream).** After V0, the stream, and A0 trajectories, the job scores 8 navtest scenes (first 8 in SHA-256(token + "ic041") order) with the official scorer. Import failures are expected to have already been caught by the env gate (0 bytes). A missing cache file or invalid score stops with `stopped:scorer_preflight` or `stopped:scorer_import` before the full V2 run.
- **V2 reproduction** (PREREG.md §8): A0's PDMS on **full** navtest (12,146 scenes) is within 1.0 of the published 89.0 (Drive-JEPA, arXiv:2601.22032 v2, Tables 1 and 2, perception-free ViT-L). A subset or a different scene count is a failure, not a pass. Report overall PDMS (0–100) and the NC, DAC, EP, TTC, C components. Per-scene PDMS has length 12,146.

CPU-testable implementations and synthetic unit tests live in `ic041/validity.py`, `ic041/pdm_score.py`, `tests/test_validity_v0_v2.py`, `tests/test_pdm_score_wiring.py` and `tests/test_job3_pipeline.py`. Those tests do not use real features or the scoring assets; official navsim imports are mocked.

## Training and decision rule (only after V0 and V2 pass)

Exactly as `PREREG.md` §4, §5, §6, §9, §10 and `ic041/train.py` / `ic041/analysis.py`:

- Arms: A1 (LoRA, rank chosen so trainable parameters match A2 within ±10%), A1b (rank 4×), A2 (method, learned pooling), A3 (average pooling, K=8), A4 (A2 with shuffled L/R tokens, fixed permutation per seed, train and eval), A5 (planner-only multi-camera upper bound). **A6 is excluded.** A0 is not trained; it is scored once as the frozen baseline.
- Seeds: 0–4 for A1, A2, A4; 0–2 for A1b, A3, A5. Learning rate chosen per arm from {3e-4, 1e-3, 3e-3} on the validation split by L1 only (seed 0), never on navtest. For A2, A3 and A4 the same selection also grids the frozen gate learning-rate multiplier g_lr ∈ {1, 10} (a multiplier on the base LR, applied to the gate only; PREREG.md §2). Default 20 epochs, batch size 128, AdamW + cosine schedule, length-normalised L1 (α = 5).
- Primary subset labels are the pre-registered kinematic rule (`ic041/subsets.py`) applied to the cached ground-truth future poses; counts must match `out_meta/navtest_subset_counts.json` (TURN 2,418, LCM 150, primary 2,568).
- Decision: G = m(A2) − m(A1best); **KILL** if G < 2·s*; **GO** if not KILL and m(A2) − m(A4) ≥ 2·max(s(A2), s(A4)) and overall PDMS m(A2) ≥ m(A0) − 0.5; otherwise **INCONCLUSIVE**. Scene-level paired bootstrap 95% CIs of G (10,000 resamples, seeds averaged) are reported and do not enter the rule. Near/far stratification and predicted effects are reported as specified.

## Session-loss rule

**If a session is lost partway: stop and report. Do not silently restart.** Checkpoints and per-run official scores are flushed under `/kaggle/working` as each arm × seed finishes, so a later scoring session can attach that kernel output and continue the pre-listed remainder without retraining. Scratch (`/tmp`) does not survive a new session. A scoring session must attach the packed metric cache and maps from session C (or an equivalent packed kernel output) and must not re-stream them (`stopped:assets_missing` unless `--allow-stream`). The incomplete `small_outputs.tar.gz` plus any checkpoints already in the kernel output are the report.


## Kernel setup (scorer environment)

The official PDM scorer imports `nuplan` from nuplan-devkit. Drive-JEPA `548bb8215e3aae18e162a0f12f1ba83b4d3eb57e` and NAVSIM `0a380a9063d7162ec93d0f51e9990ebac585f720` both require `nuplan-devkit @ git+https://github.com/motional/nuplan-devkit/@nuplan-devkit-v1.2` (tag resolved to commit `ce3c323af01c0d7ec5672f7832ef53f9c679aab0`). Do **not** `pip install -r` the official Drive-JEPA or nuplan-devkit requirement files as a whole: those pin `numpy==1.23.4` / `1.24.0`, `opencv-python<=4.5.1.48` or `==4.9.0.80`, `hydra-core==1.1.0rc1`, and old boto3 / setuptools / Pillow versions that do not support the Job 3 kernel (Python 3.13.16 on v2) and would downgrade the kernel torch/numpy.

Install nuplan-devkit with `--no-deps`, then only the scorer import-chain packages in `gpu_jobs/requirements-job3-scorer.txt` (no torch, no numpy pin). Put this in the notebook setup cell after the pinned clones of ic041, Drive-JEPA, and navsim:

```
pip -q install einops timm pytest pyyaml opencv-python-headless
pip -q install --no-deps "nuplan-devkit @ git+https://github.com/motional/nuplan-devkit@ce3c323af01c0d7ec5672f7832ef53f9c679aab0"
pip -q install -r /kaggle/working/code/ic041/gpu_jobs/requirements-job3-scorer.txt
```

## Notebook settings


- Accelerator: **CPU** for session C (cache-prep); **GPU T4** for sessions T, S1 and S2 (one GPU is used even if "T4 x2" is offered). Internet: **On**. Visibility: **Private**. Merge can run on a CPU notebook or on the study machine.
- Run with **Save Version → Save & Run All (Commit)**.
- Read the session length and GPU quota on the Kaggle page and pass the session length minus a margin as `SESSION_SECONDS` (default 32400 = 9 h). Scoring sessions use `--reserve-seconds 300` and `--score-seconds-estimate 1405`.
- Do not enable a paid accelerator.
- Add Input: the v5 extraction kernel output and the job 1 extraction kernel output (T, S1, S2, merge as needed), the private released checkpoint dataset (T, S1, S2), the session-C scoring-asset output (S1, S2), and the session-T checkpoint output (S1, S2). Suggested kernel slugs: `hiddenslave/ic041-job3-cache`, `hiddenslave/ic041-job3-train-arms` (session T), `hiddenslave/ic041-job3-score-s1`, `hiddenslave/ic041-job3-score-s2`.

## HEAD pin

`--assert-head` is required on the Job 3 host and **must equal the final cpu-agent commit that is pushed with this job** (`git -C ic041 rev-parse HEAD` on that checkout, the 40-character tip hash). It is not an ancestor of that tip and is not a constant filled in an earlier commit. A missing flag stops with `stopped:head_pin`. A mismatch stops with `stopped:head_mismatch` before any stream or check. The value is also written to `run_meta.json`.

## Run commands

`--assert-head` is passed at launch and must be the final pushed cpu-agent tip of the checkout (40-character `git rev-parse HEAD`). It is not a constant filled in an earlier commit, so the placeholder below is replaced at launch. Session C may be a CPU notebook and still needs the pin. Sessions C, T, S1, T-resume and S2 run the env gate and therefore need `--drivejepa-dir` and `--navsim-dir`; a missing or non-directory path stops with `stopped:env` and 0 bytes billed. Merge does not run the env gate. Scoring sessions set `--score-workers 8`; this only parallelises official PDM rows and gathers them in token order, so PDMS is unchanged. If a worker path errors, rerun with `--score-workers 0` (serial, 1,405 s/run). Checkpoint and score files are written atomically (tmp then rename). Train sessions resume finished seeds by default (`--no-resume-checkpoints` disables that). Mid-seed progress is also flushed to `ARM_seedN.train_state.pt` after each epoch and used if a later start finds no finished `.pt`.

**Remaining launch order:** S1 (restartable; already specified), then S2A4 (A4 seeds 0–4 only), then the CPU merge. A5 is not trained, so T-resume and S2 are not launched. Exact commands follow Session C / Session T (already run; Session T is kept as the reference train command).

### Session C — cache-prep (CPU preferred; 4,153,507,771 B once)

Session C runs the env gate, so it needs `--drivejepa-dir` and `--navsim-dir`. It does not need a GPU; `--allow-cpu` is documented here, and the orchestrator also permits a CPU device for `--session cache` without that flag. Do not launch another session C: the v6 cache kernel already packed the assets.

```
python /kaggle/working/code/ic041/tools/run_job3.py \
  --session cache \
  --allow-cpu \
  --work /kaggle/working/job3 \
  --assets-out /kaggle/working/job3/scoring_assets \
  --drivejepa-dir /kaggle/working/code/Drive-JEPA \
  --navsim-dir /kaggle/working/code/navsim \
  --scratch /tmp/ic041_scratch \
  --stream-limit-bytes 6410358417 \
  --session-seconds 32400 \
  --reserve-seconds 300 \
  --assert-head <FINAL_PUSHED_CPU_AGENT_TIP>
```

### Session T — train every adapter, write checkpoints (T4, 0 B)

```
python /kaggle/working/code/ic041/tools/run_job3.py \
  --session train \
  --work /kaggle/working/job3 \
  --checkpoint-out /kaggle/working/job3/checkpoints \
  --assets-dir /kaggle/input/notebooks/hiddenslave/ic041-job3-cache \
  --assets-kernel-slug hiddenslave/ic041-job3-cache \
  --drivejepa-dir /kaggle/working/code/Drive-JEPA \
  --navsim-dir /kaggle/working/code/navsim \
  --navtest-features /kaggle/input/notebooks/hiddenslave/ic041-job2-extract-v5 \
  --train-features /kaggle/input/notebooks/hiddenslave/ic041-job1-extract \
  --navtest-kernel-slug hiddenslave/ic041-job2-extract-v5 \
  --train-kernel-slug hiddenslave/ic041-job1-extract \
  --checkpoint-path /kaggle/input/notebooks/hiddenslave/ic041-job2-ckpt/drive_jepa_perception_free_agent_vitl.ckpt \
  --session-seconds 32400 \
  --reserve-seconds 600 \
  --scratch /tmp/ic041_scratch \
  --assert-head <FINAL_PUSHED_CPU_AGENT_TIP>
```

### Session S1 — score A0 and A1, A1b, A2, A3 (T4, 0 B; attach C + S1 checkpoints). Run this first.

S1 is restartable: each `scores_ARM_seedN.json/.npz` pair is written atomically and is skipped on a later start when both files exist and the per-scene length matches. A passing `v2.json` already in the work directory is reused, so V2 is not scored a second time. `--session score` does **not** require the train session `status.json` to have `final=train_complete`. It loads only the planned S1 trained checkpoints (A1, A1b, A2, A3), verifies each sha256 against `evidence/job3_v6_train/expected_ckpt_sha256.txt`, and does not read A4 or A5 checkpoints or A4/A5 learning-rate records. V2 and scorer preflight use only A0 and the packed scoring assets. `--assert-head` is passed at launch (placeholder below). Conservative wall: ~6.9 T4-h at the serial V2 rate (1,405 s/table).

```
python /kaggle/working/code/ic041/tools/run_job3.py \
  --session score \
  --score-runs S1 \
  --expected-ckpt-sha /kaggle/working/code/ic041/evidence/job3_v6_train/expected_ckpt_sha256.txt \
  --work /kaggle/working/job3 \
  --assets-dir /kaggle/input/notebooks/hiddenslave/ic041-job3-cache \
  --assets-kernel-slug hiddenslave/ic041-job3-cache \
  --checkpoint-dir /kaggle/input/notebooks/hiddenslave/ic041-job3-train-arms \
  --drivejepa-dir /kaggle/working/code/Drive-JEPA \
  --navsim-dir /kaggle/working/code/navsim \
  --navtest-features /kaggle/input/notebooks/hiddenslave/ic041-job2-extract-v5 \
  --train-features /kaggle/input/notebooks/hiddenslave/ic041-job1-extract \
  --navtest-kernel-slug hiddenslave/ic041-job2-extract-v5 \
  --train-kernel-slug hiddenslave/ic041-job1-extract \
  --checkpoint-path /kaggle/input/notebooks/hiddenslave/ic041-job2-ckpt/drive_jepa_perception_free_agent_vitl.ckpt \
  --score-workers 8 \
  --score-seconds-estimate 1405 \
  --session-seconds 32400 \
  --reserve-seconds 300 \
  --scratch /tmp/ic041_scratch \
  --assert-head <FINAL_PUSHED_CPU_AGENT_TIP>
```

### Session S2A4 — score A4 seeds 0–4 only (T4, 0 B; attach C + A4 checkpoints). Run this after S1.

A5 is not trained, so the remaining scoring session is A4 only. S2A4 is restartable in the same way as S1 and S2: each `scores_A4_seedN.json/.npz` pair is written atomically and is skipped on a later start when both files exist and the per-scene length matches. `--session score` does not require `final=train_complete`. It loads only A4 seeds 0–4, verifies each sha256 against `evidence/job3_v6_train/expected_ckpt_sha256.txt`, and does not need A5 checkpoints or `lr_A5.json`. Conservative wall: about 2.6 T4-h if V2 is scored again on a fresh work directory (1,405 s plus five tables at 1,405 s each, plus 0.25 h overhead), or about 2.0 T4-h for the five A4 tables alone. Both fit in a 9 h session. `--assert-head` is passed at launch (placeholder below).

```
python /kaggle/working/code/ic041/tools/run_job3.py \
  --session score \
  --score-runs S2A4 \
  --expected-ckpt-sha /kaggle/working/code/ic041/evidence/job3_v6_train/expected_ckpt_sha256.txt \
  --work /kaggle/working/job3 \
  --assets-dir /kaggle/input/notebooks/hiddenslave/ic041-job3-cache \
  --assets-kernel-slug hiddenslave/ic041-job3-cache \
  --checkpoint-dir /kaggle/input/notebooks/hiddenslave/ic041-job3-train-arms \
  --drivejepa-dir /kaggle/working/code/Drive-JEPA \
  --navsim-dir /kaggle/working/code/navsim \
  --navtest-features /kaggle/input/notebooks/hiddenslave/ic041-job2-extract-v5 \
  --train-features /kaggle/input/notebooks/hiddenslave/ic041-job1-extract \
  --navtest-kernel-slug hiddenslave/ic041-job2-extract-v5 \
  --train-kernel-slug hiddenslave/ic041-job1-extract \
  --checkpoint-path /kaggle/input/notebooks/hiddenslave/ic041-job2-ckpt/drive_jepa_perception_free_agent_vitl.ckpt \
  --score-workers 8 \
  --score-seconds-estimate 1405 \
  --session-seconds 32400 \
  --reserve-seconds 300 \
  --scratch /tmp/ic041_scratch \
  --assert-head <FINAL_PUSHED_CPU_AGENT_TIP>
```

Use a distinct kernel / version (for example `hiddenslave/ic041-job3-score-s2a4`) so S1's flushed scores remain attachable for the merge.

### Session T-resume — train A5 only from the pinned A1–A4 checkpoints (T4, 0 B). Not launched: A5 is not trained.

Checkpoint resume is the default for `--session train` (`--no-resume-checkpoints` retrains every seed). A file is reused when its sha256 matches `--expected-ckpt-sha` (preferred, and the right pin when `checkpoints_manifest.json` is stale), or when it matches the manifest, or when it loads as a complete checkpoint (non-empty `state_dict`) if neither pin covers it. The merged manifest keeps old rows and records the accepted sha256 values. Learning-rate selections are reused from a recorded `lr_ARM.json` beside the checkpoints or in `small/` when present; otherwise they are rerun (deterministic, validation L1 only). The method is unchanged. With the v6 pin file, the 21 A1–A4 checkpoints are accepted and the remaining work is A5 seeds 0–2, plus A5 LR selection if `lr_A5.json` is absent.

A checkpoint and the merged manifest are flushed after every finished seed, including resumed ones. Mid-seed epoch state is written to `ARM_seedN.train_state.pt` so an interruption during A5 can continue from the last finished epoch. `stopped:session` names the remaining arm × seeds. `--assert-head` is passed at launch (placeholder below).

```
python /kaggle/working/code/ic041/tools/run_job3.py \
  --session train \
  --expected-ckpt-sha /kaggle/working/code/ic041/evidence/job3_v6_train/expected_ckpt_sha256.txt \
  --work /kaggle/working/job3 \
  --checkpoint-out /kaggle/working/job3/checkpoints \
  --checkpoint-dir /kaggle/input/notebooks/hiddenslave/ic041-job3-train-arms \
  --assets-dir /kaggle/input/notebooks/hiddenslave/ic041-job3-cache \
  --assets-kernel-slug hiddenslave/ic041-job3-cache \
  --drivejepa-dir /kaggle/working/code/Drive-JEPA \
  --navsim-dir /kaggle/working/code/navsim \
  --navtest-features /kaggle/input/notebooks/hiddenslave/ic041-job2-extract-v5 \
  --train-features /kaggle/input/notebooks/hiddenslave/ic041-job1-extract \
  --navtest-kernel-slug hiddenslave/ic041-job2-extract-v5 \
  --train-kernel-slug hiddenslave/ic041-job1-extract \
  --checkpoint-path /kaggle/input/notebooks/hiddenslave/ic041-job2-ckpt/drive_jepa_perception_free_agent_vitl.ckpt \
  --session-seconds 32400 \
  --reserve-seconds 600 \
  --scratch /tmp/ic041_scratch \
  --assert-head <FINAL_PUSHED_CPU_AGENT_TIP>
```

A5 is the upper-bound arm (`MultiCameraPlanner`, 20 epochs, batch 128, bf16 on CUDA). On the Job 3 v5 T4, one A5 seed after LR selection took 1,769 s (29 min 29 s). LR selection for A5 took 5,285 s (1 h 28 min). One A5 seed is well under 2.5 h on a T4 (the v6 A4 later-seed interval of ~4.5 min scales to about 26–30 min per A5 seed). All three remaining seeds are about 1.5 h if a recorded A5 LR is reused, or about 2.9 h if LR is rerun; both fit in a 9 h session. If the expected-sha file is omitted and the 21 files are not accepted (stale or missing manifest and an unreadable `.pt`), the session would retrain every arm (~7.2–7.8 T4-h).

### Session S2 — score A4 and A5 (T4, 0 B; attach C and T including A5). Not launched: A5 is not trained.

Same as S1 with `--score-runs S2` and a distinct kernel / version (for example `hiddenslave/ic041-job3-score-s2`) so S1's flushed scores remain attachable for the merge. Restartable in the same way as S1. A4 is verified against the expected-sha file; A5 is not in that pin file and is accepted from the T-resume manifest or a complete loadable checkpoint. Conservative wall: ~3.4 T4-h at the serial V2 rate.

```
python /kaggle/working/code/ic041/tools/run_job3.py \
  --session score \
  --score-runs S2 \
  --expected-ckpt-sha /kaggle/working/code/ic041/evidence/job3_v6_train/expected_ckpt_sha256.txt \
  --work /kaggle/working/job3 \
  --assets-dir /kaggle/input/notebooks/hiddenslave/ic041-job3-cache \
  --assets-kernel-slug hiddenslave/ic041-job3-cache \
  --checkpoint-dir /kaggle/input/notebooks/hiddenslave/ic041-job3-train-arms \
  --drivejepa-dir /kaggle/working/code/Drive-JEPA \
  --navsim-dir /kaggle/working/code/navsim \
  --navtest-features /kaggle/input/notebooks/hiddenslave/ic041-job2-extract-v5 \
  --train-features /kaggle/input/notebooks/hiddenslave/ic041-job1-extract \
  --navtest-kernel-slug hiddenslave/ic041-job2-extract-v5 \
  --train-kernel-slug hiddenslave/ic041-job1-extract \
  --checkpoint-path /kaggle/input/notebooks/hiddenslave/ic041-job2-ckpt/drive_jepa_perception_free_agent_vitl.ckpt \
  --score-workers 8 \
  --score-seconds-estimate 1405 \
  --session-seconds 32400 \
  --reserve-seconds 300 \
  --scratch /tmp/ic041_scratch \
  --assert-head <FINAL_PUSHED_CPU_AGENT_TIP>
```

### CPU merge — decision.json from flushed S1 + S2A4 scores (A0–A4)

```
python /kaggle/working/code/ic041/tools/run_job3.py \
  --session merge \
  --work /kaggle/working/job3 \
  --score-inputs /kaggle/input/notebooks/hiddenslave/ic041-job3-score-s1,/kaggle/input/notebooks/hiddenslave/ic041-job3-score-s2a4 \
  --allow-cpu \
  --session-seconds 3600 \
  --assert-head <FINAL_PUSHED_CPU_AGENT_TIP>
```

The merge can also be run on the study machine against extracted `small/` directories. It requires `navtest_stratum_labels.csv` (written by S1) and a `scores_ARM_seedN.json/.npz` for A0 and for every seed of A1, A1b, A2, A3 and A4, then applies the frozen section 10 decision rule. A5 is not required: the rule uses A0, A1best, A2 and A4 only. If A5 tables are absent, `decision.json` records `A5_status=not_run` and predicted effect P4 is not evaluated.


`--navtest-features` and `--train-features` may be the kernel-output mount root; the job looks in that directory, in `private/`, in `job1/private`, in `job2/private`, and in `*/private` for the shards (`job2/private/pass01_*.npz` for navtest; `job1/private/train_*.npz` and `val_*.npz` for job 1). It also accepts the shorter mount `/kaggle/input/<slug>/`, or a path that already points at the `private/` directory. SHA256SUMS.txt is read from the sibling `small/` directory when present (`job1/small/` or `job2/small/`). Feature dirs are resolved and checksums checked **before** any scoring-asset stream; a miss stops with `stopped:features_missing` and 0 bytes billed, and more than one match stops with `stopped:features_ambiguous`. The env gate, the training-path smoke, and V0 also run before the stream; an env or smoke failure is `stopped:env` or `stopped:smoke` with 0 bytes billed. `--assert-head` must be the final pushed cpu-agent tip (see above). The official PDM scorer is built on this host from the extracted metric cache, `NUPLAN_MAPS_ROOT`, and Drive-JEPA `navsim_v1` (`ic041/pdm_score.py`). Scoring assets are downloaded with `ic041/netstream.py` (HTTP/1.1, exit 0, size and sha256, maps sha recorded if unpinned, at most 3 attempts, retried bytes billed, stop if a retry plus later assets would exceed 6,410,358,417 B). CPU tests inject a stand-in scorer and never stream the assets.

A planned stop (`stopped:env`, `stopped:smoke`, `stopped:V0`, `stopped:V2`, `stopped:stream_limit`, `stopped:session`, …) is not a notebook error: the cell does not fail on the orchestrator's non-zero exit code. Write `small_outputs.tar.gz` in every case.

## Small outputs (the only files that come back)

`status.json` / `status.txt`, `run_meta.json`, `log.txt`, `ckpt_sha256.txt`, `maps_sha256.txt`, `env_gate.json`, `training_smoke.json`, `scorer_preflight.json`, `v0.json`, `v2.json`, `validity.json`, `metrics.json`, `decision.json`, `scores_pdms.npz` (per-scene PDMS only, not features), `scores_ARM_seedN.json` / `scores_ARM_seedN.npz` (one flushed official table per arm × seed), `checkpoints_manifest.json`, `assets_manifest.json`, `lr_*.json`, `bootstrap_G.json`, `stratified.json`, `predicted_effects.json`, `navtest_stratum_labels.csv` (token, kinematic label, map, distance, near/far; no features), `navtest_label_counts.json`. `small_outputs.tar.gz` also contains `SHA256SUMS.txt` computed over the other members of that archive. **No per-scene features, no raw images, no metric-cache extract, no maps.** Per-scene labels are metadata of the same kind as the existing token manifests; DATA.md and PREREG forbid raw images and derived per-scene features, not these labels.

Session C completes with `final=cache_complete`. Session T completes with `final=train_complete` only if every trained arm, including A5, has been trained; that is not required for the remaining plan (A5 is not trained). S1 may run without `final=train_complete` as long as the planned S1 checkpoints verify against the expected-sha file. A scoring session completes with `final=score_complete` when every run on its pre-listed set has been flushed, or `stopped:session` if the time guard fires after writing the finished runs; a later start of the same `--score-runs` set skips already-verified tables. The study **completes** when the CPU merge writes `decision.json` from A0–A4 and `status.json` has `final=complete` with a KILL, GO or INCONCLUSIVE verdict under the pre-registered rule (or INVALID if a validity check could not be kept). A5 is reported as not run; P4 is not evaluated. If V0 or V2 fails, stop; do not use trained-arm PDMS for the decision; do not change the eval set; do not raise the stream cap; do not restart.
