# GPU job 2: frozen-encoder token features for the full navtest split (Kaggle notebook recipe)

**What it does.** Runs inference only (nothing is trained) with the released Drive-JEPA perception-free checkpoint: Step 0 checks on navtest, then **one pass over the 32 OpenScene navtest camera archives**, writing front/left/right (F0, L0, R0) token features for **every scene of the frozen pre-registration’s navtest eval set** (`PREREG.md` §5: the full NAVSIM v1 `navtest` filter, 12,146 tokens in 136 logs). It reruns the Step 0 items and cache-fidelity check C1 on navtest, then token-health C2 and count check C3. The eval set is not subsetted or otherwise changed. Its outputs contain no evaluation result of any arm and no PDMS/EPDMS. Trained arms are run only after every extraction check below has passed.

**Archives (fixed from metadata only, before any frame or feature is read).** Hugging Face publishes `openscene_sensor_test_camera_{0..31}.tgz` under `openscene-v1.1/openscene_sensor_test_camera/` and a shard-to-log index `openscene_sensor_test_0-31.json`. Crossed with the pinned navtest scene filter (136 logs, SHA-256 in `CHECKSUMS.md` and `evidence/navtest_plan.json`), **every one of the 32 shards holds at least one navtest log** (3–5 each; all 136 logs are present; 0 missing). The list, sizes and LFS SHA-256 values are fixed in `evidence/navtest_plan.json` (`tools/plan_navtest.py`). Unlike the navtrain `current_n`/`history_n` archives, each test-camera shard holds the frames of its logs (member names `openscene-v1.1/sensor_blobs/test/<log>/<CAM>/<hash>.jpg`); metadata paths are `<log>/<CAM>/<hash>.jpg`. The same frame store and encoder (`ic041/extract.py::WindowEngine`, `tools/extract_features.py::run_pass`) stream each archive **once**, keep needed F0/L0/R0 frames, and encode a clip as soon as both of its frames are stored.

**Checkpoint (attached, not streamed).** Job 1 wrote the released checkpoint to scratch (`/tmp/ic041_scratch/drive_jepa_perception_free_agent_vitl.ckpt` when that scratch path was set). The private output’s `SHA256SUMS.txt` lists only the 38 feature shards (`pass01_*.npz`, `train_*.npz`, `val_*.npz`); `ckpt_sha256.txt` records the hash of the file, not the file itself. The checkpoint is therefore **not** in job 1’s notebook output and cannot be mounted from it. Attach a **private** Kaggle dataset that contains the same released file (3,720,285,081 B, SHA-256 `982960aed9e82900584d20c676ba9a7498add912bed94a3e7fa5f4d22bff6237` as in `CHECKSUMS.md`) and pass `--checkpoint-path` (alias of `--ckpt`) to that file, typically `/kaggle/input/<dataset-slug>/drive_jepa_perception_free_agent_vitl.ckpt`. The orchestrator hashes the file and compares it with `CHECKSUMS.md` **before Step 0**. On a mismatch or a missing path it stops with `stopped:ckpt_hash` or `stopped:ckpt_missing`, writes `small_outputs.tar.gz`, and **does not download** the checkpoint.

**Compute and study-budget arithmetic.** Free Kaggle notebook only: one T4 GPU (16 GB), internet on, **$0**. No paid compute is used or required.

```
Study cap (whole study):                         304.000 GB
Job 1 (training-subset extraction), measured:    160.8 GB
Checkpoint (attached; counted in the study total): 3.72 GB   (3,720,285,081 B)
Job 2, first attempt (stopped at Step 0):          1.076034809 GB
                                                             (1,076,034,809 B)
Job 2, second attempt (stopped at Step 0):         1.053366009 GB
                                                             (1,053,366,009 B)
Job 2, third attempt (stopped at Step 0):          1.065787129 GB
                                                             (1,065,787,129 B;
                                                              metadata 476,034,809 B
                                                              + heads 589,752,320 B)
Job 2, fourth attempt (stopped at Step 0):         0.792809209 GB
                                                             (792,809,209 B;
                                                              metadata 476,034,809 B
                                                              + heads 316,774,400 B)
Hard cap of this job:                            131,338,495,073 B
                                                 131.338495073 GB
  Enforced as the integer 131338495073, not as a rounded GB value.
  CLI: --stream-limit-bytes 131338495073
Later scoring assets (not streamed in this job):
  metric_cache.tar           3,182,510,080 B     3.182510080 GB
  nuPlan maps                  970,997,691 B     0.970997691 GB
  subtotal                   4,153,507,771 B     4.153507771 GB

Study identity (byte figures):
  160.8 + 3.72 + 1.076034809 + 1.053366009 + 1.065787129 + 0.792809209 + 131.338495073 + 4.153507771 = 304.000 GB
  160.8e9 + 3.72e9 + 1,076,034,809 + 1,053,366,009 + 1,065,787,129 + 792,809,209 + 131,338,495,073 + 4,153,507,771
    = 304,000,000,000 B

The third attempt did not start the 32-archive pass (0 of 32 archives read).
There is no resume state. A later run that starts at archive 0 is the first
pass, not a restart.

Expected stream versus this cap. The orchestrator bills the bytes actually
read from each Step 0 head (store the first 32 complete F0/L0/R0 frames in
pickle order, or stop at 500 MB; do not stop at the first CAM_R0). Heads
re-read at Step 0 are counted inside the cap.

  32 camera archives     127,882,665,618 B   (127.882665618 GB; min 1,629,921,998 B, max 8,642,383,588 B)
  test metadata              476,034,809 B   (  0.476034809 GB; SHA-256 871ba786…c6dca1ab)
  ------------------------------------------------
  Archives + metadata    128,358,700,427 B   (128.358700427 GB)
  under the cap by         2,979,794,646 B   (131,338,495,073 − 128,358,700,427)

  Step 0 heads, v3 size      589,752,320 B   (  0.589752320 GB; lower bound if heads
                                             are re-read at the third-attempt size;
                                             path-targeted store may read more,
                                             still at most 500 MB per shard)
  released checkpoint                  0 B   (attached from a private input; not streamed)
  ------------------------------------------------
  Total with v3-sized heads
                         128,948,452,747 B   (128.948452747 GB)
  under the cap by         2,389,042,326 B   (131,338,495,073 − 128,948,452,747)

Fit check (worst-case heads 2 × 500 MB = 1,000,000,000 B):
  archives 127,882,665,618 + metadata 476,034,809 + worst-case heads 1,000,000,000
    = 129,358,700,427 B (129.358700427 GB)
  under the cap by 1,979,794,646 B (131,338,495,073 − 129,358,700,427), about 1.98 GB.
  That margin is larger than the smallest archive (1,629,921,998 B), so one retry fits.
  If the running total would exceed 131,338,495,073 B, the job stops and reports.
```

The 32-archive byte count is the sum of the Hub sizes in `evidence/hf_openscene_test_camera_tree.json`, recorded in the plan. Fit check: archives 127,882,665,618 + metadata 476,034,809 + worst-case heads 1,000,000,000 = 129,358,700,427 B, under the 131,338,495,073 B cap by 1,979,794,646 B (about 1.98 GB), which is larger than the smallest archive (1,629,921,998 B), so one retry fits. If the running total would exceed the cap, the job **stops and reports**. Retried bytes count toward the cap. If the cap would be exceeded on a retry, the job **stops and reports**; the cap is **not** raised. Before a retry of a navtest archive, if the bytes already read on that archive (failed attempts included) plus the archive's plan size would exceed the remaining budget, the job stops with `stream_limit` and does not start that retry. Do not relaunch a notebook that still uses a fixed 300 MB item-2 head (that rule stopped when a 300 MB head of `openscene_sensor_test_camera_1` contained no CAM_R0). The same download checks as job 1 apply to the archives and the metadata: curl exit code 0, byte count equal to the server’s size, SHA-256 equal to the published LFS checksum and to the plan, tar not truncated; **at most 3 attempts per archive**, then `truncated_stream`.

`metric_cache.tar` and the nuPlan maps are **not** streamed in this job: they are used for PDM scoring, which happens after the extraction checks pass and after trained arms have been run. Nothing in this job scores an arm.

**Time.** Estimated wall time **1.5–2.5 T4-hours** on one T4 (job 1 took 1.34 T4-h for 160.8 GB and 18,368 scenes; this job streams about 129 GB and encodes 12,146 scenes × 3 views). At a conservative 30 MB/s the archives alone are about 1.2 h; Step 0, C1 and C2 are on top. This is well under a 12 h Kaggle session and under a remaining weekly GPU quota of about 20 T4-hours, so the free tier is enough.

**Disk plan.** `/kaggle/working` (20 GB): features only, about 2.4 GB (12,146 scenes, `pass01_KK.npz`, ≈ 196 KB per scene) plus small outputs. Scratch is the large `/tmp` of the Kaggle container (about 2.7 TB free in job 1; `/kaggle/temp` does not exist there): frame store about 15–30 GB (at most 12,146 × 6 frames of 256×512×3 uint8, often less because adjacent scenes share frames), token memmap about 2.4 GB, checkpoint 3.7 GB, kept metadata under 1 GB. The orchestrator picks `--scratch`, else `/kaggle/temp`, else `/tmp/ic041_scratch` (if at least 60 GB free), else `working/scratch`, and writes the choice and free space to `env_report.json`.

**If a session is lost partway: stop and report.** Same-session continuation after the last *verified* archive is allowed (frame store, tokens and progress stay on scratch). Scratch does not survive a new session. If a session ends before the pass finishes (time, stream limit, `truncated_stream`, disconnect, or any other stop), **do not start a new session that re-streams archives already read, and do not restart the pass from the first archive**. A from-scratch restart would count a second stream against the 131,338,495,073 B cap and the 304.000 GB study total. The incomplete outputs and `small_outputs.tar.gz` are the report. A new session is used only to read a *finished* earlier run (Add Input → Notebook Output of a run whose `status.json` has `final=complete`).

The orchestrator, the streaming reader, the frame store and the encoder path are the job-1 code (`tools/run_job2.py` calls `tools/extract_features.py::run_pass` and `ic041/netstream.py`). Everything except the real encoder forward and the real network streams was tested on CPU with a stand-in encoder and synthetic navtest-layout archives (`tests/test_navtest_job2.py`, `tests/test_archive_preprocess.py`).

## Notebook settings (before the first run)
- Accelerator: **GPU T4** (one GPU is used even if "T4 x2" is offered). Internet: **On**. Visibility: **Private** (features are licence-restricted, non-commercial; they stay in the notebook's private output and are never copied elsewhere).
- Run with **Save Version → Save & Run All (Commit)** so the run continues unattended and its `/kaggle/working` output is kept. An interactive session loses its files when it ends.
- Read the session length and GPU quota shown by the Kaggle page (Kaggle documents 12 h per session, 20 GB of `/kaggle/working`, and a weekly GPU quota of about 30 h; the page shows the live numbers) and pass the session length minus a margin as `SESSION_SECONDS` below. The notebook prints its own report at the start (cell 2) and stops cleanly before the limit.
- Do not enable a paid accelerator.
- **Add Input:** a private dataset whose only large file is the released checkpoint `drive_jepa_perception_free_agent_vitl.ckpt` (3,720,285,081 B, SHA-256 `982960ae…6237`). Job 1’s notebook output does not contain this file (its `SHA256SUMS.txt` lists only feature shards). Set `--checkpoint-path` in cell 3 to the file under `/kaggle/input/`.

## Cells

**Cell 1: code and dependencies** (pinned commits; NAVSIM supplies only the scene-filter YAML; neither NAVSIM nor nuPlan is imported)
```bash
%%bash
set -e
pip -q install einops timm pytest pyyaml opencv-python-headless
mkdir -p /kaggle/working/code && cd /kaggle/working/code
git clone -q https://github.com/linhanwang/Drive-JEPA && git -C Drive-JEPA checkout -q 548bb8215e3aae18e162a0f12f1ba83b4d3eb57e
git clone -q https://github.com/autonomousvision/navsim && git -C navsim checkout -q 0a380a9063d7162ec93d0f51e9990ebac585f720
git clone -q -b cpu-agent https://github.com/sudeshgm/ic041-side-view-adapter ic041
git -C ic041 rev-parse HEAD
```

**Cell 2: environment report** (internet, GPU, disk, memory, session budget; written to `env_report.json` by the orchestrator too, which refuses to continue if internet is off, no GPU is visible, or less than 15 GB of disk is free)
```python
import sys, json; sys.path.insert(0, "/kaggle/working/code/ic041")
from ic041.envinfo import env_report
SESSION_SECONDS = 32400              # 9 h; set to the session length shown by the page minus a margin
print(json.dumps(env_report(session_seconds=SESSION_SECONDS), indent=1))
```

**Cell 3: run.** One pass takes a couple of hours, so run it once with Save & Run All. A restart **in the same session** continues after the last verified archive (frame store, tokens and progress are kept on scratch); a finished pass is not redone. If the session is lost before the pass finishes, stop and report (see above); do not start a new session to redo the pass. A planned stop of the orchestrator (for example `stopped:truncated_stream` or `stopped:stream_limit`) is not a notebook error: the cell does not fail on the orchestrator's exit code.
```python
import subprocess, os
C = "/kaggle/working/code"
cmd = ["python", f"{C}/ic041/tools/run_job2.py", "--work", "/kaggle/working/job2",
       "--drivejepa-dir", f"{C}/Drive-JEPA", "--navsim-dir", f"{C}/navsim",
       "--plan", f"{C}/ic041/evidence/navtest_plan.json",
       "--stream-limit-bytes", "131338495073",
       "--checkpoint-path", "/kaggle/input/notebooks/hiddenslave/ic041-job2-ckpt/drive_jepa_perception_free_agent_vitl.ckpt",
       "--session-seconds", str(SESSION_SECONDS),
       "--scratch", "/tmp/ic041_scratch"]
print(" ".join(cmd))
rc = subprocess.call(cmd)
print("RUN_JOB2_RC", rc)
```

## What the orchestrator does (`tools/run_job2.py`)
1. **Environment.** Same checks as job 1 (`env_report.json`; stops with `stopped:no_internet | no_gpu | low_disk | low_scratch`). Scratch selection is the same.
2. **Scene-filter pin.** SHA-256 of the NAVSIM `navtest.yaml` must equal the plan (`46a60ff79c4bee40da8a6234c7dde2f4e77fac882cf332445427dc5bbeffa6e2`).
3. **Checkpoint (attached, never downloaded).** Requires `--checkpoint-path` (or `--ckpt`) pointing at the released file on an attached private input. Hashes it and requires SHA-256 `982960aed9e82900584d20c676ba9a7498add912bed94a3e7fa5f4d22bff6237` (`CHECKSUMS.md`) before Step 0. On a mismatch: `stopped:ckpt_hash`, tarball written, no download. On a missing path: `stopped:ckpt_missing`, tarball written, no download. The encoder is built as in job 1, without the 5.13 GB initialisation file (`ic041/released.py`).
4. **Metadata.** Streams `openscene_metadata_test.tgz` once (476,034,809 B, SHA-256 `871ba786da584e03f5151924674ab006e83782f796a979ee5dd144b5c6dca1ab`) and keeps the pickles of the 136 navtest logs and of the Step 0 head logs (the first log of each named head archive in the plan), even when a head log is not in the navtest filter (`tools/fetch_navtrain_meta.py`). Those extra pickles are metadata only and are used only in Step 0; item 3 and the eval set still use only the 12,146-token / 136-log navtest filter. Size or hash mismatch, or a missing navtest pickle, stops the job. A missing head-log pickle is left for item 2 to fail with `missing_pickle`.
5. **Step 0** (`tools/step0_checks.py`; stops and reports if any item fails; writes `step0_report.md` and `step0_stats.json`), rerun on navtest:
   - item 1, encoder: same as job 1 (output `[1,512,1024]` finite, 303,885,312 parameters, tokens `[1,128,256]`);
   - item 2, archive layout: for each of the first two plan shards (`openscene_sensor_test_camera_0` and `_1`), the head log's metadata pickle is loaded and the first 32 frames in pickle order whose F0, L0 and R0 `data_path` values all exist are the store targets. A tar member is stored only if its relpath is in that target set. Scanning continues until every target image is stored, or until 500 MB, and does not stop at the first CAM_R0. Sampled images are 1080×1920 and the server size is reported. The target-frame count, stored complete-frame count, first-seen byte offset of R0 (and of F0 and L0 when seen), the camera counts, the bytes actually read, the stop reason (`needed_frames_stored`, `max_bytes`, `eof`, or `missing_pickle`), and a sample (or hash) of stored member names are recorded. If the head log's pickle is missing, item 2 fails clearly. If R0 is not found within 500 MB, item 2 fails, the camera counts are reported, and the 32-archive pass does **not** start. This is not waived. If the 500 MB cap is hit after R0 has been seen but fewer than 32 target frames of some needed camera were stored, item 2 still passes on the R0-seen / decode / size rule and the counts are recorded. The orchestrator adds the bytes actually read, not a fixed 2 × 300 MB or 2 × 500 MB, to the stream total;
   - item 3, metadata: 12,146 scenes found, 20 random scenes have well-formed F0/L0/R0 paths at t and t−1;
   - item 4, side-crop token statistics on 8 real navtest scenes: criteria S1–S5 (same as job 1 / `PREREG.md`). Matching is by metadata `data_path`. At least six complete F0/L0/R0 frames are required. If fewer are found, the report names whether the `--head-mb` cap was hit or the stored members did not match the metadata (it does not always say to increase `--head-mb`). If the two heads do not share enough consecutive frames, static clips are used and the report says so;
   - item 5, `tests/test_archive_preprocess.py` passes, including bit-identity with the upstream front-view preprocessing.
6. **Single pass over the 32 archives** (order n = 0…31). For each archive: stream it once with the job-1 verified-streaming path (HTTP/1.1, curl exit 0, size and SHA-256 equal to the Hub and to the plan, tar not truncated; at most 3 attempts; staged frames rolled back on failure). Needed F0/L0/R0 frames are staged, committed only when the archive is verified, and encoded when both frames of a (scene, view) are stored. Scenes lacking any of the six frames after the last archive are counted, not guessed, and cause N2 to fail (the eval set is not changed). A missing CAM_R0 on any scene still fails N2. Writes `pass01_KK.npz`, `log_archive_map.json` and `pass01_meta.json`.
   Before each archive the orchestrator checks time left, streamed volume against the **131,338,495,073 B** cap (including metadata, the bytes actually read from Step 0 heads, and retried bytes; the checkpoint is not streamed) and free scratch space, and stops with `time`, `stream_limit` or `low_scratch` if any would be exceeded. Completeness is evaluated only after all 32 archives are verified (`pass01_incomplete.json` if the pass ends early).
   After the pass, **C1** runs on 64 navtest scenes (same tolerance as job 1 / V1: max |x|,|y| difference ≤ 0.01 m, all outputs finite).
7. **Manifest and checks.** Writes `manifest_navtest_tokens.csv` (token, log, timestamp, map; no paths) for all 12,146 scenes, C2 (S1–S5 on 2,000 navtest scenes, order SHA-256(token + "ic041")), C3 (12,146 scenes, 136 logs, 0 dropped, 0 missing filter tokens), `SHA256SUMS.txt`, `run_meta.json`, `checks.md`, and the small-output tarball.
8. **Every stop path** still writes `status.json`, `run_meta.json`, `SHA256SUMS.txt` (of whatever shards exist), a `checks.md` that lists what was and was not done, and `small_outputs.tar.gz`.

## Pass/fail criteria (fixed before any navtest token is seen)
**Step 0:** all five items pass, including S1–S5 on ≥ 6 navtest scenes (target 8).
**Verified streaming:** all 32 archives verified (size and SHA-256 equal to the plan and the Hub, curl exit 0, no truncated tar).
**N1:** every one of the 136 navtest-filter logs is seen in a verified archive (136/136).
**N2:** every one of the 12,146 navtest-filter scenes is complete (12,146/12,146). A missing CAM_R0 on any scene fails N2. A shortfall is a failed check, not a reason to drop scenes from the eval set.
**C1 (V1, cache fidelity):** maximum |x| and |y| difference ≤ 1e-2 m on 64 navtest scenes, all outputs finite; the heading difference (rad) is reported.
**C2:** S1–S5 hold on 2,000 navtest scenes.
**C3:** 12,146 scenes, 136 logs, 0 dropped, 0 missing filter tokens.
**Non-finite tokens:** 0.
**Stream:** streamed volume ≤ 131,338,495,073 B (131.338495073 GB).

**Stops** (partial outputs kept, `status.json` names the reason): Step 0 fails; checkpoint missing or SHA-256 mismatch (`stopped:ckpt_missing` / `stopped:ckpt_hash`; no download); metadata or filter-YAML hash/size differs; `truncated_stream`; C1, C2 or C3 fails; N1 or N2 fails (`completeness_failed`); any non-finite token; streamed volume would exceed 131,338,495,073 B (`stream_limit`; if a retry would exceed the cap the job stops and reports, and the cap is not raised); time left is below the next archive’s estimate plus the reserve (`time`); complete scenes ≠ 12,146 (`incomplete_eval_set`); no GPU/internet/disk/scratch.

## Files
**Private (stay in the notebook’s `/kaggle/working/job2/private/`, never copied elsewhere; licence-restricted):** `pass01_KK.npz` (≈ 196 KB per scene; keys `tokens` N×3×128×256 fp16 in the order F0, L0, R0; `status`, `gt`, `front_traj`, `ego_pose`, `token`, `log_name`, `map_location`), `manifest_navtest.csv` (with image paths), `pass01_paths.txt`. Feature shards stay in the private notebook output. Nothing larger than the small tarball is copied off the notebook, and nothing over 1 GB is copied to any other machine.

**Small outputs that come back (≤ 20 MB, one file `job2/small/small_outputs.tar.gz`, also present individually in `job2/small/`):**
`env_report.json`, `step0_report.md`, `step0_stats.json`, `c1.json`, `c2.json`, `c3.json`, `checks.md`, `manifest_counts.json`, `manifest_navtest_tokens.csv` (token, log, timestamp, map; no paths), `SHA256SUMS.txt` (a SHA-256 for every shard), `ckpt_sha256.txt`, `log_archive_map.json`, `pass01_stream_failure.json` (only if an archive failed verification), `pass01_incomplete.json` (only if the pass stopped early), `run_meta.json` (package versions, checkpoint hash, git commits, arguments), `status.json`, `status.txt`, `log.txt`, and `pass01_meta.json` (per-archive attempts, bytes, timings, completeness record). Download the tarball from the notebook’s Output tab: the notebook cannot push to GitHub.

The statistics files contain aggregates only. After a passing run, commit `step0_stats.json`, `c1.json`, `c2.json`, `c3.json`, `manifest_counts.json` and `SHA256SUMS.txt` to the repository; do not commit shards.

## After the run
Read `checks.md` and `step0_report.md`. The job **passes** only if every item in the pass/fail list above holds and `status.json` has `final=complete`. If it passes, cached navtest features may be used for later scoring and, after that, for trained arms. If any item fails or the session is lost partway, stop and report; do not change the eval set, do not raise the stream cap, and do not restart the pass from the first archive.
