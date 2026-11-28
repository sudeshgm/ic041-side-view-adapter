# GPU job 1: frozen-encoder token features for the training and validation subsets (Kaggle notebook recipe)

**What it does.** Runs inference only (nothing is trained) with the released Drive-JEPA perception-free checkpoint: Step 0 checks, then, one archive pair at a time, front/left/right (F0, L0, R0) token features for the training and validation subsets of the pre-registration (`PREREG_DRAFT.md` §5), manifests, and checks C1–C3. It settles two **[VERIFY]** items by explicit criteria: *side crops* (S1–S5) and *pairing* (P1–P2), both defined in `ic041/stepchecks.py` and `PREREG_DRAFT.md`. Its outputs contain no evaluation result of any arm.
**Compute.** Free Kaggle notebook only: one T4 GPU (16 GB), internet on, $0. OpenScene data is streamed (about 7 GB of metadata plus archive pairs 1, 2, … read once, ≈ 74 GB for pairs 1–7); nothing large is kept except the features (≈ 4.3 GB per 22k scenes, twice when the shards are re-cut, ≈ 9 GB in total).
**Code.** `tools/run_job1.py` (this notebook's single entry point) calls `tools/step0_checks.py`, `tools/extract_features.py`, `tools/fetch_navtrain_meta.py`, `tools/build_train_manifest.py` and the `ic041/` package. Everything except the real encoder forward and the real network streams was tested on CPU with a tiny stand-in encoder, a fake checkpoint, and synthetic metadata and archives (`tests/test_job1_pipeline.py`, `tests/test_netstream.py`: Step 0, per-pair pairing record, C1, resume, time stop, pairing stop, no-GPU refusal, verified streaming against a local HTTP server that cuts streams, retries, the 3-attempt stop and the stop-path reports).

## Notebook settings (before the first run)
- Accelerator: **GPU T4** (one GPU is used even if "T4 x2" is offered). Internet: **On**. Visibility: **Private** (features are licence-restricted, non-commercial; they stay in the notebook's private output and are never copied elsewhere).
- Run with **Save Version → Save & Run All (Commit)** so the run continues unattended and its `/kaggle/working` output is kept. An interactive session loses its files when it ends.
- Read the session length and GPU quota shown by the Kaggle page (Kaggle documents 12 h per session, 20 GB of `/kaggle/working`, and a weekly GPU quota of about 30 h; the page shows the live numbers) and pass the session length minus a margin as `SESSION_SECONDS` below. The notebook prints its own report at the start (cell 2) and stops cleanly before the limit.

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
SESSION_SECONDS = 9 * 3600          # set to the session length shown by the page minus a margin
print(json.dumps(env_report(session_seconds=SESSION_SECONDS), indent=1))
```

**Cell 3: run (and resume).** Re-running the same cell resumes: finished phases and finished archive pairs are skipped. In a **new** session, add the earlier version's output as an input (Add Input → Notebook Output) and set `RESUME` to its `job1` folder. A planned stop of the orchestrator (for example `stopped:truncated_stream`) is not a notebook error: the cell does not fail on the orchestrator's exit code.
```python
import subprocess, os
RESUME = ""    # e.g. "/kaggle/input/<earlier-notebook-slug>/job1"; empty on the first run
C = "/kaggle/working/code"
cmd = ["python", f"{C}/ic041/tools/run_job1.py", "--work", "/kaggle/working/job1",
       "--drivejepa-dir", f"{C}/Drive-JEPA", "--navsim-dir", f"{C}/navsim",
       "--session-seconds", str(SESSION_SECONDS), "--target-scenes", "24000", "--max-pairs", "12"]
if RESUME: cmd += ["--resume-from", RESUME]
rc = subprocess.run(cmd, check=False).returncode   # progress is also written to job1/small/log.txt and status.json
print("RUN_JOB1_RC", rc)
```

**Cell 4: show the small outputs** (each file only if it exists; nothing is chained with `&&`, so a missing file cannot fail the cell)
```python
import os
S = "/kaggle/working/job1/small"
for f in ("status.txt", "checks.md", "step0_report.md"):
    p = os.path.join(S, f)
    print(f"=== {f} ===")
    print(open(p).read()[:6000] if os.path.exists(p) else "(not written)")
t = os.path.join(S, "small_outputs.tar.gz")
print("tarball:", f"{os.path.getsize(t)} bytes" if os.path.exists(t) else "(not written)")
```

## What the orchestrator does (`tools/run_job1.py`)
1. **Environment.** Writes `env_report.json` (internet to Hugging Face and GitHub, GPU name/memory, disk, RAM, session budget). Stops with `status.json: final = stopped:no_internet | no_gpu | low_disk | low_scratch` if a requirement is missing (needs ≥ 15 GB free in the working folder and ≥ 12 GB where the temporary store is kept).
   **Scratch.** The temporary store of previous frames (≈ 4–12 GB per pair, removed after each pair) goes to `/kaggle/temp` when that folder exists and is writable. If it is missing, the store goes to `scratch/` under the working folder (the same disk as the features, with the free-space check above, repeated before every pair), and `env_report.json` records which was used. `--scratch PATH` overrides this (the first Kaggle run's environment report showed a large `/tmp`).
2. **Checkpoint.** Downloads `drive_jepa_perception_free_agent_vitl.ckpt` (3,720,285,081 B) from `https://huggingface.co/datasets/LinhanWang/Drive-JEPA/resolve/main/` and verifies SHA-256 `982960aed9e82900584d20c676ba9a7498add912bed94a3e7fa5f4d22bff6237` (stop on mismatch). The released encoder (292 `image_encoder.*` tensors, fine-tuned inside the checkpoint), `image_fc` and the planner (396 tensors) are loaded with `strict=True`. The encoder is built with the same constructor call as the pinned `init_module`, without the separate 5.13 GB initialisation file, which `init_module` would otherwise load unconditionally and which is not needed once the released weights are loaded (`ic041/released.py`).
3. **Metadata.** Streams `openscene_metadata_trainval.tgz` (7,052,210,642 B) once and keeps the pickles of the 1,192 navtrain logs (`tools/fetch_navtrain_meta.py`).
4. **Step 0** (`tools/step0_checks.py`; stops and reports if any item fails; writes `step0_report.md` and `step0_stats.json`):
   - item 1, encoder: loads, output `[1,512,1024]` finite, 303,885,312 parameters, tokens `[1,128,256]`;
   - item 2, archive layout: first ≈ 300 MB (`--head-mb`) of `navtrain_current_1` and `navtrain_history_1`: `CAM_F0/L0/R0` present in both, images 1080×1920;
   - item 3, metadata: 103,288 scenes found, 20 random scenes have well-formed F0/L0/R0 paths at t and t−1;
   - item 4, **side-crop token statistics** on 8 real scenes: criteria S1–S5 (below). If the two archive heads do not share enough consecutive frames, static clips (the same frame at t−1 and t) are used and the report says so (`static_clip_fallback`);
   - item 5, `tests/test_archive_preprocess.py` passes, including bit-identity with the upstream front-view preprocessing.
5. **Archive pairs n = 1, 2, …** (`tools/extract_features.py::run_pair`): stream `history_n` once and keep the previous frames (256×512×3 uint8) in the temporary store; stream `current_n` once and encode each needed frame at once with its previous frame as a 2-frame clip (ImageNet normalisation, fp16 autocast, eval, no_grad; 2×2 average pooling; `image_fc`); scenes lacking any of the six frames are dropped and counted; write `pairNN_KK.npz` shards (keys `tokens` N×3×128×256 fp16 in the order F0, L0, R0; `status`, `gt`, `front_traj`, `ego_pose`, `token`, `log_name`, `map_location`), `pairNN_meta.json` (written last, it marks the pair as finished) and `pairNN_paths.txt`.
   **Verified streaming.** Downloads use `curl --http1.1 --retry 5 --retry-all-errors` (a first run ended early with `curl: (92) HTTP/2 stream ... INTERNAL_ERROR`, which the tar reader had taken for a short archive). For each archive, **before anything is scored**: the curl exit code must be 0; the number of bytes streamed must equal the server's size (`X-Linked-Size` of the Hub, else the HEAD Content-Length); the SHA-256 of the streamed bytes must equal the published LFS checksum (`X-Linked-ETag`) when the Hub gives one; and the tar reader must not report a truncated stream. A pair whose archive fails any of these is **retried from the start, at most 3 attempts**; then the job stops with reason `truncated_stream` and writes `pairNN_stream_failure.json` (per attempt: bytes, expected size, checksum comparison, curl exit code and message). P1/P2 are never computed on an unverified archive. Bytes of every attempt, retried ones included, count toward the 100 GB limit. (curl's own mid-stream retry writes the already-sent prefix to the pipe again and still exits 0; the byte count and checksum catch that, and the pair is retried.)
   The pairing record (logs in `current_n`, in `history_n`, in both, complete scenes) is then evaluated against P1–P2.
   After the first pair, **C1** runs on 64 scenes (`ic041/checks.py`): the pinned `DriveJEPAModel` (encoder in fp32, `nuplan` and the NAVSIM enum stubbed, `init_module` replaced by the encoder above, the released tensors loaded with `strict=True`) is fed the raw preprocessed clips and compared with the cached-F0-token path.
   Before each pair the orchestrator checks the time left (estimate from the slowest finished pair, ×1.25, plus a 30 min reserve), the streamed volume (limit 100 GB including metadata, checkpoint and retried bytes) and the free scratch space, and stops with a reason if any would be exceeded. It stops after a pair at which the cumulative number of complete scenes reaches 24,000 (so that ≈ 20,000 training and ≈ 2,000 validation scenes exist after the log-based split), or after n = 12.
6. **Manifests and checks.** Applies pre-registration §5 (sort by SHA-256(token + "ic041"); logs with SHA-256(log) mod 10 = 0 are validation logs; first 20,000 training and 2,000 validation scenes of the candidates), cuts `train_KK.npz` and `val_KK.npz`, computes C2 (token health on the first 2,000 training scenes, same criteria S1–S5) and C3 (counts), `SHA256SUMS.txt`, `run_meta.json`, `checks.md`, and bundles the small outputs.
7. **Every stop path** (failed Step 0, failed pairing or C1, non-finite token, `truncated_stream`, no GPU/internet/disk/scratch, no scenes, an error while finalising) still writes `status.json`, `run_meta.json`, `SHA256SUMS.txt` (of whatever shards exist), a `checks.md` that lists what was and was not done, and `small_outputs.tar.gz`.

## Pass/fail criteria (fixed before any real token is seen)
**[VERIFY] side crops: resolved iff all hold on ≥ 6 scenes.** S1 every token of F0, L0, R0 is finite. S2 for each side view the median over the 256 channels of SD_side/SD_front is in [0.1, 10]. S3 at least 90% of channels have that ratio in [0.1, 10]. S4 mean over scenes of cos(mean L0 token, mean R0 token) < 0.99. S5 the SD across scenes of the per-scene mean token (median over channels) exceeds 1e-3 × the median per-channel token SD of the same view.
**[VERIFY] pairing: resolved iff for every pair processed** P1 ≥ 90% of the logs seen in `current_n` are also seen in `history_n`, and P2 the number of complete scenes ≥ 0.5 × the number of navtrain-filter scenes in the logs seen in both.
**Cache fidelity (V1/C1):** maximum |x| and |y| difference ≤ 1e-2 m on 64 scenes, all outputs finite; the heading difference (rad) is reported.
**Stops** (partial outputs kept, `status.json` names the reason): Step 0 fails; checkpoint hash differs; `truncated_stream` (an archive is still unverified after 3 attempts); P1 or P2 fails on a verified pair; C1 fails; any non-finite token; streamed volume would exceed 100 GB (`stream_limit`); time left is below the next pair's estimate plus the reserve; no GPU/internet/disk/scratch.

## Files
**Private (stay in the notebook's `/kaggle/working/job1/private/`, never copied elsewhere; licence-restricted):** `pairNN_KK.npz`, `train_KK.npz`, `val_KK.npz` (≈ 196 KB per scene), `manifest_train.csv`, `manifest_val.csv` (with image paths), `pairNN_paths.txt`.
**Small outputs that come back (≤ 20 MB, one file `job1/small/small_outputs.tar.gz`, also present individually in `job1/small/`):** `env_report.json`, `step0_report.md`, `step0_stats.json`, `c1.json`, `c2.json`, `c3.json`, `checks.md`, `manifest_counts.json`, `manifest_train_tokens.csv`, `manifest_val_tokens.csv` (token, log, timestamp, map; no paths), `SHA256SUMS.txt` (a SHA-256 for every shard), `ckpt_sha256.txt`, `pairNN_stream_failure.json` (only if a pair failed verification), `run_meta.json` (package versions, checkpoint hash, git commits, arguments), `status.json`, `status.txt`, `log.txt`, and every `pairNN_meta.json` (counts, pairing record, timings). Download the tarball from the notebook's Output tab: the notebook cannot push to GitHub.
The statistics files contain aggregates only. Commit `step0_stats.json`, `c1.json`, `c2.json`, `c3.json`, `manifest_counts.json` and `SHA256SUMS.txt` to the repository after reading them; do not commit shards.

## After the run
Read `checks.md` and `step0_report.md`. If every item passes, both [VERIFY] items are resolved by their criteria and the pre-registration can be frozen (after V0–V2 per `PREP_STEPS.md`). If any item fails, revise the draft before freezing; do not tune the criteria.
