# GPU job 1: frozen-encoder token features for the training and validation subsets

**Why GPU:** the released V-JEPA ViT-L encoder runs on 3 views × 2 frames per scene (≈ 120k image passes for 20k scenes). **Inference only; nothing is trained.** If the environment's limits prevent a step from finishing, stop after writing partial outputs and report.
**Pre-registration:** `PREREG_DRAFT.md` (draft). This job resolves its **[VERIFY]** items. Its outputs contain no evaluation result.

## Environment
Single T4 GPU, ≥ 4 CPU cores, internet on, ≥ 15 GB local scratch for outputs. Keep the image's torch. Clone the pinned code:
```bash
git clone https://github.com/linhanwang/Drive-JEPA && git -C Drive-JEPA checkout 548bb8215e3aae18e162a0f12f1ba83b4d3eb57e
git clone https://github.com/autonomousvision/navsim && git -C navsim checkout 0a380a9063d7162ec93d0f51e9990ebac585f720
python -c "import torch;print(torch.__version__, torch.version.cuda)"
```
Use Drive-JEPA's `navsim_v1` package and its `vjepa2` sub-package (`init_module`). Install requirements except torch/torchvision. **Python ≥ 3.13:** NAVSIM's index enums define members with chained `@classmethod @property`, which Python 3.13 no longer supports, so `StateSE2Index.HEADING` returns a bound method. Before building features, replace every such attribute on every NAVSIM `Enum` subclass by `fget(cls)` (a wrapper, no edits to upstream files) and log how many were fixed.

## Inputs (all public, no login)
- Checkpoint: `https://huggingface.co/datasets/LinhanWang/Drive-JEPA/resolve/main/drive_jepa_perception_free_agent_vitl.ckpt`, 3,720,285,081 B, SHA-256 `982960aed9e82900584d20c676ba9a7498add912bed94a3e7fa5f4d22bff6237`. Verify the hash.
- Encoder init file the model constructor expects (`pretrain_pt_path`, `vitl_merge_3dataset_e50.pt`, 5.13 GB) is **not** needed if the checkpoint's state dict is loaded after building the model with the same constructor arguments as `agent=drive_jepa_perception_free_agent` (`image_architecture=vit_large`, `front_only=true`, `freeze_encoder=false`, `double_image=true`, `num_keyval=129`). If the constructor refuses to build without that file, stop and report; do not substitute another encoder.
- `https://s3.eu-central-1.amazonaws.com/avg-projects-2/navsim/navtrain_current_1.tgz` (54,527,213,142 B) and `.../navtrain_history_1.tgz` (29,526,178,270 B). Both support HTTP range requests.
- `https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1/openscene_metadata_trainval.tgz` (7.05 GB): stream and keep only the per-log files for logs found in the two archives.
- NAVSIM's `navtrain` scene filter (from the pinned devkit commit).

## Step 0: dry run (≤ 15 min, no features). Stop and report if any answer is "no".
1. List the first 300 members of each archive without downloading all of it (`curl -r` the first ~300 MB, or stream `tarfile.open(mode="r|gz")` and stop). Report: member naming scheme, which cameras are present per frame in `history_1` (need `CAM_F0`, `CAM_L0`, `CAM_R0` at the previous frame), image size (expected 1920×1080).
2. Gzip streams cannot be listed without reading them, so read at most the first 5 GB of each archive and report the log names seen. Then decide, from the trainval metadata, whether `current_1` and `history_1` hold the same logs (**[VERIFY pairing]**). If they do not, report and stop.
3. Build the scene list with NAVSIM's `SceneLoader` using **no sensors** (`SensorConfig.build_no_sensors()`), which needs only the metadata, and verify for 20 random tokens that the current and previous front frames' file names (from the metadata) are found among the archive members. Report the match rate.
4. Load the checkpoint, run the front-only path on 8 scenes, and check that the output trajectory has shape 8×3 and finite values. Run the **side-crop sanity check**: encode a left and a right crop at 512×256 and report token statistics (mean, per-channel SD, finite fraction).
5. Write `out/dryrun_report.md` and `out/dryrun_members.txt`. Stop here unless every item passed.

## Step 1: scene selection (pre-registration §5)
- Candidate tokens = navtrain-filter tokens whose logs are in both archives.
- Sort tokens by SHA-256(token + "ic041"). Training tokens: logs with SHA-256(log name) mod 10 ≠ 0, first 20,000 (all if fewer). Validation tokens: logs with SHA-256(log name) mod 10 = 0, first 2,000 in the same order. Write `out/manifest_train.csv` and `out/manifest_val.csv` (token, log name, frame timestamp, map location, driving command).

## Step 2: streaming feature extraction
For each archive, stream once (`curl -sS --retry 3 URL | python` reading `tarfile.open(fileobj=sys.stdin.buffer, mode="r|gz")`). For every member that is `CAM_F0`, `CAM_L0` or `CAM_R0` of a needed frame, decode the JPEG (use reduced-size decoding where it does not change the later resize result by more than rounding; otherwise decode full size), apply the crop and resize below, and store the 512×256 uint8 RGB array in a compact temporary store (JPEG quality 95 or raw uint8), keyed by (log, camera, timestamp). Delete the temporary store after step 3. **Do not write full-resolution frames to disk.**
Preprocessing (identical to the released front-only path for F0):
- `CAM_F0`: `image[28:-28]`, `cv2.resize(·, (512, 256))` (default interpolation), on RGB.
- `CAM_L0`, `CAM_R0` (new, for side tokens): `image[28:-28]` (full width), resized to 512×256 with the same call.

## Step 3: encoding
For each scene and each view v ∈ {F0, L0, R0}, form the 2-frame clip (previous frame, current frame) exactly as the released planner does for the front camera (`cam_f_2` = previous, `cam_f_1` = current stacked on the temporal axis, ImageNet normalisation, `img_as_video_nframes=2`). Run the frozen encoder (`torch.no_grad`, fp16 autocast, `eval`), reshape the tokens to a 16×32 grid, 2×2 average-pool to 8×16, apply the model's `image_fc` (1024→256). Store **fp16 [3, 128, 256]** (order F0, L0, R0) per scene. Also store:
- `status` (8 floats: driving command one-hot 4, ego velocity 2, ego acceleration 2, exactly as the released feature builder),
- the ground-truth future trajectory (8×3),
- the front-only released-planner trajectory from the same cached F0 tokens (8×3), computed in fp32 from the cached tokens and the frozen transformer (for identity check V0/V1),
- the scene's ego pose (x, y, heading, global frame) and map location.
Write shards of 1,000 scenes (`train_00.npz`, …, `val_00.npz`) with a SHA-256 per shard in `out/SHA256SUMS.txt`. Expected size ≈ 196 KB per scene (≈ 3.9 GB for 20k + 0.4 GB for validation).

## Step 4: checks written to `out/checks.md`
- C1: the front-path trajectory from cached tokens vs the released agent's end-to-end trajectory (run the released `DriveJEPAAgent` forward on 16 scenes using raw images): max abs difference.
- C2: fraction of tokens non-finite (must be 0), per-view mean/SD, mean cosine similarity between L0 and R0 token means (must be < 0.99).
- C3: counts of train/val scenes, number of distinct logs and map locations, maximum, minimum frame timestamps.
- C4: wall time per step and total bytes streamed.

## Outputs
Keep `train_*.npz`, `val_*.npz` as a **private** output/dataset for the later jobs (never public; licence-restricted). Bring back to the repository's working area only (≤ 20 MB in total): `dryrun_report.md`, manifests, `SHA256SUMS.txt`, `checks.md`, `run_meta.json`, `status.txt`, logs, and the first shard truncated to 64 scenes (`sample_64.npz`) for unit tests.

## Stop conditions
Stop and report (keep partial outputs) if: any dry-run item fails; the checkpoint hash differs; the combined streamed volume exceeds 100 GB; the wall clock exceeds 5 h; C1 max abs difference > 1e-2 m; any non-finite token.
