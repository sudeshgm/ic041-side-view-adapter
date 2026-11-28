# GPU job 1: frozen-encoder token features for the training and validation subsets

**Why GPU:** the released V-JEPA ViT-L encoder runs on 3 views × 2 frames per scene (≈ 120k image passes for 20k scenes). **Inference only; nothing is trained.** If the environment's limits prevent a step from finishing, stop after writing partial outputs and report.
**Pre-registration:** `PREREG_DRAFT.md` (draft). This job resolves its **[VERIFY]** items. Its outputs contain no evaluation result.
**Code:** `ic041/extract.py`, `ic041/archive.py`, `ic041/preprocess.py`, `tools/extract_features.py`, `tools/build_train_manifest.py` (unit-tested on CPU on synthetic archives; the released-model construction and the encoder forward have **not** been run yet, which is what Step 0 settles).

## Environment
Single T4 GPU (16 GB), ≥ 4 CPU cores, internet on, ≥ 25 GB local scratch (temporary frames ≈ 4–8 GB per archive pair, outputs ≈ 5 GB), a session that can run for several hours and be resumed (each archive pair is independent and writes its own shards). Keep the image's torch. Install only what the code imports: `timm`, `einops`, `opencv-python-headless`, `pillow`, `pyyaml`, `scipy`, `numpy`. NAVSIM and nuPlan are **not** needed for this job. Clone the pinned code:
```bash
git clone https://github.com/linhanwang/Drive-JEPA && git -C Drive-JEPA checkout 548bb8215e3aae18e162a0f12f1ba83b4d3eb57e
git clone https://github.com/autonomousvision/navsim && git -C navsim checkout 0a380a9063d7162ec93d0f51e9990ebac585f720   # scene-filter YAMLs only
git clone -b cpu-agent https://github.com/sudeshgm/ic041-side-view-adapter   # this repository: tools and ic041/ package
python -c "import torch;print(torch.__version__, torch.version.cuda)"
```
The scene filters are `navsim/navsim/planning/script/config/common/train_test_split/scene_filter/navtrain.yaml` (1,192 logs, 103,288 tokens; identical to Drive-JEPA's copy).

## Inputs (all public, no login)
- Checkpoint: `https://huggingface.co/datasets/LinhanWang/Drive-JEPA/resolve/main/drive_jepa_perception_free_agent_vitl.ckpt`, 3,720,285,081 B, SHA-256 `982960aed9e82900584d20c676ba9a7498add912bed94a3e7fa5f4d22bff6237`. Verify the hash. It contains the **fine-tuned encoder** (292 `image_encoder.*` tensors), `image_fc` and the planner (396 tensors in total; names and shapes in `evidence/released_ckpt_state_dict_shapes.json`).
- **Encoder construction.** The pinned `init_module` calls `torch.load(pretrain_pt_path)` (the 5.13 GB `vitl_merge_3dataset_e50.pt`) unconditionally, so the released agent cannot be built without that file. It is **not needed**: `tools/extract_features.py::build_released_model` builds the same network with the same constructor call as `init_module` (`vision_transformer.vit_large(input_size=(256, 512), num_frames=2, patch_size=16, tubelet_size=2, uniform_power=True, use_rope=True, …)`), then loads every `image_encoder.*` tensor from the released checkpoint with `strict=True`. Key names and shapes were checked against the checkpoint header (`tests/test_released_ckpt_layout.py`). The weights are the released ones; no other encoder is substituted.
- Training-subset camera archives, **pairs (current_n, history_n)**. Two equivalent layouts exist (same logs, different granularity):
  - Hugging Face, 32 pairs: `https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/navsim/navtrain_{current,history}_{n}.tgz` (n = 1…32, 4.5–28.6 GB / 2.2–15.9 GB; sizes in `DATA.md`). **Use this layout.** A pair is 8–25 GB, so a failed pair loses little.
  - AWS, 4 pairs: `https://s3.eu-central-1.amazonaws.com/avg-projects-2/navsim/navtrain_{current,history}_{1..4}.tgz` (54.5 GB / 29.5 GB for n = 1). A temporary store of previous frames for one AWS pair would be ≈ 30 GB, which does not fit a small scratch disk.
  Both support HTTP range requests. Member names are `<top>/<log>/<CAM>/<hash>.jpg` (top = `navtrain_current_n`, `current_split_n`, …); the metadata path is `<log>/<CAM>/<hash>.jpg`.
- `https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1/openscene_metadata_trainval.tgz` (7,052,210,642 B): stream once with `tools/fetch_navtrain_meta.py` (keeps only the per-log pickles of the 1,192 navtrain logs, `meta_datas/trainval/<log>.pkl`, in a local folder; the same tool was run on the 476 MB test metadata and kept 136 of 147 pickles).

## Step 0: checks (≤ 30 min, no feature files). Stop and report if any answer is "no".
1. **Encoder.** Build the encoder as above on the GPU, `strict=True` load, run one random clip `[1, 3, 2, 256, 512]`: output must be `[1, 512, 1024]`, finite. Report the parameter count (expect 303,885,312).
2. **Archive layout.** Stream the first ≈ 200 MB of `navtrain_current_n` and `navtrain_history_n` for the first pair (`curl -r`, `ic041.archive.scan`; a truncated stream is expected). Report the member naming scheme, that `CAM_F0`, `CAM_L0`, `CAM_R0` exist in **both** archives, and the image size (expected 1920×1080). The first logs of the two archives of a pair have been seen to differ (member order is not aligned), so the order cannot be used to pair them.
3. **Metadata.** Build the scene list for the navtrain filter from the per-log pickles (`ic041.scene_meta.iter_scenes`, no sensors). Report the number of scenes found (expected 103,288) and, for 20 random tokens, that the path strings have the expected form.
4. **Side-crop sanity** (resolves **[VERIFY] side crops**): on 8 scenes already decoded in item 2, encode F0, L0 and R0 clips and report per-view token statistics after `image_fc` (mean, per-channel SD, finite fraction, SD ratio side/front, cosine of the L0 and R0 token means).
5. **Preprocessing identity.** `tests/test_archive_preprocess.py` must pass in the environment.
6. Write `out/step0_report.md`. Continue only if all items pass.

## Step 1: archive pairs, in ascending n
For n = 1, 2, … run `tools/extract_features.py --pair n …` (one process per pair; skip pairs whose `out/pairNN_meta.json` exists; each pair writes its own shards). Stop after the pair at which the **cumulative number of complete scenes** (all six frames found, three views encoded) reaches ≥ 22,000, or after n = 12, or at a stop condition. For each pair the driver:
1. streams `history_n` once and stores the previous frames (`t−1`, window index 2) of every navtrain scene as 256×512×3 uint8 (decoded at full size, `image[28:-28]`, `cv2.resize(·, (512, 256))`, identical to the released front-only path for F0; the same call for L0/R0 with the full width) in a temporary raw store;
2. streams `current_n` once; each needed current frame is encoded immediately with its stored previous frame as a 2-frame clip (previous, current; ImageNet normalisation; fp16 autocast; `eval`, `no_grad`); the 16×32 token grid is 2×2-average-pooled to 8×16 and passed through `image_fc` (1024→256). Per view: fp16 `[128, 256]`;
3. drops (and counts) scenes that lack any of the six frames; nothing is interpolated or reused from another scene;
4. writes shards of up to 1,000 scenes `out/pairNN_KK.npz` with keys `tokens` (N,3,128,256 fp16; order F0, L0, R0), `status` (N,8: driving command one-hot [left, straight, right, unknown], ego velocity xy, ego acceleration xy), `gt` (N,8,3 future poses in the current ego frame), `front_traj` (N,8,3: released planner run in fp32 on the cached F0 tokens), `ego_pose` (N,3 global x, y, yaw), `token`, `log_name`, `map_location`; plus `pairNN_meta.json` (counts of members, logs, hits, dropped scenes, seconds);
5. then deletes the temporary store.
**[VERIFY] pairing is answered by the counts**: for every pair report the number of logs seen in `history_n`, in `current_n`, and in both, and the number of complete scenes. If the logs of `current_n` and `history_n` do not overlap (< 90% of the logs of `current_n` appear in `history_n`), stop after that pair and report; do not try other pairings.

## Step 2: manifests (CPU, after Step 1)
`python tools/build_train_manifest.py --meta-dir … --filter-yaml navtrain.yaml --available-paths <concatenated out/pair*_paths.txt> --out-dir out` applies pre-registration §5 (sort by SHA-256(token + "ic041"); logs with SHA-256(log) mod 10 = 0 are validation logs; first 20,000 training and 2,000 validation scenes of the candidates). Then `python tools/select_shards.py --shards 'out/pair*_[0-9][0-9].npz' --manifest-train out/manifest_train.csv --manifest-val out/manifest_val.csv --out-dir out` cuts `train_*.npz` and `val_*.npz` (values unchanged) and writes `SHA256SUMS.txt`.

## Step 3: checks written to `out/checks.md`
- C1: cached-path trajectory vs the released model code path on 16 scenes from raw images. Run the pinned `DriveJEPAModel` (`navsim_v1/navsim/agents/drive_jepa_perception_free/drive_jepa_model.py`, with `nuplan`/`navsim.common.enums` imports stubbed and `init_module` replaced by a function returning the encoder built in Step 0), load the checkpoint, feed the raw preprocessed clips, and compare with the trajectory from `ic041.planner.PlannerCore` applied to the cached F0 tokens: max abs difference (must be ≤ 1e-2 m; fp16 encoder).
- C2: fraction of tokens non-finite (must be 0), per-view mean/SD, mean cosine similarity between L0 and R0 token means (must be < 0.99).
- C3: counts of train/val scenes, number of distinct logs and map locations, maximum and minimum frame timestamps, and per pair the dropped-scene counts.
- C4: wall time per step, bytes streamed per archive.

## Outputs
Keep `train_*.npz`, `val_*.npz` (≈ 196 KB per scene; ≈ 4.3 GB for 22k scenes) as a **private** output/dataset for the later jobs (never public; licence-restricted). Bring back to the repository's working area only (≤ 20 MB in total): `step0_report.md`, manifests, counts JSON, `SHA256SUMS.txt` (a SHA-256 per shard), `checks.md`, `run_meta.json` (every package version, checkpoint hash, code commits), `status.txt`, logs, and the first shard truncated to 64 scenes (`sample_64.npz`) for unit tests.

## Stop conditions
Stop and report (keep partial outputs) if: any Step 0 item fails; the checkpoint hash differs; the combined streamed volume exceeds 100 GB; the wall clock exceeds 5 h per session; C1 max abs difference > 1e-2 m; any non-finite token. Every download uses `--connect-timeout 30 --retry 3`; the driver runs under a wall-clock `timeout` and writes `out/status.txt` after every pair.
