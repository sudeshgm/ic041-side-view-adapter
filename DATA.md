# Data and weights

| Item | Source | Size | Licence | Used for |
|---|---|---|---|---|
| Drive-JEPA code | https://github.com/linhanwang/Drive-JEPA, commit `548bb8215e3aae18e162a0f12f1ba83b4d3eb57e` (29 Sep 2026) | small | Apache-2.0 | planner, feature builders, scoring scripts |
| Drive-JEPA perception-free ViT-L checkpoint `drive_jepa_perception_free_agent_vitl.ckpt` | https://huggingface.co/datasets/LinhanWang/Drive-JEPA | 3,720,285,081 B | CC0-1.0 | the frozen planner. SHA-256 (HF LFS oid) `982960aed9e82900584d20c676ba9a7498add912bed94a3e7fa5f4d22bff6237` |
| NAVSIM devkit | https://github.com/autonomousvision/navsim, commit `0a380a9063d7162ec93d0f51e9990ebac585f720` | small | Apache-2.0 | scene loading, PDM scoring |
| AWS layout: `navtrain_current_1.tgz` / `navtrain_history_1.tgz` | `https://s3.eu-central-1.amazonaws.com/avg-projects-2/navsim/` | 54,527,213,142 B / 29,526,178,270 B | OpenScene/nuPlan terms (CC BY-NC-SA 4.0 on the OpenScene card) | training-subset camera frames (gzip streams; read once) |
| `openscene_metadata_trainval.tgz` | https://huggingface.co/datasets/OpenDriveLab/OpenScene | 7.05 GB | same | per-log scene metadata (ego status, commands, trajectories) |
| `openscene_sensor_test_camera_{0..31}.tgz` | same HF dataset | **127,882,665,618 B** (127.882665618 GB; 1,629,921,998 to 8,642,383,588 B per shard; sizes and LFS SHA-256 in `evidence/navtest_plan.json`, tree in `evidence/hf_openscene_test_camera_tree.json`, shard-to-log index in `evidence/openscene_sensor_test_0-31.json`) | same | navtest camera frames |
| `openscene_metadata_test.tgz` | same | 0.48 GB | same | navtest metadata |
| navtest metric cache `metric_cache.tar` | https://huggingface.co/datasets/LinhanWang/Drive-JEPA | 3.18 GB | CC0-1.0 | PDM scoring |
| nuPlan maps v1.1 | `https://motional-nuplan.s3-ap-northeast-1.amazonaws.com/public/nuplan-v1.1/nuplan-maps-v1.1.zip` | 970,997,691 B | nuPlan terms | PDM scoring |

**Total transfer for the whole study, earlier estimate (one AWS navtrain pair for training, all navtest shards; superseded for training by the window layout below, which gives ≈ 161 GB for job 1 and 304.000 GB for the study (including the attached checkpoint and job-2 attempts v1, v2 and v3)):** 54,527,213,142 + 29,526,178,270 (navtrain archives; the window pass reads 149.5 GB of the Hugging Face layout instead, see below) + 7,052,210,642 (trainval metadata) + 127.9 × 10⁹ (32 navtest camera shards) + 476,034,809 (test metadata) + 3.18 × 10⁹ (metric cache) + 970,997,691 (maps) + 3,720,285,081 (checkpoint) ≈ **227.4 GB**, streamed once; only features (≈ 4.3 GB for 22k training/validation scenes, ≈ 2.4 GB for navtest) and small result files are kept.

Sizes were read from HTTP headers / the Hugging Face tree API on 28 Nov 2026 (`evidence/head_navtrain.txt`, `evidence/hf_tree_datasets.json`, `evidence/hf_openscene_root.json`).

### Layout of the training archives on Hugging Face: 32 + 32 archives, not log-aligned
`https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/navsim/navtrain_{current,history}_{n}.tgz`, n = 1…32 (HF tree API, 28 Nov 2026, `evidence/hf_navsim_tree.json`; 304.5 GB current, 144.5 GB history, 449 GB in total). Member names: `navtrain_current_n/<log>/<CAM>/<hash>.jpg` (AWS archives: `current_split_n/…`, `history_split_n/…`). The current archive holds one frame per scene (frame index 3); the history archive holds the previous frames that are not already in a current archive. Sizes in bytes (current / history): n=1 9,469,285,958 / 3,831,962,664; n=2 8,635,109,943 / 2,864,317,821; n=3 5,710,761,474 / 3,118,544,312; n=4 5,742,902,981 / 2,584,455,042; … (full list in the evidence file; range 4.5–28.6 GB current, 2.2–15.9 GB history).

**Finding (28 Nov 2026): `current_n` and `history_n` are not log-aligned, and no log-to-archive map is published.** First log of every archive (HTTP range reads of the first 400 KB, `evidence/hf_navsim_first_logs.json`) shows, per type, 4 runs of 8 consecutive archives (1–8, 9–16, 17–24, 25–32); inside a run the archives are consecutive slices of one ASCII-sorted log list; a log lies in exactly one run per type; and a log's current run and history run differ. A job-1 run that streamed `current_1` and `history_1` completely (sizes and SHA-256 equal to the Hub's) found 38 logs in each, 11 in both (0.289), and 161 of 1,079 candidate scenes with all six frames (0.149).
Sources checked: NAVSIM `docs/splits.md` (MD5s of the 8 AWS archives only, no content map) and its download scripts (`download_navtrain_*`: they extract every `current_split_n` and `history_split_n` into one sensor tree, so no pairing is needed and none is recorded); NAVSIM GitHub issue 77 (users ask which files hold which logs; no map is given); the Hub file tree (only the 64 `.tgz` files, no index, no metadata file); the archive headers themselves. A header-only index of all 64 archives would need the full 449 GB stream, above the 240 GB limit, so the job derives the candidate archives of a log from the first-log table instead.
**Consequence for the design:** a training subset is chosen as complete *log windows* (consecutive logs of the sorted navtrain list) and every archive that can hold a window log is streamed once, with frames matched across archives (`gpu_jobs/extract_features_train.md`, `evidence/window_plan.json`). The 4 windows of 72 logs used by job 1 need 29 archives, 149.46 GB (13 current, 93.2 GB; 16 history, 56.2 GB). Total transfer of job 1: ≈ 149.5 + 7.05 (trainval metadata) + 3.72 (checkpoint) + 0.6 (Step 0 heads) ≈ 161 GB, limit 240 GB.

### Layout of the navtest camera archives on Hugging Face: 32 shards, log-aligned to the official index
`https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1/openscene_sensor_test_camera/openscene_sensor_test_camera_{0..31}.tgz` (HF tree API, 29 Nov 2026, `evidence/hf_openscene_test_camera_tree.json`). Total **127,882,665,618 B**. Member names: `openscene-v1.1/sensor_blobs/test/<log>/<CAM>/<hash>.jpg` (metadata paths: `<log>/<CAM>/<hash>.jpg`). The official index `openscene_sensor_test_0-31.json` lists the logs of each shard (147 logs in total, of which 136 are in the navtest scene filter). Every shard holds at least one navtest log, so job 2 streams all 32 once (`gpu_jobs/extract_features_navtest.md`, `evidence/navtest_plan.json`). Previous attempts streamed 1,076,034,809 B (v1), 1,053,366,009 B (v2), 1,065,787,129 B (v3: test metadata 476,034,809 B + heads 589,752,320 B) and 792,809,209 B (v4: test metadata 476,034,809 B + heads 316,774,400 B); all four stopped at Step 0. None started the 32-archive pass (0 of 32 archives read); there is no resume state, so a later run that starts at archive 0 is the first pass, not a restart. Step 0 heads now store the first 32 complete F0/L0/R0 frames in pickle order (not the first 32 of each camera in tar order), or stop at 500 MB; scanning does not stop at the first CAM_R0. The fourth attempt billed 792,809,209 B (metadata 476,034,809 B + heads 316,774,400 B) and stopped at Step 0 because the camera_1 head log was not among the 136 navtest pickles kept. Metadata extraction now also keeps the Step 0 head-log pickles (even when a head log is not in the eval set). Item 3 and the eval set still use only the 12,146-token / 136-log navtest filter. Heads re-read at Step 0 are billed inside the cap. Hard cap **131,338,495,073 B** (131.338495073 GB), enforced as that integer. Fit check: archives 127,882,665,618 + metadata 476,034,809 + worst-case heads 1,000,000,000 = **129,358,700,427 B**, under the cap by **1,979,794,646 B** (about 1.98 GB). That margin is larger than the smallest archive (1,629,921,998 B), so one retry fits. If the running total would exceed the cap, the job stops and reports. The released checkpoint is attached from a private input and is not streamed; it is counted in the study total (3,720,285,081 B ≈ 3.72 GB).

Study identity (304.000 GB = 304,000,000,000 B):

| Item | Bytes | GB |
|---|---:|---:|
| Job 1 (training-subset extraction) | 160,800,000,000 | 160.8 |
| Checkpoint (attached, not streamed) | 3,720,000,000 | 3.72 |
| Job 2 v1 (stopped at Step 0) | 1,076,034,809 | 1.076034809 |
| Job 2 v2 (stopped at Step 0) | 1,053,366,009 | 1.053366009 |
| Job 2 v3 (stopped at Step 0) | 1,065,787,129 | 1.065787129 |
| Job 2 v4 (stopped at Step 0) | 792,809,209 | 0.792809209 |
| Job 2 this cap | 131,338,495,073 | 131.338495073 |
| Later scoring assets (metric_cache 3,182,510,080 B + maps 970,997,691 B) | 4,153,507,771 | 4.153507771 |
| **Study total** | **304,000,000,000** | **304.000** |


### Checks recorded (28 Nov 2026)
- NAVSIM publishes MD5 sums of the AWS archives (`docs/splits.md` at the pinned commit): `navtrain_current_{1..4}`: 6f92f38d5f03ed852da7872a7122bdd2, 7a72f0a758b5df6cbe4c565920a4869f, b083fce1428308abb5682a1a150cc1af, 68354ac2c993aa1ebbfac59547fdb840; `navtrain_history_{1..4}`: dc46ed34d92d5ab9cc1464d67b72fbf6, fab177bdb79c0c9536da1566d13e5995, 71ed9a2387edc3849921861d7873c7f0, 2cc13aced2f458e50fe4cc2f26d18e07.
- `openscene_metadata_test.tgz`: 476,034,809 B, SHA-256 `871ba786da584e03f5151924674ab006e83782f796a979ee5dd144b5c6dca1ab`; 147 per-log pickles.
- Scene filters (pinned NAVSIM and Drive-JEPA copies are identical): navtrain 1,192 logs / 103,288 tokens; navtest 136 logs / 12,146 tokens. All 12,146 navtest tokens were found in the test metadata.
- Released checkpoint layout (key names and shapes read from the zip header with range requests, 0.3 MB): 396 tensors, of which 292 belong to `image_encoder` and 104 to `image_fc` and the planner; see `evidence/released_ckpt_state_dict_shapes.json`.

Notes
- The released train metric caches (22.19 GB / 33.46 GB) are **not** needed: the perception-free planner is trained with an imitation (L1) loss only.
- The training archives are gzip streams. A 20k-sample subset requires reading the `current` and `history` archives that hold its logs end to end (29 of the 64 Hugging Face archives for the four log windows of job 1), keeping only `CAM_F0`, `CAM_L0`, `CAM_R0`. Each archive holds all eight cameras and the lidar, so every byte is read although only three cameras are kept.
- The split-to-log mapping of the navtrain archives is not documented upstream (see the finding above). It is recovered from the first-log table and, during job 1, recorded as `log_archive_map.json` for every log seen in a streamed archive.
- OpenScene data is licensed for non-commercial use. **No raw images or derived per-scene features are committed to this repository.** Only aggregate scores, checksums and small manifests are.
