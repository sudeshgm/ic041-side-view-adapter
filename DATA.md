# Data and weights

| Item | Source | Size | Licence | Used for |
|---|---|---|---|---|
| Drive-JEPA code | https://github.com/linhanwang/Drive-JEPA, commit `548bb8215e3aae18e162a0f12f1ba83b4d3eb57e` (29 Sep 2026) | small | Apache-2.0 | planner, feature builders, scoring scripts |
| Drive-JEPA perception-free ViT-L checkpoint `drive_jepa_perception_free_agent_vitl.ckpt` | https://huggingface.co/datasets/LinhanWang/Drive-JEPA | 3,720,285,081 B | CC0-1.0 | the frozen planner. SHA-256 (HF LFS oid) `982960aed9e82900584d20c676ba9a7498add912bed94a3e7fa5f4d22bff6237` |
| NAVSIM devkit | https://github.com/autonomousvision/navsim, commit `0a380a9063d7162ec93d0f51e9990ebac585f720` | small | Apache-2.0 | scene loading, PDM scoring |
| AWS layout: `navtrain_current_1.tgz` / `navtrain_history_1.tgz` | `https://s3.eu-central-1.amazonaws.com/avg-projects-2/navsim/` | 54,527,213,142 B / 29,526,178,270 B | OpenScene/nuPlan terms (CC BY-NC-SA 4.0 on the OpenScene card) | training-subset camera frames (gzip streams; read once) |
| `openscene_metadata_trainval.tgz` | https://huggingface.co/datasets/OpenDriveLab/OpenScene | 7.05 GB | same | per-log scene metadata (ego status, commands, trajectories) |
| `openscene_sensor_test_camera_{0..31}.tgz` | same HF dataset | 127.9 GB in total (1.63 to 8.64 GB per shard) | same | navtest camera frames |
| `openscene_metadata_test.tgz` | same | 0.48 GB | same | navtest metadata |
| navtest metric cache `metric_cache.tar` | https://huggingface.co/datasets/LinhanWang/Drive-JEPA | 3.18 GB | CC0-1.0 | PDM scoring |
| nuPlan maps v1.1 | `https://motional-nuplan.s3-ap-northeast-1.amazonaws.com/public/nuplan-v1.1/nuplan-maps-v1.1.zip` | 970,997,691 B | nuPlan terms | PDM scoring |

**Total transfer for the whole study (AWS layout for training, all navtest shards):** 54,527,213,142 + 29,526,178,270 (navtrain pair 1) + 7,052,210,642 (trainval metadata) + 127.9 × 10⁹ (32 navtest camera shards) + 476,034,809 (test metadata) + 3.18 × 10⁹ (metric cache) + 970,997,691 (maps) + 3,720,285,081 (checkpoint) ≈ **227.4 GB**, streamed once; only features (≈ 4.3 GB for 22k training/validation scenes, ≈ 2.4 GB for navtest) and small result files are kept.

Sizes were read from HTTP headers / the Hugging Face tree API on 28 Nov 2026 (`evidence/head_navtrain.txt`, `evidence/hf_tree_datasets.json`, `evidence/hf_openscene_root.json`).

### Alternative layout for the training subset: 32 Hugging Face pairs
`https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/navsim/navtrain_{current,history}_{n}.tgz`, n = 1…32 (HF tree API, 28 Nov 2026, `evidence/hf_navsim_tree.json`). Same navtrain frames in finer pieces. Sizes in bytes (current / history): n=1 9,469,285,958 / 3,831,962,664; n=2 8,635,109,943 / 2,864,317,821; n=3 5,710,761,474 / 3,118,544,312; n=4 5,742,902,981 / 2,584,455,042; n=5 5,834,356,015 / 5,759,151,149; n=6 6,626,155,299 / 4,137,119,381; n=7 5,932,122,693 / 3,613,309,612; n=8 6,569,769,122 / 3,614,158,039 (full list in the evidence file; range 4.5–28.6 GB current, 2.2–15.9 GB history). A pair of about 8–15 GB needs a temporary store of previous frames of ≈ 4 GB, which is why the extraction job uses this layout. Pairs 1–7 together are 73.9 GB (47.95 GB current + 25.9 GB history), so the total transfer is of the same order as the 227.4 GB figure above (which is the AWS-layout number). Member names: `navtrain_current_n/<log>/<CAM>/<hash>.jpg`.

### Checks recorded (28 Nov 2026)
- NAVSIM publishes MD5 sums of the AWS archives (`docs/splits.md` at the pinned commit): `navtrain_current_{1..4}`: 6f92f38d5f03ed852da7872a7122bdd2, 7a72f0a758b5df6cbe4c565920a4869f, b083fce1428308abb5682a1a150cc1af, 68354ac2c993aa1ebbfac59547fdb840; `navtrain_history_{1..4}`: dc46ed34d92d5ab9cc1464d67b72fbf6, fab177bdb79c0c9536da1566d13e5995, 71ed9a2387edc3849921861d7873c7f0, 2cc13aced2f458e50fe4cc2f26d18e07.
- `openscene_metadata_test.tgz`: 476,034,809 B, SHA-256 `871ba786da584e03f5151924674ab006e83782f796a979ee5dd144b5c6dca1ab`; 147 per-log pickles.
- Scene filters (pinned NAVSIM and Drive-JEPA copies are identical): navtrain 1,192 logs / 103,288 tokens; navtest 136 logs / 12,146 tokens. All 12,146 navtest tokens were found in the test metadata.
- Released checkpoint layout (key names and shapes read from the zip header with range requests, 0.3 MB): 396 tensors, of which 292 belong to `image_encoder` and 104 to `image_fc` and the planner; see `evidence/released_ckpt_state_dict_shapes.json`.

Notes
- The released train metric caches (22.19 GB / 33.46 GB) are **not** needed: the perception-free planner is trained with an imitation (L1) loss only.
- The training archives are gzip streams. A 20k-sample subset requires reading `current` and `history` archives end to end (about 7 of the 32 Hugging Face pairs, or one AWS pair), keeping only `CAM_F0`, `CAM_L0`, `CAM_R0`. Each archive holds all eight cameras and the lidar, so every byte is read although only three cameras are kept.
- The split-to-log mapping of the navtrain archives is not documented upstream. NAVSIM's own download scripts extract `current_split_n` and `history_split_n` into one tree, which implies matching indices. The member order inside the archives is not aligned (first logs differ), so the pairing is measured by the extraction job from the counts of logs seen in both archives of a pair.
- OpenScene data is licensed for non-commercial use. **No raw images or derived per-scene features are committed to this repository.** Only aggregate scores, checksums and small manifests are.
