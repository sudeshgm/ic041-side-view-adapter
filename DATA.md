# Data and weights

| Item | Source | Size | Licence | Used for |
|---|---|---|---|---|
| Drive-JEPA code | https://github.com/linhanwang/Drive-JEPA, commit `548bb8215e3aae18e162a0f12f1ba83b4d3eb57e` (29 Sep 2026) | small | Apache-2.0 | planner, feature builders, scoring scripts |
| Drive-JEPA perception-free ViT-L checkpoint `drive_jepa_perception_free_agent_vitl.ckpt` | https://huggingface.co/datasets/LinhanWang/Drive-JEPA | 3,720,285,081 B | CC0-1.0 | the frozen planner. SHA-256 (HF LFS oid) `982960aed9e82900584d20c676ba9a7498add912bed94a3e7fa5f4d22bff6237` |
| NAVSIM devkit | https://github.com/autonomousvision/navsim, commit `0a380a9063d7162ec93d0f51e9990ebac585f720` | small | Apache-2.0 | scene loading, PDM scoring |
| `navtrain_current_1.tgz` / `navtrain_history_1.tgz` | `https://s3.eu-central-1.amazonaws.com/avg-projects-2/navsim/` | 54,527,213,142 B / 29,526,178,270 B | OpenScene/nuPlan terms (CC BY-NC-SA 4.0 on the OpenScene card) | training-subset camera frames (gzip streams; read once) |
| `openscene_metadata_trainval.tgz` | https://huggingface.co/datasets/OpenDriveLab/OpenScene | 7.05 GB | same | per-log scene metadata (ego status, commands, trajectories) |
| `openscene_sensor_test_camera_{0..31}.tgz` | same HF dataset | 127.9 GB in total (1.63 to 8.64 GB per shard) | same | navtest camera frames |
| `openscene_metadata_test.tgz` | same | 0.48 GB | same | navtest metadata |
| navtest metric cache `metric_cache.tar` | https://huggingface.co/datasets/LinhanWang/Drive-JEPA | 3.18 GB | CC0-1.0 | PDM scoring |
| nuPlan maps v1.1 | `https://motional-nuplan.s3-ap-northeast-1.amazonaws.com/public/nuplan-v1.1/nuplan-maps-v1.1.zip` | 970,997,691 B | nuPlan terms | PDM scoring |

Sizes were read from HTTP headers / the Hugging Face tree API on 28 Nov 2026 (`evidence/head_navtrain.txt`, `evidence/hf_tree_datasets.json`, `evidence/hf_openscene_root.json`).

Notes
- The released train metric caches (22.19 GB / 33.46 GB) are **not** needed: the perception-free planner is trained with an imitation (L1) loss only.
- The training archives are gzip streams. A 20k-sample subset still requires reading one `current` and one `history` archive end to end, keeping only `CAM_F0`, `CAM_L0`, `CAM_R0`.
- The split-to-log mapping of the four navtrain archives is not documented upstream. `gpu_jobs/extract_features_train.md` verifies it first.
- OpenScene data is licensed for non-commercial use. **No raw images or derived per-scene features are committed to this repository.** Only aggregate scores, checksums and small manifests are.
