# Checksums and pinned identifiers (28 Nov 2026)

## Released weights
| File | Bytes | SHA-256 (Hugging Face LFS oid) |
|---|---|---|
| `drive_jepa_perception_free_agent_vitl.ckpt` | 3,720,285,081 | `982960aed9e82900584d20c676ba9a7498add912bed94a3e7fa5f4d22bff6237` |

## Metadata and scene filters (computed here)
| File | Bytes | SHA-256 |
|---|---|---|
| `openscene_metadata_test.tgz` | 476,034,809 | `871ba786da584e03f5151924674ab006e83782f796a979ee5dd144b5c6dca1ab` |
| NAVSIM `navtrain.yaml` (1,192 logs, 103,288 tokens) | 2429444 | `5f3c406a06c961e75d69d33bc127acd5704a3a440a7186bfa2212493ecf9fc01` |
| NAVSIM `navtest.yaml` (136 logs, 12,146 tokens) | 285660 | `46a60ff79c4bee40da8a6234c7dde2f4e77fac882cf332445427dc5bbeffa6e2` |

## Archives (published by NAVSIM, MD5; `docs/splits.md` at commit 0a380a9)
`navtrain_current_{1,2,3,4}.tgz`: 6f92f38d5f03ed852da7872a7122bdd2, 7a72f0a758b5df6cbe4c565920a4869f, b083fce1428308abb5682a1a150cc1af, 68354ac2c993aa1ebbfac59547fdb840.
`navtrain_history_{1,2,3,4}.tgz`: dc46ed34d92d5ab9cc1464d67b72fbf6, fab177bdb79c0c9536da1566d13e5995, 71ed9a2387edc3849921861d7873c7f0, 2cc13aced2f458e50fe4cc2f26d18e07.
The 64 Hugging Face archives list LFS SHA-256 oids in `evidence/hf_navsim_tree.json` (copied into `evidence/window_plan.json` for the archives of the windows). The extraction job hashes every streamed archive while it reads it and requires the SHA-256 and byte count to equal the Hub's (and the plan's); results are in `pass01_meta.json`.

## Job 1 run 3 outputs (29 Nov 2026)
| File | Bytes | SHA-256 |
|---|---|---|
| `small_outputs.tar.gz` (not stored here; contents in `evidence/job1_v3/`) | 409,907 | `09f191db9ab2be7ad7c13385af6c7aeca0f9c7480fc240c7c6e2065dfc73ada6` |
The 29 streamed archives (149,461,503,521 bytes in total) each matched the Hub's size and SHA-256 on the first attempt (`evidence/job1_v3/pass01_meta.json`). SHA-256 values of the 38 feature shards (not stored in this repository) are in `evidence/job1_v3/SHA256SUMS.txt`. The checkpoint hash recorded by the run (`evidence/job1_v3/ckpt_sha256.txt`) equals the one above.


## Navtest camera archives (29 Nov 2026)
32 files `openscene_sensor_test_camera_{0..31}.tgz`, **127,882,665,618 B** in total. Per-file sizes and Hugging Face LFS SHA-256 oids are in `evidence/navtest_plan.json` (source tree: `evidence/hf_openscene_test_camera_tree.json`; shard-to-log index: `evidence/openscene_sensor_test_0-31.json`). Job 2 hashes every streamed archive and requires the SHA-256 and byte count to equal the Hub's (and the plan's).

The pinned NAVSIM `navtest.yaml` (136 logs, 12,146 tokens) is 285,660 B, SHA-256 `46a60ff79c4bee40da8a6234c7dde2f4e77fac882cf332445427dc5bbeffa6e2` (already listed above). Job 2 checks this hash before any archive is streamed.

## Source commits
Drive-JEPA `548bb8215e3aae18e162a0f12f1ba83b4d3eb57e`; NAVSIM `0a380a9063d7162ec93d0f51e9990ebac585f720`.

## Scoring assets (used in Job 3)
| File | Bytes | SHA-256 |
|---|---|---|
| `metric_cache.tar` (Hugging Face LFS oid, LinhanWang/Drive-JEPA) | 3,182,510,080 | `9107c2ce88e62e75c2e5cbdcf5d8417a6ebb4acdc4ff1c4caa850a27239d88d5` |
| nuPlan maps v1.1 `nuplan-maps-v1.1.zip` | 970,997,691 | recorded at download (size pinned; no published hash was stored here) |

Job 2 v5 (1 Dec 2026, evidence `evidence/job2_v5/`): small-output tarball 226,128 B, SHA-256 `dfa1812a0b2a4c3bfc6ec37af8a57e754b6b35a2eae2bd1f93837c10eaedc278`. Streamed 129,081,644,427 B (metadata 476,034,809 + heads 722,944,000 + 32 archives 127,882,665,618). Feature-shard SHA-256 values are in `evidence/job2_v5/SHA256SUMS.txt`.
