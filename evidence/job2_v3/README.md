# Job 2 v3 (navtest frozen-encoder extraction), Step 0

Status: `stopped:step0_failed`. No archive was streamed in full. No feature shards were written. C1 did not run. The 32-archive pass did not start.

Tarball sha256: `3453db0942772f239a3e6ec27fff8c80298ee371734b21577bb9b0b2c2c0e9a8` (4,142 B).

Checkpoint SHA-256 matched CHECKSUMS.md before Step 0. The checkpoint was attached, not downloaded.
Code: ic041 `bbbdb2d5d8b085374d67d1f8a3ef221bfbd69d5c`, Drive-JEPA `548bb82`, navsim `0a380a90`.
`--stream-limit-bytes 129197091411`. `--head-mb` was not passed (orchestrator default 500). Cap not approached. No `stream_limit` stop. Free single T4; no paid compute.

`run_meta.json`: `args.stream_limit_bytes` = 129197091411, `args.stream_limit_gb` = null, `args.head_mb` = 500, `git.ic041_repo` = `bbbdb2d5d8b085374d67d1f8a3ef221bfbd69d5c`.

Step 0: item1_encoder PASS; item2_archives PASS; item3_metadata PASS (12,146 scenes, 136 logs, metadata only); item4_side_crops FAIL; item5_preprocessing PASS.

item2 reads each of `openscene_sensor_test_camera_0.tgz` and `_1.tgz` until 32 frames of each of CAM_F0, CAM_L0 and CAM_R0 have been stored, or until 500 MB. It does not stop at the first CAM_R0. Both stopped at `needed_frames_stored`. R0 was seen. Total head bytes read: 589,752,320 B. Sampled images 1080×1920; server sizes matched the plan (3,684,746,149 B and 3,370,355,258 B).

| Archive | bytes_read | F0 offset | L0 offset | R0 offset | camera counts | frames stored F0/L0/R0 |
|---|---:|---:|---:|---:|---|---|
| camera_0 | 260,126,720 | 10,240 | 59,576,320 | 253,501,440 | F0/L0/L1/L2 314, R0 32 | 32/32/32 |
| camera_1 | 329,625,600 | 10,240 | 70,973,440 | 323,420,160 | F0/L0/L1/L2 448, R0 32 | 32/32/32 |

Each head is one log (`2021.05.25.14.26.37_veh-27_04122_04279` and `2021.09.09.19.10.24_veh-39_00148_00372`). Member order in both is CAM_F0, then L0, L1, L2, then CAM_R0. The scan therefore counts every F0, L0, L1 and L2 of that log before it has counted 32 CAM_R0, then stops. The image store still keeps only the first 32 members of each of CAM_F0, CAM_L0 and CAM_R0 in tar order (`KEEP_HEAD_FRAMES_PER_CAMERA`).

item4 requires at least 6 frames whose CAM_F0, CAM_L0 and CAM_R0 paths are all in that store (consecutive `(t-1, t)` clips, else static clips of the same frame at both time steps). It found `n_scenes_found=0`, `static_clip_fallback=true`, `logs_used=[]`. Reason recorded: "fewer than 6 frames with F0/L0/R0 in the downloaded archive heads; increase --head-mb". The 500 MB cap was not hit on either head, so raising `--head-mb` would not have changed this store: the scan already stopped at 32 counted frames of each needed camera.

The small outputs do not record member names, so which 32 tar members of each camera were stored is not in this tarball. Using the local test-metadata pickles of these two logs only: if the stored 32 of each camera had been the first 32 of that camera in pickle frame order, each log would have 32 frames with F0, L0 and R0 all present. The observed `n_scenes_found=0` is therefore not explained by "fewer than 32 images per camera". It is consistent with the first 32 tar members of CAM_F0, CAM_L0 and CAM_R0 not being the same 32 log frames, or with a path / pickle lookup miss. That member order is not proven from this tarball.

Job 2 v1 kept every image in the camera_0 300 MB head (314 F0, 314 L0, 228 R0 in the store) and passed item4 on 8 scenes from the same camera_0 log. Job 2 v2 kept at most 32 of each camera and stopped at the first CAM_R0 (1 R0 kept) and also found `n_scenes_found=0`.

Test metadata was streamed (`openscene_metadata_test.tgz`; plan size 476,034,809 B). The small bundle does not record the metadata byte count for this run. 0 of 32 archives were fully streamed. 0 of 12,146 scenes were extracted. N1/N2 and C1/C2/C3 did not run.
