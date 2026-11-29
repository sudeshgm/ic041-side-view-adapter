# Job 2 v2 (navtest frozen-encoder extraction), Step 0

Status: `stopped:step0_failed`. No archive was streamed in full. No feature shards were written. C1 did not run. The 32-archive pass did not start.

Tarball sha256: `3798e047af5a2e03f5a049534916e73cf7b385c8d2b03ce9737908c6440bc450` (3,982 B).

Checkpoint SHA-256 matched CHECKSUMS.md before Step 0. The checkpoint was attached, not downloaded.
Code: ic041 `9dc1eecb84d9e2d491076daba8c7012640b5a47b`, Drive-JEPA `548bb82`, navsim `0a380a90`.
`--stream-limit-gb 129.2`, `--head-mb 500`. Cap not approached. Free single T4; no paid compute.

Step 0: item1_encoder PASS; item2_archives PASS; item3_metadata PASS (12,146 scenes, 136 logs); item4_side_crops FAIL; item5_preprocessing PASS.

item2 reads each of `openscene_sensor_test_camera_0.tgz` and `_1.tgz` until CAM_F0, CAM_L0 and CAM_R0 have all been seen, or until 500 MB. Both stopped at `all_cameras_seen`. Total head bytes read: 577,331,200 B. Sampled images 1080×1920; server sizes matched the plan (3,684,746,149 B and 3,370,355,258 B).

| Archive | bytes_read | F0 offset | L0 offset | R0 offset | camera counts |
|---|---:|---:|---:|---:|---|
| camera_0 | 253,726,720 | 10,240 | 59,576,320 | 253,501,440 | F0/L0/L1/L2 314, R0 1 |
| camera_1 | 323,604,480 | 10,240 | 70,973,440 | 323,420,160 | F0/L0/L1/L2 448, R0 1 |

Each head is one log (`2021.05.25.14.26.37_veh-27_04122_04279` and `2021.09.09.19.10.24_veh-39_00148_00372`). Member order in both is CAM_F0, then L0, L1, L2, then CAM_R0. Stopping at the first CAM_R0 therefore left one CAM_R0 image in each head.

item4 requires S1–S5 on at least 6 real navtest scenes that have F0, L0 and R0 present. It found `n_scenes_found=0`, `static_clip_fallback=true`, `logs_used=[]`. Reason recorded: "fewer than 6 frames with F0/L0/R0 in the downloaded archive heads; increase --head-mb". The Step 0 image store keeps at most 32 frames per camera (`KEEP_HEAD_FRAMES_PER_CAMERA`); with one CAM_R0 kept, that store did not contain 6 complete F0/L0/R0 frames.

Job 2 v1, which read a fixed 300 MB of camera_0 and continued past the first CAM_R0 (228 CAM_R0 in that head), had passed item4 on 8 scenes from the same camera_0 log.

Test metadata was streamed (`openscene_metadata_test.tgz`; plan size 476,034,809 B). The small bundle does not record the metadata byte count for this run. 0 of 32 archives were fully streamed. 0 of 12,146 scenes were extracted.
