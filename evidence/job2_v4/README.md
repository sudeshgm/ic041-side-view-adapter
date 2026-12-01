# Job 2 v4 (navtest frozen-encoder extraction), Step 0

Status: `stopped:step0_failed`. No archive was streamed in full. No feature shards were written. C1 did not run. The 32-archive pass did not start (`phases_done` is empty). There is no resume state. A later run that starts at archive 0 is the first pass, not a restart.

Tarball sha256: `19d5f4b0e79eaa6da2dbd963f7685c474e9b155b570a5fb66afe9ba11408ca67` (5,069 B).

Checkpoint SHA-256 matched CHECKSUMS.md before Step 0. The checkpoint was attached, not downloaded.
Code: ic041 `de0e36c06b46f6b7c0878393495a38c692f358f7`, Drive-JEPA `548bb82`, navsim `0a380a90`.
`--stream-limit-bytes 130131304282`. `--head-mb` was not passed (orchestrator default 500). Cap not approached. No `stream_limit` stop. Free single T4; no paid compute.

`run_meta.json`: `args.stream_limit_bytes` = 130131304282, `args.stream_limit_gb` = null, `args.head_mb` = 500, `git.ic041_repo` = `de0e36c06b46f6b7c0878393495a38c692f358f7`.

Step 0: item1_encoder PASS; item2_archives FAIL; item3_metadata PASS (12,146 scenes, 136 logs); item4_side_crops PASS (8 scenes, S0–S5 all true, no static-clip fallback, from the camera_0 log only); item5_preprocessing PASS.

item2 stores the first 32 complete F0/L0/R0 frames in pickle order from each named head archive. `openscene_sensor_test_camera_0.tgz` passed: head log `2021.05.25.14.26.37_veh-27_04122_04279`, `needed_frames_stored`, 32 of each of CAM_F0, CAM_L0 and CAM_R0 stored, 32 complete frames, 316,600,320 B read, sampled images 1080×1920. Server size 3,684,746,149 B matched the plan. `stored_names_sha256` `9e819f5b1dd3b9555eac9279763d7bce38a5f63059f047a38e0924f3ee7a0e9a`.

`openscene_sensor_test_camera_1.tgz` failed after 174,080 B (`stopped_reason=missing_pickle`). The first log in that archive is `2021.09.09.19.10.24_veh-39_00148_00372`, which is in the official shard-to-log list for camera_1 but is not one of the 136 navtest-filter logs. Test metadata was streamed from `openscene_metadata_test.tgz` under the orchestrator gate that requires size 476,034,809 B and SHA-256 `871ba786da584e03f5151924674ab006e83782f796a979ee5dd144b5c6dca1ab` before Step 0; a mismatch would have stopped as `stopped:metadata_size` or `stopped:metadata_hash`. The run reached Step 0 and recorded `pickles_seen=147`, `pickles_kept=136`, `logs_wanted=136`, so only navtest pickles were kept and the head log's pickle was not on disk. Reason recorded: "metadata pickle missing for head log 2021.09.09.19.10.24_veh-39_00148_00372". No images of that log were stored.

Total head bytes read: 316,774,400 B (316,600,320 + 174,080). Billed stream of this attempt: 476,034,809 (metadata) + 316,774,400 (heads) = 792,809,209 B.

0 of 32 archives were fully streamed. 0 of 12,146 scenes were extracted. N1/N2 and C1/C2/C3 did not run. The eval set was not changed (item3: 12,146 scenes, 136 logs).
