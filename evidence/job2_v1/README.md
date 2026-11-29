# Job 2 v1 (navtest frozen-encoder extraction), Step 0

Status: `stopped:step0_failed`. No archive was streamed in full. No feature shards were written. C1 did not run.

Tarball sha256: `d0a9263cd7ed11a427e615935d5721057063a0bd3d3f2b6e6aadc4e5df0a57c5` (4,145 B).

Checkpoint SHA-256 matched CHECKSUMS.md before Step 0.
Code: ic041 `d0c1fdcc60a2e38a068a5907d667253eb816333a`, Drive-JEPA `548bb82`, navsim `0a380a90`. Stream cap 130 GB; not approached.

Step 0: item1_encoder PASS; item3_metadata PASS (12,146 scenes, 136 logs); item4_side_crops PASS (S0–S5, 8 scenes from the first log in camera_0); item5_preprocessing PASS; item2_archives FAIL.

item2 reads the first 300 MB of `openscene_sensor_test_camera_0.tgz` and `_1.tgz` and requires CAM_F0, CAM_L0 and CAM_R0 in that head.
- camera_0: F0/L0/L1/L2 314, R0 228. Pass.
- camera_1: F0 448, L0 448, L1 448, L2 315, R0 0. Fail.
Both heads decoded at 1080×1920; server sizes matched the plan (3,684,746,149 B and 3,370,355,258 B).

The camera_1 counts are consistent with members packed by camera (F0, then L0, L1, L2, then later cameras) inside the first log, so CAM_R0 had not started in the first 300 MB. This does not show that CAM_R0 is absent from the archive. Full-archive presence of F0/L0/R0 for every navtest scene is the N1/N2 check, which did not run.
