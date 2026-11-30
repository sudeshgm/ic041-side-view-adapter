# Job 2, Step 0 report (navtest)

Overall: **FAIL**

| Item | Result |
|---|---|
| item1_encoder | PASS |
| item2_archives | PASS |
| item3_metadata | PASS |
| item4_side_crops | FAIL |
| item5_preprocessing | PASS |

## Archive heads (bytes actually read)

| Archive | bytes_read | stopped | F0 offset | L0 offset | R0 offset | cameras |
|---|---:|---|---:|---:|---:|---|
| openscene_sensor_test_camera_0.tgz | 260126720 | needed_frames_stored | 10240 | 59576320 | 253501440 | {'CAM_F0': 314, 'CAM_L0': 314, 'CAM_L1': 314, 'CAM_L2': 314, 'CAM_R0': 32} |
frames stored for openscene_sensor_test_camera_0.tgz: {'CAM_F0': 32, 'CAM_L0': 32, 'CAM_R0': 32}.
| openscene_sensor_test_camera_1.tgz | 329625600 | needed_frames_stored | 10240 | 70973440 | 323420160 | {'CAM_F0': 448, 'CAM_L0': 448, 'CAM_L1': 448, 'CAM_L2': 448, 'CAM_R0': 32} |
frames stored for openscene_sensor_test_camera_1.tgz: {'CAM_F0': 32, 'CAM_L0': 32, 'CAM_R0': 32}.
Total head bytes read: 589752320.

```json
{
 "time_utc": "2026-11-30 01:38:29",
 "item1_encoder": {
  "arch": "vit_large",
  "n_encoder_params": 303885312,
  "encoder_output_shape": [
   1,
   512,
   1024
  ],
  "finite": true,
  "token_shape": [
   1,
   128,
   256
  ],
  "token_finite": true,
  "pass": true,
  "criteria": "encoder loads with strict=True; output [1,512,D] finite; tokens [1,128,256] finite; vit_large has 303,885,312 parameters"
 },
 "item3_metadata": {
  "scenes_found": 12146,
  "scenes_expected": 12146,
  "logs": 136,
  "sample_checked": 20,
  "sample_bad_paths": [],
  "pass": true,
  "criteria": "scene count equals the filter's token count; 20 random scenes have well-formed F0/L0/R0 paths at t and t-1"
 },
 "item2_archives": {
  "head_bytes_max": 500000000,
  "n_archives": 2,
  "archives": {
   "openscene_sensor_test_camera_0.tgz": {
    "n_members": 1293,
    "logs_seen": [
     "2021.05.25.14.26.37_veh-27_04122_04279"
    ],
    "n_logs_seen": 1,
    "camera_counts": {
     "CAM_F0": 314,
     "CAM_L0": 314,
     "CAM_L1": 314,
     "CAM_L2": 314,
     "CAM_R0": 32
    },
    "has_F0_L0_R0": true,
    "first_offset": {
     "CAM_F0": 10240,
     "CAM_L0": 59576320,
     "CAM_L1": 126259200,
     "CAM_L2": 188139520,
     "CAM_R0": 253501440
    },
    "bytes_read": 260126720,
    "stopped_reason": "needed_frames_stored",
    "frames_stored": {
     "CAM_F0": 32,
     "CAM_L0": 32,
     "CAM_R0": 32
    },
    "image_hw_examples": {
     "CAM_F0": [
      1080,
      1920
     ],
     "CAM_L0": [
      1080,
      1920
     ],
     "CAM_R0": [
      1080,
      1920
     ]
    },
    "truncated_stream_expected": true,
    "archive_size_bytes": 3684746149,
    "published_sha256_available": true,
    "head_error": null
   },
   "openscene_sensor_test_camera_1.tgz": {
    "n_members": 1829,
    "logs_seen": [
     "2021.09.09.19.10.24_veh-39_00148_00372"
    ],
    "n_logs_seen": 1,
    "camera_counts": {
     "CAM_F0": 448,
     "CAM_L0": 448,
     "CAM_L1": 448,
     "CAM_L2": 448,
     "CAM_R0": 32
    },
    "has_F0_L0_R0": true,
    "first_offset": {
     "CAM_F0": 10240,
     "CAM_L0": 70973440,
     "CAM_L1": 147456000,
     "CAM_L2": 244152320,
     "CAM_R0": 323420160
    },
    "bytes_read": 329625600,
    "stopped_reason": "needed_frames_stored",
    "frames_stored": {
     "CAM_F0": 32,
     "CAM_L0": 32,
     "CAM_R0": 32
    },
    "image_hw_examples": {
     "CAM_F0": [
      1080,
      1920
     ],
     "CAM_L0": [
      1080,
      1920
     ],
     "CAM_R0": [
      1080,
      1920
     ]
    },
    "truncated_stream_expected": true,
    "archive_size_bytes": 3370355258,
    "published_sha256_available": true,
    "head_error": null
   }
  },
  "bytes_read": 589752320,
  "pass": true,
  "criteria": "CAM_F0, CAM_L0 and CAM_R0 all seen in each listed archive head within the byte cap; sampled images are 1080x1920; the server reports each archive's size. Reading continues until 32 frames of each of CAM_F0, CAM_L0 and CAM_R0 have been stored, or until the byte cap, whichever is first; it does not stop at the first CAM_R0. If the cap is hit after CAM_R0 has been seen but fewer than 32 frames of some needed camera were stored, this item still passes and the counts are recorded. If CAM_R0 is not found within the cap, this item fails and the 32-archive pass does not start."
 },
 "item4_side_crops": {
  "n_scenes_found": 0,
  "static_clip_fallback": true,
  "logs_used": [],
  "pass": false,
  "reason": "fewer than 6 frames with F0/L0/R0 in the downloaded archive heads; increase --head-mb",
  "criteria": "see ic041/stepchecks.py"
 },
 "item5_preprocessing": {
  "pass": true,
  "summary": "8 passed in 0.43s",
  "upstream_equality_test_ran": true,
  "criteria": "tests/test_archive_preprocess.py passes (including equality with the upstream front-only builder)"
 },
 "pass": false
}
```
