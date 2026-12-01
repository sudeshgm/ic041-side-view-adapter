# Job 2, Step 0 report (navtest)

Overall: **FAIL**

| Item | Result |
|---|---|
| item1_encoder | PASS |
| item2_archives | FAIL |
| item3_metadata | PASS |
| item4_side_crops | PASS |
| item5_preprocessing | PASS |

## Archive heads (bytes actually read)

| Archive | bytes_read | stopped | F0 offset | L0 offset | R0 offset | cameras |
|---|---:|---|---:|---:|---:|---|
| openscene_sensor_test_camera_0.tgz | 316600320 | needed_frames_stored | 10240 | 59576320 | 253501440 | {'CAM_F0': 314, 'CAM_L0': 314, 'CAM_L1': 314, 'CAM_L2': 314, 'CAM_R0': 308} |
frames stored for openscene_sensor_test_camera_0.tgz: {'CAM_F0': 32, 'CAM_L0': 32, 'CAM_R0': 32}.
| openscene_sensor_test_camera_1.tgz | 174080 | missing_pickle | 10240 |  |  | {'CAM_F0': 1} |
frames stored for openscene_sensor_test_camera_1.tgz: {'CAM_F0': 0, 'CAM_L0': 0, 'CAM_R0': 0}.
Total head bytes read: 316774400.

## Side-crop criteria ([VERIFY] side crops)

| Criterion | Pass |
|---|---|
| S0_enough_scenes | True |
| S1_all_finite | True |
| S2_median_sd_ratio_in_range | True |
| S3_90pct_channels_in_range | True |
| S4_cos_L0_R0_below_0.99 | True |
| S5_scene_variation | True |

Scenes: 8; median SD ratio L0/F0 1.083, R0/F0 1.034; cos(L0,R0) 0.5933; cos(F0,L0) 0.7647.

```json
{
 "time_utc": "2026-12-01 03:32:05",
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
    "n_members": 1569,
    "logs_seen": [
     "2021.05.25.14.26.37_veh-27_04122_04279"
    ],
    "n_logs_seen": 1,
    "head_log": "2021.05.25.14.26.37_veh-27_04122_04279",
    "camera_counts": {
     "CAM_F0": 314,
     "CAM_L0": 314,
     "CAM_L1": 314,
     "CAM_L2": 314,
     "CAM_R0": 308
    },
    "has_F0_L0_R0": true,
    "first_offset": {
     "CAM_F0": 10240,
     "CAM_L0": 59576320,
     "CAM_L1": 126259200,
     "CAM_L2": 188139520,
     "CAM_R0": 253501440
    },
    "bytes_read": 316600320,
    "stopped_reason": "needed_frames_stored",
    "frames_stored": {
     "CAM_F0": 32,
     "CAM_L0": 32,
     "CAM_R0": 32
    },
    "n_target_frames": 32,
    "n_target_paths": 96,
    "n_stored_complete_frames": 32,
    "stored_names_sample": [
     "2021.05.25.14.26.37_veh-27_04122_04279/CAM_F0/00341bb7fc83539e.jpg",
     "2021.05.25.14.26.37_veh-27_04122_04279/CAM_F0/036c46d234105787.jpg",
     "2021.05.25.14.26.37_veh-27_04122_04279/CAM_F0/098159f671e252e9.jpg",
     "2021.05.25.14.26.37_veh-27_04122_04279/CAM_F0/101a65ac3a4f5e72.jpg",
     "2021.05.25.14.26.37_veh-27_04122_04279/CAM_F0/15ce172f2d465d4d.jpg",
     "2021.05.25.14.26.37_veh-27_04122_04279/CAM_F0/1641997a1d635c3c.jpg",
     "2021.05.25.14.26.37_veh-27_04122_04279/CAM_F0/1ef442be684e5bd7.jpg",
     "2021.05.25.14.26.37_veh-27_04122_04279/CAM_F0/350e3d08f73853b5.jpg"
    ],
    "stored_names_sha256": "9e819f5b1dd3b9555eac9279763d7bce38a5f63059f047a38e0924f3ee7a0e9a",
    "pickle_missing": false,
    "pickle_error": null,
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
    "n_members": 2,
    "logs_seen": [
     "2021.09.09.19.10.24_veh-39_00148_00372"
    ],
    "n_logs_seen": 1,
    "head_log": "2021.09.09.19.10.24_veh-39_00148_00372",
    "camera_counts": {
     "CAM_F0": 1
    },
    "has_F0_L0_R0": false,
    "first_offset": {
     "CAM_F0": 10240
    },
    "bytes_read": 174080,
    "stopped_reason": "missing_pickle",
    "frames_stored": {
     "CAM_F0": 0,
     "CAM_L0": 0,
     "CAM_R0": 0
    },
    "n_target_frames": 0,
    "n_target_paths": 0,
    "n_stored_complete_frames": 0,
    "stored_names_sample": [],
    "stored_names_sha256": null,
    "pickle_missing": true,
    "pickle_error": "metadata pickle missing for head log 2021.09.09.19.10.24_veh-39_00148_00372",
    "image_hw_examples": {},
    "truncated_stream_expected": true,
    "archive_size_bytes": 3370355258,
    "published_sha256_available": true,
    "head_error": null
   }
  },
  "bytes_read": 316774400,
  "pass": false,
  "criteria": "Target frames are the first 32 complete F0/L0/R0 frames in the head log's metadata pickle; those members are stored (not the first 32 of each camera in tar order). CAM_F0, CAM_L0 and CAM_R0 all seen in each listed archive head within the byte cap; sampled images are 1080x1920; the server reports each archive's size. Reading continues until every target F0/L0/R0 image has been stored, or until the byte cap, whichever is first; it does not stop at the first CAM_R0. If the cap is hit after CAM_R0 has been seen but fewer than 32 target frames of some needed camera were stored, this item still passes and the counts are recorded. If CAM_R0 is not found within the cap, or the head log's pickle is missing, this item fails and the 32-archive pass does not start."
 },
 "item4_side_crops": {
  "n_scenes_found": 8,
  "static_clip_fallback": false,
  "logs_used": [
   "2021.05.25.14.26.37_veh-27_04122_04279"
  ],
  "n_scenes": 8,
  "channels": 256,
  "finite_fraction": {
   "F0": 1.0,
   "L0": 1.0,
   "R0": 1.0
  },
  "mean_over_all": {
   "F0": 0.110843226313591,
   "L0": 0.09811398386955261,
   "R0": 0.13402938842773438
  },
  "median_channel_sd": {
   "F0": 0.7801567912101746,
   "L0": 0.8161609768867493,
   "R0": 0.8019936084747314
  },
  "sd_ratio_L0_over_F0_median": 1.0830066204071045,
  "sd_ratio_L0_over_F0_frac_in_range": 1.0,
  "scene_variation_L0": 0.12707220017910004,
  "sd_ratio_R0_over_F0_median": 1.0340797901153564,
  "sd_ratio_R0_over_F0_frac_in_range": 1.0,
  "scene_variation_R0": 0.06857985258102417,
  "cos_L0_R0_mean_over_scenes": 0.5932964086532593,
  "cos_F0_L0_mean_over_scenes": 0.7647235989570618,
  "cos_F0_R0_mean_over_scenes": 0.7631635665893555,
  "criteria": {
   "S0_enough_scenes": true,
   "S1_all_finite": true,
   "S2_median_sd_ratio_in_range": true,
   "S3_90pct_channels_in_range": true,
   "S4_cos_L0_R0_below_0.99": true,
   "S5_scene_variation": true
  },
  "pass": true,
  "criteria_text": "S0-S5 in ic041/stepchecks.py (finite; median SD ratio side/front in [0.1,10]; >=90% channels in range; cos(L0,R0)<0.99; scene variation > 1e-3)"
 },
 "item5_preprocessing": {
  "pass": true,
  "summary": "8 passed in 0.40s",
  "upstream_equality_test_ran": true,
  "criteria": "tests/test_archive_preprocess.py passes (including equality with the upstream front-only builder)"
 },
 "pass": false
}
```
