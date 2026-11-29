# Job 2, Step 0 report (navtest)

Overall: **FAIL**

| Item | Result |
|---|---|
| item1_encoder | PASS |
| item2_archives | FAIL |
| item3_metadata | PASS |
| item4_side_crops | PASS |
| item5_preprocessing | PASS |

## Side-crop criteria ([VERIFY] side crops)

| Criterion | Pass |
|---|---|
| S0_enough_scenes | True |
| S1_all_finite | True |
| S2_median_sd_ratio_in_range | True |
| S3_90pct_channels_in_range | True |
| S4_cos_L0_R0_below_0.99 | True |
| S5_scene_variation | True |

Scenes: 8; median SD ratio L0/F0 1.080, R0/F0 1.016; cos(L0,R0) 0.6070; cos(F0,L0) 0.7511.

```json
{
 "time_utc": "2026-11-29 03:04:34",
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
  "head_bytes": 300000000,
  "n_archives": 2,
  "archives": {
   "openscene_sensor_test_camera_0.tgz": {
    "n_members": 1489,
    "logs_seen": [
     "2021.05.25.14.26.37_veh-27_04122_04279"
    ],
    "n_logs_seen": 1,
    "camera_counts": {
     "CAM_F0": 314,
     "CAM_L0": 314,
     "CAM_L1": 314,
     "CAM_L2": 314,
     "CAM_R0": 228
    },
    "has_F0_L0_R0": true,
    "image_hw_examples": {
     "CAM_F0": [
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
    "n_members": 1663,
    "logs_seen": [
     "2021.09.09.19.10.24_veh-39_00148_00372"
    ],
    "n_logs_seen": 1,
    "camera_counts": {
     "CAM_F0": 448,
     "CAM_L0": 448,
     "CAM_L1": 448,
     "CAM_L2": 315
    },
    "has_F0_L0_R0": false,
    "image_hw_examples": {
     "CAM_F0": [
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
  "pass": false,
  "criteria": "CAM_F0, CAM_L0, CAM_R0 present in each listed archive head; sampled images are 1080x1920; the server reports each archive's size"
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
   "F0": 0.11305536329746246,
   "L0": 0.09847109019756317,
   "R0": 0.13082489371299744
  },
  "median_channel_sd": {
   "F0": 0.7878959774971008,
   "L0": 0.8181982040405273,
   "R0": 0.8012169599533081
  },
  "sd_ratio_L0_over_F0_median": 1.0800275802612305,
  "sd_ratio_L0_over_F0_frac_in_range": 1.0,
  "scene_variation_L0": 0.11073144525289536,
  "sd_ratio_R0_over_F0_median": 1.015625238418579,
  "sd_ratio_R0_over_F0_frac_in_range": 1.0,
  "scene_variation_R0": 0.08623462915420532,
  "cos_L0_R0_mean_over_scenes": 0.6070482730865479,
  "cos_F0_L0_mean_over_scenes": 0.7511231303215027,
  "cos_F0_R0_mean_over_scenes": 0.787152886390686,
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
