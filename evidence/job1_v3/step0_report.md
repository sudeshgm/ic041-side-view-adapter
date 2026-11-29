# Job 1, Step 0 report

Overall: **PASS**

| Item | Result |
|---|---|
| item1_encoder | PASS |
| item2_archives | PASS |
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

Scenes: 8; median SD ratio L0/F0 1.163, R0/F0 1.018; cos(L0,R0) 0.3688; cos(F0,L0) 0.6534.

```json
{
 "time_utc": "2026-11-28 23:17:59",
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
  "scenes_found": 103288,
  "scenes_expected": 103288,
  "logs": 1192,
  "sample_checked": 20,
  "sample_bad_paths": [],
  "pass": true,
  "criteria": "scene count equals the filter's token count; 20 random scenes have well-formed F0/L0/R0 paths at t and t-1"
 },
 "item2_archives": {
  "pair": 1,
  "head_bytes": 300000000,
  "current": {
   "n_members": 977,
   "logs_seen": [
    "2021.05.12.19.36.12_veh-35_00005_00204",
    "2021.05.12.19.36.12_veh-35_00215_00405",
    "2021.05.12.19.36.12_veh-35_00416_00557",
    "2021.05.12.19.36.12_veh-35_00568_01168"
   ],
   "n_logs_seen": 4,
   "camera_counts": {
    "CAM_B0": 256,
    "CAM_F0": 86,
    "CAM_L0": 86,
    "CAM_L1": 86,
    "CAM_L2": 86,
    "CAM_R0": 86,
    "CAM_R1": 86,
    "CAM_R2": 86,
    "MergedPointCloud": 86
   },
   "has_F0_L0_R0": true,
   "image_hw_examples": {
    "CAM_F0": [
     1080,
     1920
    ]
   },
   "truncated_stream_expected": true,
   "archive_size_bytes": 9469285958,
   "published_sha256_available": true,
   "head_error": null
  },
  "history": {
   "n_members": 1087,
   "logs_seen": [
    "2021.05.12.19.36.12_veh-35_00215_00405",
    "2021.05.12.19.36.12_veh-35_01400_01643",
    "2021.05.12.22.00.38_veh-35_00215_00995"
   ],
   "n_logs_seen": 3,
   "camera_counts": {
    "CAM_B0": 148,
    "CAM_F0": 148,
    "CAM_L0": 148,
    "CAM_L1": 148,
    "CAM_L2": 148,
    "CAM_R0": 148,
    "CAM_R1": 60,
    "CAM_R2": 55,
    "MergedPointCloud": 55
   },
   "has_F0_L0_R0": true,
   "image_hw_examples": {
    "CAM_F0": [
     1080,
     1920
    ]
   },
   "truncated_stream_expected": true,
   "archive_size_bytes": 3831962664,
   "published_sha256_available": true,
   "head_error": null
  },
  "pass": true,
  "criteria": "CAM_F0, CAM_L0, CAM_R0 present in both archives; sampled images are 1080x1920; the server reports each archive's size"
 },
 "item4_side_crops": {
  "n_scenes_found": 8,
  "static_clip_fallback": false,
  "logs_used": [
   "2021.05.12.19.36.12_veh-35_00005_00204",
   "2021.05.12.19.36.12_veh-35_00215_00405"
  ],
  "n_scenes": 8,
  "channels": 256,
  "finite_fraction": {
   "F0": 1.0,
   "L0": 1.0,
   "R0": 1.0
  },
  "mean_over_all": {
   "F0": 0.12332253158092499,
   "L0": 0.07689325511455536,
   "R0": 0.11640553176403046
  },
  "median_channel_sd": {
   "F0": 0.9523169994354248,
   "L0": 1.104257583618164,
   "R0": 0.9377386569976807
  },
  "sd_ratio_L0_over_F0_median": 1.1633224487304688,
  "sd_ratio_L0_over_F0_frac_in_range": 1.0,
  "scene_variation_L0": 0.37662288546562195,
  "sd_ratio_R0_over_F0_median": 1.0175905227661133,
  "sd_ratio_R0_over_F0_frac_in_range": 1.0,
  "scene_variation_R0": 0.3344162106513977,
  "cos_L0_R0_mean_over_scenes": 0.3687575161457062,
  "cos_F0_L0_mean_over_scenes": 0.6533799767494202,
  "cos_F0_R0_mean_over_scenes": 0.5057567358016968,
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
  "summary": "5 passed in 0.59s",
  "upstream_equality_test_ran": true,
  "criteria": "tests/test_archive_preprocess.py passes (including equality with the upstream front-only builder)"
 },
 "pass": true
}
```
