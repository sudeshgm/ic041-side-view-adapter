# Job 1 checks

Status: **complete**

- Step 0: **PASS** (item1_encoder=ok, item2_archives=ok, item3_metadata=ok, item4_side_crops=ok, item5_preprocessing=ok)
  - side-crop criteria: S0_enough_scenes=True, S1_all_finite=True, S2_median_sd_ratio_in_range=True, S3_90pct_channels_in_range=True, S4_cos_L0_R0_below_0.99=True, S5_scene_variation=True
- C1 end to end vs cached (max |x|,|y| difference 0.002162933349609375 m, tolerance 0.01 m): **PASS**
- single pass: 29/29 archives verified (29 attempts, 149461503521 bytes streamed), complete scenes 18368 of 18368 candidates (dropped 0); non-finite tokens 0
  - P1 window logs matched 1.0 (288/288), P2 complete fraction 1.0 (18368/18368): PASS; per-log complete fraction {'min': 1.0, 'median': 1.0, 'logs_with_zero_complete': 0}
  - layout check (diagnostic): first log as planned 29/29, logs ascending 29/29, logs outside expected range 0; missing frames {'missing_current_frames': 0, 'missing_previous_frames': 0, 'frames_stored': 65643, 'frames_needed': 65643}
- C2 token health (criteria S1-S5 on training tokens, 2000 scenes): **PASS**; criteria {'S0_enough_scenes': True, 'S1_all_finite': True, 'S2_median_sd_ratio_in_range': True, 'S3_90pct_channels_in_range': True, 'S4_cos_L0_R0_below_0.99': True, 'S5_scene_variation': True}
- C3 counts: train 16293 scenes / 259 logs; val 2000 scenes / 29 logs; train-val log overlap 0; dropped {1: 0}
- C4 timings and bytes: `pass01_meta.json` (per archive: `bytes`, attempts with `sec`, `sec_encode`; `sec_total`, `bytes_streamed`) and `status.json`.
