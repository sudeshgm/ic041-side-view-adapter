# Job 2 checks

Status: **complete**

- Step 0: **PASS** (item1_encoder=ok, item2_archives=ok, item3_metadata=ok, item4_side_crops=ok, item5_preprocessing=ok)
  - side-crop criteria: S0_enough_scenes=True, S1_all_finite=True, S2_median_sd_ratio_in_range=True, S3_90pct_channels_in_range=True, S4_cos_L0_R0_below_0.99=True, S5_scene_variation=True
- C1 end to end vs cached (max |x|,|y| difference 0.0053691864013671875 m, tolerance 0.01 m): **PASS**
- single pass: 32/32 archives verified (32 attempts, 127882665618 bytes streamed), complete scenes 12146 of 12146 candidates (dropped 0); non-finite tokens 0
  - N1 logs seen 136/136 (fraction 1.0), N2 complete 12146/12146 (fraction 1.0): PASS; per-log complete fraction {'min': 1.0, 'median': 1.0, 'logs_with_zero_complete': 0}
  - layout check (diagnostic): logs in the planned shard list, unexpected 0, logs ascending 0/32; missing frames {'missing_current_frames': 0, 'missing_previous_frames': 0, 'frames_stored': 42741, 'frames_needed': 42741}
- C2 token health (criteria S1–S5 on 2,000 navtest scenes, SHA-256(token + "ic041") order): **PASS**; criteria {'S0_enough_scenes': True, 'S1_all_finite': True, 'S2_median_sd_ratio_in_range': True, 'S3_90pct_channels_in_range': True, 'S4_cos_L0_R0_below_0.99': True, 'S5_scene_variation': True}
- C3 counts: navtest 12146 scenes / 136 logs; maps ['sg-one-north', 'us-ma-boston', 'us-nv-las-vegas-strip', 'us-pa-pittsburgh-hazelwood']; dropped {1: 0}; missing filter tokens 0: **PASS**
- C4 timings and bytes: `pass01_meta.json` (per archive: `bytes`, attempts with `sec`, `sec_encode`; `sec_total`, `bytes_streamed`) and `status.json`.
