# Job 2 v5 (navtest frozen-encoder extraction), complete

Status: `final=complete`. Step 0 items 1–5 PASS. All 32 camera archives verified on the first attempt. 12,146 of 12,146 navtest scenes extracted (0 dropped). N1/N2 PASS. C1/C2/C3 PASS.

Tarball sha256: `dfa1812a0b2a4c3bfc6ec37af8a57e754b6b35a2eae2bd1f93837c10eaedc278` (226,128 B).

Checkpoint SHA-256 matched CHECKSUMS.md before Step 0. The checkpoint was attached, not downloaded:
`982960aed9e82900584d20c676ba9a7498add912bed94a3e7fa5f4d22bff6237`.
Code: ic041 `c6e05534b18df4db6697175624babaeb4bf28c3e`, Drive-JEPA `548bb8215e3aae18e162a0f12f1ba83b4d3eb57e`, navsim `0a380a9063d7162ec93d0f51e9990ebac585f720`.
`--stream-limit-bytes 131338495073`. `--head-mb` was not passed (orchestrator default 500). Cap not hit. No `stream_limit` stop. Free single T4; no paid compute. The pass was not resumed (`resumed` is false; `phases_done` is `["step0"]` after Step 0, then the 32-archive pass ran in the same session).

`run_meta.json`: `args.stream_limit_bytes` = 131338495073, `args.stream_limit_gb` = null, `args.head_mb` = 500, `git.ic041_repo` = `c6e05534b18df4db6697175624babaeb4bf28c3e`. `status.json` `updated_utc` = 2026-12-01 04:46:06 UTC (2026-12-01 10:16:06 IST). The log starts at 03:54:48 UTC (09:24:48 IST).

Test metadata was streamed from `openscene_metadata_test.tgz` under the orchestrator gate that requires size 476,034,809 B and SHA-256 `871ba786da584e03f5151924674ab006e83782f796a979ee5dd144b5c6dca1ab` before Step 0; a mismatch would have stopped as `stopped:metadata_size` or `stopped:metadata_hash`. The run reached Step 0 and recorded `pickles_seen=147`, `pickles_kept=137`, `logs_wanted=137`, `navtest_wanted=136`, `navtest_missing=0`, and one extra head pickle kept (`2021.09.09.19.10.24_veh-39_00148_00372`). The eval set is unchanged: item 3 reports 12,146 scenes in 136 logs.

## Step 0

All five items PASS (`step0_stats.json`, `step0_report.md`).

- item1_encoder PASS.
- item2_archives PASS, `bytes_read=722944000`. Path-targeted store of the first 32 complete F0/L0/R0 frames in pickle order, or 500 MB; both named heads stopped at `needed_frames_stored` with 32 of each of CAM_F0, CAM_L0 and CAM_R0.
  - `openscene_sensor_test_camera_0.tgz`: head log `2021.05.25.14.26.37_veh-27_04122_04279`, 316,600,320 B.
  - `openscene_sensor_test_camera_1.tgz`: head log `2021.09.09.19.10.24_veh-39_00148_00372`, 406,343,680 B. That log is not in the 136-log navtest filter; its pickle was kept only for Step 0.
- item3_metadata PASS: 12,146 scenes, 136 logs; 20-scene path sample clean.
- item4_side_crops PASS: 8 scenes, S0–S5 all true.
- item5_preprocessing PASS (upstream equality test ran).

## 32-archive pass, N1/N2, C1–C3

`pass01_meta.json`: 32 of 32 archives planned and done, `archives_verified=true`, 32 attempts in total (one per archive), `bytes_streamed=127882665618` (equals the Hub total 127,882,665,618 B). `n_scenes=12146`, `n_candidate_scenes=12146`, `n_dropped_missing_frames=0`, `nonfinite_tokens=0`, `stopped=null`, `sec_total≈2957`. Frames stored 42,741 of 42,741 needed. Layout: 0 unexpected logs.

- N1: 136/136 navtest logs seen (fraction 1.0). N2: 12,146/12,146 complete (fraction 1.0). Per-log complete fraction min=1.0, median=1.0, logs with zero complete=0.
- C1 (end-to-end vs cached, 64 scenes, tolerance 0.01 m): PASS. max |x|,|y| difference 0.0053691864013671875 m; max |heading| 0.00023174285888671875 rad.
- C2 (S1–S5 on 2,000 navtest scenes in SHA-256(token + "ic041") order): PASS. All criteria true.
- C3: 12,146 scenes / 136 logs; maps sg-one-north, us-ma-boston, us-nv-las-vegas-strip, us-pa-pittsburgh-hazelwood; dropped 0; missing filter tokens 0: PASS.

`status.json` reports `streamed_gb: 129.1` (one-decimal display). The billed stream of this attempt, as integers, is:

```
test metadata                 476,034,809 B
Step 0 heads                  722,944,000 B   (316,600,320 + 406,343,680)
32 camera archives        127,882,665,618 B   (32/32, one attempt each)
------------------------------------------------
Job 2 v5 billed           129,081,644,427 B   (129.081644427 GB)
Hard cap                  131,338,495,073 B
Under the cap by            2,256,850,646 B
```

SHA-256 values of the 13 feature shards (`pass01_00.npz` … `pass01_12.npz`; not stored in this repository) are in `SHA256SUMS.txt`. Per-scene features stay in the private notebook output and are not copied here.
