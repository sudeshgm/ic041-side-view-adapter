# Job 1, run 3: small outputs (counts, checks, manifests)

Source: `small_outputs.tar.gz` (409,907 bytes, SHA-256 `09f191db9ab2be7ad7c13385af6c7aeca0f9c7480fc240c7c6e2065dfc73ada6`), produced by the single-pass windowed extraction at repository commit ec74c74 on a single T4, free tier. Window plan: `evidence/window_plan.json`.

Contents: check summaries (`checks.md`, `status.json`, `step0_report.md`, `step0_stats.json`, `c1.json`, `c2.json`, `c3.json`), per-archive verification and matching record (`pass01_meta.json`, `log_archive_map.json`), scene-token manifests (`manifest_*_tokens.csv`: token, log name, timestamp, map location; no features), counts (`manifest_counts.json`), environment (`env_report.json`, `run_meta.json`), and the stage log (`log.txt`).

Not included: the 38 feature shards (`pass01_*.npz`, `train_*.npz`, `val_*.npz`, about 6 GB). `SHA256SUMS.txt` lists their SHA-256 values; those files are not part of this repository. No raw images, no per-scene features and no model scores are stored here.

Headline numbers: 29/29 archives verified (149,461,503,521 bytes, size and SHA-256 equal to the Hub's, one attempt each); 288/288 window logs matched; 18,368/18,368 candidate scenes complete (65,643 of 65,643 frames found); 0 non-finite tokens; training 16,293 scenes in 259 logs, validation 2,000 scenes in 29 logs, no log in both; criteria S0–S5 pass on 8 Step 0 scenes and on 2,000 training scenes; end-to-end versus cached trajectories differ by at most 0.00216 m (x, y) on 64 scenes (tolerance 0.01 m).
