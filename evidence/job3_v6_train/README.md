# Job 3 v6 train checkpoints — expected sha256 pins

`expected_ckpt_sha256.txt` lists the sha256 digest of every completed v6 train checkpoint
for arms A1, A1b, A2, A3 and A4 (21 arm × seed runs). There is no A5 entry: no A5
checkpoint was flushed. The file is in sha256sum format (`HASH  ARM_seedN.pt`) and is
the pin passed to `--expected-ckpt-sha`.

The digests come from the `trained ARM seed=N sha256=…` lines of the v6 train session
log. Training is deterministic: the same arm × seed produced the same sha256 on every
complete run of that seed (21 unique runs, no conflicting digests). The on-disk
`checkpoints_manifest.json` may lag the files (it can stop at A2 seed 3 while
A2 seed 4 and all of A3 and A4 are already present). A later train session should
accept each of these 21 files when the digest matches this pin, merge them into the
manifest, and train only A5 (seeds 0–2) plus A5 learning-rate selection if
`lr_A5.json` is absent.

A scoring session with `--score-runs S1` needs only the S1 trained checkpoints
(A1, A1b, A2, A3) verified against this file, plus the untrained A0 baseline. It
does not need `status.json` `final=train_complete`, A4 or A5 checkpoints, or
A4/A5 learning-rate records.

## Per-seed wall times recorded during the complete A1–A4 pass

Times are wall-clock intervals between successive checkpoint write times on the
train volume (Asia/Calcutta, IST). They are consistent with the Job 3 v5 T4
measurements (A1 later seeds 505.2 s / ~8.4 min; A4 later seeds 301.6 s / ~5.0 min).

- A1 seeds 1–4: about 8 min 40 s each (20:33:09, 20:41:48, 20:50:28, 20:59:08 IST).
- A1b later seeds: about 8 min 44 s–8 min 48 s each.
- A2 later seeds: about 4 min 35 s each.
- A4 seeds 1–4: about 4 min 28 s each (15:23:10, 15:27:38, 15:32:07, 15:36:34 IST).

A5 later-seed time is estimated from the v5 T4 ratio (1,769 s / 302 s ≈ 5.9) times
the ~4.5 min A4 later-seed interval: about 26–30 min per seed, well under 2.5 h.
A5 learning-rate selection was 5,285 s (1 h 28 min) on the v5 T4. Three A5 seeds
are about 1.5 h if `lr_A5.json` is reused, or about 2.9 h if selection is rerun.

Serial official scoring of 12,146-scene tables at the measured V2 rate (1,405 s)
is about 6.9 T4-h for S1 (17 tables, including a second A0 table in the scoring
loop plus V2) and about 3.4 T4-h for S2 (8 tables). `--score-workers 8` is
allowed and must preserve token order; estimates here do not assume a speedup.
