# IC041 gate checks: pooled side-camera tokens on a frozen front-only planner
Checked 28 Nov 2026. No data or weights were installed or run; only papers, API listings and small source files were read. Raw outputs are in `evidence/`.

| Check | Result |
|---|---|
| Novelty | **Cleared, narrowly** (L51 = 4): no paper retrofits live side-camera tokens onto a frozen front-only planner. Closest overlap is ForeseeDrive's zero-gated residual adapter on a frozen NAVSIM planner (different input and purpose). |
| Expected strength | **Weak to borderline.** Headroom from extra cameras on NAVSIM is small (+1.2 EPDMS front → three cameras in SV-WAM). Realistic venue as scoped: workshop / robotics journal. It becomes stronger only with a large gain on lateral scenes, and across several planners. |
| Feasibility | **Feasible on a single T4** for the cached-feature design. The faithful full multi-camera retrain is not feasible on a single T4 in reasonable time (estimate below) and is optional. |

## 1. Novelty
Latest versions opened (full text): DriveZero 2609.06055 v1 (HTML incl. appendices), ForeseeDrive 2611.14286 v1 (PDF incl. appendix), FROST-Drive 2601.03460 v1 (PDF), Drive-JEPA 2601.22032 v2, SV-WAM 2609.03602 v3.
- **ForeseeDrive** ("the pretrained generator remains frozen while the predictor and residual adapters are trained"; bias-free adapter with zero-initialised scales so zero tokens are an exact no-op; aligned/shuffled/zero-token controls; DiffusionDrive on NAVSIM; controlled gain +0.12 PDM, described as a mechanism probe). Same adapter template, input is predicted future tokens.
- **DriveZero**: CAM_F0/B0/L0/R0 from the start, 16 registers per camera, frozen DriveVFM backbone with rank-32 LoRA, trained planner. No front-only baseline, no gate.
- **FROST-Drive**: frozen InternVL3 encoder, query adapter over five cameras from the start, trained planner, Waymo E2E.
- **Drive-JEPA**: "We use only the front-view camera" (appendix Table 8: 2×512×256). No surround ablation.
Searches (28 Nov 2026): Semantic Scholar (10 keyword and 5 snippet queries, forward citations of Drive-JEPA (51), DrivoR (85), FROST-Drive (7), SV-WAM (4), ForeseeDrive (0), ScaleDrive (0), ConDenseDrive (0)); arXiv website search, 12 queries, newest first, results to 25 Nov 2026; OpenReview search, 8 queries. The arXiv export API returned HTTP 500 for every query, so the website search was used. Abstracts opened for 2611.31814 (R2R), 2611.27330, 2611.10264, 2605.31116, 2611.00044, 2610.22041, 2608.18035, 2611.26294. None adds side views to a frozen front-only planner. Limits: most new Sep–Nov 2026 papers were judged by abstract only.

## 2. Strength
- SV-WAM Table 1 (NAVSIMv2 navtest, own controlled rows): C×1 89.3, C×3 90.5, C×6 91.0 EPDMS. A retrofit onto a frozen planner can recover at most part of +1.2/+1.7 overall, so overall gains are expected to be small (see `PREREG_DRAFT.md` §9).
- The same adapter template already gave +0.12 PDM on a frozen NAVSIM planner in ForeseeDrive.
- arXiv:2611.33878 (25 Nov 2026) reports that 95% of NAVSIM test samples lie within 10 m of a training sample and that turn scores track memorised geometry. A gain on lateral scenes can be memorisation unless controlled (`PREREG_DRAFT.md` §7).
- Open-loop NAVSIM may not reflect closed-loop lateral failures (arXiv:2611.32650).
- The study covers one planner.

## 3. Feasibility
**Code and weights** (GitHub/HF APIs, 28 Nov 2026): Drive-JEPA code is Apache-2.0 (commit 548bb82, 29 Sep 2026); the perception-free ViT-L checkpoint is 3,720,285,081 B under CC0-1.0, not gated. `front_only=false` is supported by the released feature builder (stitched L0/F0/R0 at 1024×256). The perception-free loss is L1 only, so the 22.19 / 33.46 GB train metric caches are not needed. Details and all sizes: `DATA.md`.
**Data:** the training subset (16,293 scenes, validation 2,000; at most 20,000 by rule) is cut from four log windows of the sorted navtrain list; because the Hugging Face `current` and `history` archives are not log-aligned (`DATA.md`), 29 archives (149.5 GB) are streamed once, plus 7.05 GB of trainval metadata and the 3.72 GB checkpoint (≈ 161 GB for job 1, limit 240 GB). Full navtest needs the 32 camera shards (127.9 GB) plus 0.48 GB metadata, the 3.18 GB metric cache and 0.97 GB of maps. Total transfer ≈ 227 GB for the earlier single-pair estimate (job 1 alone is now ≈ 161 GB, so with navtest (132.5 GB) the study total is ≈ 295 GB, each part streamed once); none of it needs to be stored, because the design keeps only per-view 128×256 fp16 tokens (about 196 KB per scene; ≈ 3.9 GB for 20k training scenes and ≈ 2.4 GB for ≈ 12k test scenes).
**Compute (estimates, single T4, ViT-L ≈ 304 M parameters):**
| Step | Estimate |
|---|---|
| Feature extraction, ≈ 25k window scenes × 3 views × 2 frames (job 1) | ~3–4 T4-h wall time on one T4 (stream ≈ 33 min at 79 MB/s, decode ≈ 100k frames, ≈ 75k clips), stream-limited |
| Feature extraction, full navtest | ~1–1.5 T4-h GPU time, stream-limited |
| Arms A1, A1b, A2, A3, A4, A5 on cached features (5/5/5/3/3/3 seeds, 20 epochs, ~0.5 M-parameter adapter) | ~2–5 T4-h in total |
| PDM scoring of ~25 arm-seed runs on navtest | CPU, a few hours |
| A6 faithful full multi-camera retrain (optional, not planned) | ~40–60 T4-h per seed |
Pending (needs execution): the window pass of job 1 (frame matching across archives; P1/P2), A0 reproduction on navtest. Resolved by job-1 run 2: side-crop token statistics (S1–S5 pass: 8 scenes, side/front SD ratio L 1.16 R 1.02, cos(L,R) 0.37) and cache fidelity C1 (0.0020 m); archive pairing answered NO (`current_n`/`history_n` not log-aligned). Earlier pending: side-crop token statistics from the released encoder, A0 reproduction on navtest. Settled since the first draft (28 Nov 2026, CPU only): L0/R0 frames exist in both the `current` and the `history` archives (inventory of the first 100 MB of each); the released agent cannot be built without the separate 5.13 GB initialisation file, but the encoder can be built with the same constructor and loaded from the released checkpoint (key names and shapes match: `tests/test_released_ckpt_layout.py`); navtest primary-subset counts (`PREREG_DRAFT.md` §6).
