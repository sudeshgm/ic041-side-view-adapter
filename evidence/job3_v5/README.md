# Job 3 v5 (all arms trained; session limit during official scoring of A1)

Status: `final=stopped:session`. The env gate, training smoke, V0, official-scorer preflight and V2 all passed, and the validity gate recorded `proceed=true`. Learning-rate selection (validation L1 only) and every pre-registered seed training finished for A1–A5. Official PDM scoring of the trained arms then stopped at the session budget while scoring A1. No `decision.json` or `metrics.json` was written. No trained-arm checkpoint was written under `/kaggle/working` (models stayed in memory; the metric cache and maps were extracted only under `/tmp` scratch and were discarded with the session).

Tarball `small_outputs.tar.gz` SHA-256: `1bcd715eec0e2715769eac79c0c06b5d9906e4927157dd932d1a1bb971cf476e` (7,489 B). The archive members are the files in this directory (except this README and `TARBALL_SHA256.txt`); their SHA-256 values are in `SHA256SUMS.txt`, which is also a member of the tarball and is computed over the other members.

Code pin: ic041 `ec42ed687f2d56cba66fd88d9ff5af81c925080b`. Drive-JEPA `548bb8215e3aae18e162a0f12f1ba83b4d3eb57e`, navsim `0a380a9063d7162ec93d0f51e9990ebac585f720`. `--assert-head` matched that pin. `--stream-limit-bytes 6410358417`. `--session-seconds 32400` (9 h). Kernel Python was 3.13; device `cuda:0`.

Billed stream: **4,153,507,771 B** (no retries): `metric_cache.tar` 3,182,510,080 B, then `nuplan-maps-v1.1.zip` 970,997,691 B, equal to the planned scoring-asset size. Maps SHA-256 `444860429f9a3bcf89a6459d683fa82eb9219aa259d8d9b8cdefdb37f0b56b05` matched the pin in `CHECKSUMS.md`. Checkpoint SHA-256 matched (attached, not streamed): `982960aed9e82900584d20c676ba9a7498add912bed94a3e7fa5f4d22bff6237`.

`phases_done`: `["env","smoke","V0","scoring_assets","scorer_preflight","V2","train_A1","train_A1b","train_A2","train_A3","train_A4","train_A5"]`.

- env gate: `pass=true`, nuplan-devkit `ce3c323af01c0d7ec5672f7832ef53f9c679aab0`.
- training smoke: `pass=true` on `cuda:0`.
- V0: `pass=true`, 256/256, max abs difference A2=0.0 and A3=0.0 (tolerance 1e-5).
- Scorer preflight: 8 scenes, overall PDMS 95.85171979522678.
- V2 (A0, untrained baseline, all 12,146 navtest scenes): `pass=true`, overall PDMS 89.21657996148328 versus published 89.0, abs difference 0.2165799614832764 (tolerance 1.0). Components: NC=0.9909023546846698, DAC=0.9655030462703771, EP=0.8303237618348042, TTC=0.9601514902025358, C=0.9998353367363741.
- `validity.json`: V0 true, V2 true, `proceed=true`.
- Training completed for every pre-registered seed (A1/A2/A4 seeds 0–4; A1b/A3/A5 seeds 0–2). `lr_A*.json` records the validation-L1 hyper-parameter choice only.

Wall times (kernel log, seconds from notebook start; session began 15:16 IST on 1 Dec 2026, Asia/Calcutta):

| Phase | Wall |
| --- | --- |
| resolve features + checkpoint hash | 1 min 25 s (to t=187) |
| env gate | 4.2 s |
| training smoke | 11.2 s |
| load navtest 12,146 + V0 | 3.2 s |
| stream metric_cache.tar | 41.7 s |
| stream maps zip | 46.5 s |
| extract cache + maps to `/tmp` scratch | 25.6 s |
| scorer preflight (8 scenes) | 7.3 s |
| V2, A0 on 12,146 scenes | 23 min 25 s (1,405.0 s; 0.116 s/scene) |
| load train/val features | 38.6 s |
| A1 LR selection (inferred) + 5 seeds | 1 h 7 min 21 s (LR 25 min 15 s; later seeds 8 min 25 s each) |
| A1b LR + 3 seeds | 50 min 49 s (LR 25 min 23 s; later seeds 8 min 29 s each) |
| A2 LR + 5 seeds | 49 min 13 s (LR 26 min 50 s; later seeds 4 min 28 s each) |
| A3 LR + 3 seeds | 31 min 49 s (LR 21 min 13 s; later seeds 3 min 32 s each) |
| A4 LR + 5 seeds | 55 min 19 s (LR 30 min 11 s; later seeds 5 min 2 s each) |
| A5 LR + 3 seeds | 2 h 56 min 33 s (LR 1 h 28 min 5 s; later seeds 29 min 29 s each) |
| all LR + all seed training | 7 h 11 min 4 s |
| after last training until stop (scoring A1) | 1 h 10 min 46 s (4,246 s; about three V2-equivalent official scores, not flushed) |
| orchestrator `elapsed_sec` | 31,776.18 s (8 h 49 min 36 s) |

A single official PDM pass over 12,146 scenes therefore costs 1,405 s at this measured rate. The 24 trained arm × seed runs plus A0 would be 9 h 45 min serial, which does not fit in the same 9 h session as the 7 h 11 min of training.

The eval set is unchanged (12,146 tokens in 136 logs). Per-run cap unchanged at 6,410,358,417 B. Free single T4; no paid compute. Earlier Job 3 small outputs were not overwritten.

`run_meta.json`: `git.ic041_repo` = `ec42ed687f2d56cba66fd88d9ff5af81c925080b`.
