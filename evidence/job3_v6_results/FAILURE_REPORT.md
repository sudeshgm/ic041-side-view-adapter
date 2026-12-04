# Job 3 v6 results — KILL under the frozen section 10 rule

Date: 2026-12-04 (Asia/Calcutta).

The CPU merge of the flushed official PDM tables returns **KILL**. The frozen rule (PREREG.md §10) is unchanged. A KILL on this rule is reported as a KILL even if secondary analyses look favourable.

## Inputs

- S1 partial scoring outputs: A0 seed 0; A1 seeds 0–4; A1b seeds 0–2; A2 seeds 0–4; A3 seed 0. Each table has 12,146 scenes. The box checksum file for that folder matches every file, including `log.txt`. The volume `SHA256SUMS.txt` inside the same small-output folder matches every file except `log.txt`, which was appended later.
- S2A4 scoring outputs: A4 seeds 0–4, `final=score_complete`, 12,146 scenes each. Box and volume checksums match every listed file.
- Checkpoint digests recorded on the scoring logs (`loaded ARM seed=N sha256=…`) match `evidence/job3_v6_train/expected_ckpt_sha256.txt` for every loaded trained arm × seed (S1: A1, A1b, A2, A3; S2A4: A4). The copied `checkpoints_manifest.json` in those outputs is stale and stops at A2 seed 3; the log lines are the loaded-checkpoint record.
- Validity: V0 pass, V2 pass (A0 overall PDMS 89.21657996148332 versus published 89.0).
- A5 was not trained. A5 is the upper-bound arm and is not an input to the section 10 rule. Predicted effect P4 is not evaluated.
- A3 seeds 1–2 were not yet available. A3 is not an input to the section 10 rule. A3 below is seed 0 only, and P5 is provisional.

Primary subset = TURN ∪ LCM (2,568 of 12,146 scenes: TURN 2,418, LCM 150). Seed mean m and sample SD s (n−1) are computed as in PREREG.md §10. A1best is the better of A1 and A1b on the primary-subset seed mean.

## Primary subset (PDMS, 0–100)

| Arm | Seeds | m | s |
| A0 | 0 | 86.472227 | — (one seed) |
| A1 | 0–4 | 87.814839 | 0.139990 |
| A1b | 0–2 | 87.756009 | 0.301388 |
| A2 | 0–4 | 87.161124 | 0.159783 |
| A3 | 0 only | 87.270092 | — (one seed; provisional) |
| A4 | 0–4 | 86.900618 | 0.218676 |

A1best = A1 (87.814839 > 87.756009).

G = m(A2) − m(A1best) = 87.161124 − 87.814839 = **−0.653715**.
s* = max(s(A2), s(A1best)) = 0.159783.
2·s* = **0.319565**.
KILL condition: G < 2·s* → −0.653715 < 0.319565 → **true**.

A2 − A4 = **0.260505**.
2·max(s(A2), s(A4)) = 2·max(0.159783, 0.218676) = **0.437352**.
Attribution condition: A2 − A4 ≥ 2·max(s(A2), s(A4)) → false. This does not change the verdict, which is already KILL.

## Full navtest (PDMS, 0–100)

| Arm | Seeds | m | s |
| A0 | 0 | 89.216580 | — |
| A1 | 0–4 | 90.153967 | 0.112049 |
| A1b | 0–2 | 90.151630 | 0.255788 |
| A2 | 0–4 | 89.967367 | 0.029124 |
| A3 | 0 only | 90.018688 | — (provisional) |
| A4 | 0–4 | 89.901698 | 0.067658 |

No-regression condition (overall): m(A2) ≥ m(A0) − 0.5 → 89.967367 ≥ 88.716580 → **true**. This does not change the verdict, which is already KILL.

## Predicted effects (§9; not part of the rule)

- P1 overall A2 − A1best ∈ [0.0, +0.8]: **false** (−0.186600).
- P2 subset A2 − A1best ∈ [+0.3, +2.5]: **false** (−0.653715).
- P3 subset A2 − A4 ≥ +0.5: **false** (0.260505).
- P4 subset A5 − A2 ≥ +0.5: **not evaluated** (A5 not trained).
- P5 |A3 − A2| ≤ 0.5 on the subset: **true on A3 seed 0 only** (|87.270092 − 87.161124| = 0.108969). Provisional pending A3 seeds 1–2.
- P6 far-stratum gain ≥ 50% of near-stratum gain: true in the merged stratified report, but G is negative, so this does not indicate a positive gain.

Scene-level paired bootstrap 95% CI of G (10,000 resamples, seeds averaged): −1.021882 to −0.298745. Reported; not part of the rule.

## Verdict

**KILL.** On the primary subset, A2 is below A1best, and the gap (−0.653715) is larger in magnitude than 2·s* (0.319565). The overall no-regression check passes. The attribution check fails. Neither of those secondary conditions can overturn a KILL.

A later merge that adds A3 seeds 1–2 can update P5 only. It does not change the section 10 inputs (A0, A1, A1b, A2, A4), all of which are already present.
