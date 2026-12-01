# Job 3 v3 (V0, official PDM preflight, V2, then train arms)

Status: `final=stopped:error`. The env gate, V0, official-scorer preflight and V2 all passed, and the validity gate recorded `proceed=true`. Training then stopped on an uncaught device-mismatch error during the first learning-rate selection of a trained arm, while attaching LoRA (`apply_lora` / `_LoRAParam.forward`: `W + scale * (B @ A)`). LoRA factors were allocated on the default device (CPU) while the frozen planner weights were on `cuda:0`. No trained-arm metric was written.

Tarball `small_outputs.tar.gz` SHA-256: `44bbba39139b11c0f7a50b2b83afbe175ce89f5de5e1e812752eee0e9ab7c851` (6,290 B). The archive members are the files in this directory (except this README and `TARBALL_SHA256.txt`); their SHA-256 values are in `SHA256SUMS.txt`, which is also a member of the tarball and is computed over the other members.

Code pin: ic041 `2c168d4f98d95296273fcef94b5158216567e765`. Drive-JEPA `548bb8215e3aae18e162a0f12f1ba83b4d3eb57e`, navsim `0a380a9063d7162ec93d0f51e9990ebac585f720`. `--assert-head` matched that pin. `--stream-limit-bytes 6410358417`. Kernel Python was 3.13.16.

Billed stream: **4,153,507,771 B** (no retries): `metric_cache.tar` 3,182,510,080 B, then `nuplan-maps-v1.1.zip` 970,997,691 B, equal to the planned scoring-asset size. Maps SHA-256 `444860429f9a3bcf89a6459d683fa82eb9219aa259d8d9b8cdefdb37f0b56b05` matched the pin in `CHECKSUMS.md`. Checkpoint SHA-256 matched (attached, not streamed): `982960aed9e82900584d20c676ba9a7498add912bed94a3e7fa5f4d22bff6237`.

`phases_done`: `["env","V0","scoring_assets","scorer_preflight","V2"]`.

- env gate: `pass=true`, nuplan-devkit `ce3c323af01c0d7ec5672f7832ef53f9c679aab0`, synthetic Trajectory+PDMSimulator+PDMScorer+StateSE2.
- V0: `pass=true`, 256/256, max abs difference A2=0.0 and A3=0.0 (tolerance 1e-5).
- Scorer preflight: 8 scenes, overall PDMS 95.85171979522678.
- V2 (A0, untrained baseline, all 12,146 navtest scenes): `pass=true`, overall PDMS 89.21657996148328 versus published 89.0, abs difference 0.2165799614832764 (tolerance 1.0). Components: NC=0.9909023546846698, DAC=0.9655030462703771, EP=0.8303237618348042, TTC=0.9601514902025358, C=0.9998353367363741.
- `validity.json`: V0 true, V2 true, `proceed=true`, reason "V0 and V2 passed".

Train/val features loaded (16,293 / 2,000 scenes) immediately before the LoRA device error. The eval set is unchanged (12,146 tokens in 136 logs). Per-run cap unchanged at 6,410,358,417 B. Free single T4; no paid compute. Earlier Job 3 small outputs were not overwritten.

`run_meta.json`: `git.ic041_repo` = `2c168d4f98d95296273fcef94b5158216567e765`. `elapsed_sec` ≈ 1570.55.
