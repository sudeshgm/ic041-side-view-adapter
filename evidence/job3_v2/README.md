# Job 3 v2 (V0, official PDM preflight, V2, then train arms)

Status: `final=stopped:scorer_preflight`. Planned stop, not a completed run. The metric-cache metadata rewrite of v1 was corrected: 12,146 navtest scenes loaded, and V0 passed (256/256, max abs difference 0.0 on A2 and A3, tolerance 1e-5). The official Drive-JEPA `navsim_v1` PDM scorer then failed to import: `No module named 'nuplan'`. Preflight did not score any scenes.

Tarball `small_outputs.tar.gz` SHA-256: `9aaaed2fa65123fd8a764b2a7287c4a31ffc693d29eb512b5d2eb41879c50208` (4,394 B). The archive members are the files in this directory (except this README and `TARBALL_SHA256.txt`); their SHA-256 values are in `SHA256SUMS.txt`. The tarball itself did not contain a `SHA256SUMS` member.

Code pin: ic041 `fedcb33e626c62b0401b6cd316c25e694c135916`. Drive-JEPA `548bb8215e3aae18e162a0f12f1ba83b4d3eb57e`, navsim `0a380a9063d7162ec93d0f51e9990ebac585f720`. `--assert-head` matched that pin. `--stream-limit-bytes 6410358417`. Kernel Python was 3.13.16.

Billed stream: **4,153,507,771 B** (no retries): `metric_cache.tar` 3,182,510,080 B, then `nuplan-maps-v1.1.zip` 970,997,691 B, equal to the planned scoring-asset size. Maps SHA-256 `444860429f9a3bcf89a6459d683fa82eb9219aa259d8d9b8cdefdb37f0b56b05` matched the pin in `CHECKSUMS.md`. Checkpoint SHA-256 matched (attached, not streamed): `982960aed9e82900584d20c676ba9a7498add912bed94a3e7fa5f4d22bff6237`. Feature mounts resolved to `job2/private` (13 shards) and `job1/private` (19 shards); both manifests checked before the stream.

`phases_done`: `["scoring_assets", "V0"]`. `v0.json`: `pass=true`, `n_scenes=256`, `expected=256`, `max_abs_diff_a2=0.0`, `max_abs_diff_a3=0.0`. `scorer_preflight.json`: `pass=false`, reason records the missing `nuplan` module (nuplan-devkit was not installed in the kernel environment). The eval set is unchanged (12,146 tokens in 136 logs). Per-run cap unchanged at 6,410,358,417 B. Free single T4; no paid compute. v1 small outputs were not overwritten.

`run_meta.json`: `git.ic041_repo` = `fedcb33e626c62b0401b6cd316c25e694c135916`.
