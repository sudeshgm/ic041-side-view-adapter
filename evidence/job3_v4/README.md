# Job 3 v4 (training smoke on CUDA)

Status: `final=stopped:smoke`. The env gate passed. Training smoke then stopped before any stream, during the first learning-rate selection of a trained arm. After the model was moved with `.to(device)`, `assert_on_device` compared each parameter's `p.device` (`cuda:0`) against the job device string `"cuda"`. `torch.device("cuda")` is not equal to `torch.device("cuda:0")`, even when both name the same GPU. No V0, scorer preflight, or V2 was reached. No trained-arm metric was written.

Tarball `small_outputs.tar.gz` SHA-256: `b87ef205c71c8fcd549a4dde24afda3fc0e8297cae3c22e799a93bb5f0ef1e27` (2,253 B). The archive members are the files in this directory (except this README and `TARBALL_SHA256.txt`); their SHA-256 values are in `SHA256SUMS.txt`, which is also a member of the tarball and is computed over the other members.

Code pin: ic041 `d2325e7060cd5aa55b361073adb012d37ee8879a`. Drive-JEPA `548bb8215e3aae18e162a0f12f1ba83b4d3eb57e`, navsim `0a380a9063d7162ec93d0f51e9990ebac585f720`. `--assert-head` matched that pin. `--stream-limit-bytes 6410358417`.

Billed stream: **0 B** (no retries). Checkpoint SHA-256 matched (attached, not streamed): `982960aed9e82900584d20c676ba9a7498add912bed94a3e7fa5f4d22bff6237`.

`phases_done`: `["env"]`.

- env gate: `pass=true`, nuplan-devkit `ce3c323af01c0d7ec5672f7832ef53f9c679aab0`, synthetic Trajectory+PDMSimulator+PDMScorer+StateSE2.
- training smoke: `pass=false`, reason "parameter core._status_encoding.weight is on cuda:0, expected cuda".

The eval set is unchanged (12,146 tokens in 136 logs). Per-run cap unchanged at 6,410,358,417 B. Study total unchanged (0 B billed). Free single T4; no paid compute. Earlier Job 3 small outputs were not overwritten.

`run_meta.json`: `git.ic041_repo` = `d2325e7060cd5aa55b361073adb012d37ee8879a`. `elapsed_sec` ≈ 73.82.
