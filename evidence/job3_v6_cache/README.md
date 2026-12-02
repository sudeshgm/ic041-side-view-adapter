# Job 3 v6 session C (scoring assets packed as kernel output)

Status: `final=cache_complete`, orchestrator exit 0. The env gate passed and the reserved scoring assets were streamed once, then packed (compressed tars plus extracts) under the kernel working directory so later train and score sessions can attach them and bill 0 B.

Tarball `small_outputs.tar.gz` SHA-256: `489bab4a50820f74138dcbe3f6bb2a903222067da6640c504261ae4be42abe13` (1,805 B). The archive members are the files in this directory (except this README and `TARBALL_SHA256.txt`); their SHA-256 values are in `SHA256SUMS.txt`, which is also a member of the tarball and is computed over the other members.

Code pin: ic041 `e0acbfd149053ef4b115be7a0e05252336920235`. `--assert-head` matched that pin. `--session cache`. `--stream-limit-bytes 6410358417`. `--session-seconds 32400` (9 h). Device `cpu`.

`phases_done`: `["env","scoring_assets"]`.

- env gate: `pass=true`, nuplan-devkit `ce3c323af01c0d7ec5672f7832ef53f9c679aab0`.
- Maps SHA-256 `444860429f9a3bcf89a6459d683fa82eb9219aa259d8d9b8cdefdb37f0b56b05` matched the pin in `CHECKSUMS.md`.
- Packed assets (hashes match `CHECKSUMS.md`): `metric_cache.tar` 3,182,510,080 B, SHA-256 `9107c2ce88e62e75c2e5cbdcf5d8417a6ebb4acdc4ff1c4caa850a27239d88d5`; `nuplan-maps-v1.1.zip` 970,997,691 B, SHA-256 `444860429f9a3bcf89a6459d683fa82eb9219aa259d8d9b8cdefdb37f0b56b05`. The extract contains 12,146 `metric_cache.pkl` files (full navtest count). Those files stay on the kernel output and are not in this evidence directory.

Billed stream: **4,153,507,771 B** (no retries), equal to the planned scoring-asset size. The orchestrator log records `streamed metric_cache.tar billed_total=3182510080` and `streamed nuplan-maps-v1.1.zip billed_total=4153507771`. This directory's `status.json` records `streamed_bytes` 0 because the cache-session flush overwrote the running total with the outer counter; the measured bill is the log value, not that 0. The study total rises from 320,614,031,084 B by that measured bill to **324,767,538,855 B**. The per-run cap stays 6,410,358,417 B.

Wall: orchestrator `elapsed_sec` 188.30555 s (3 min 8 s). Session began 08:48:08 IST on 2 Dec 2026, Asia/Calcutta. Free CPU kernel; no paid compute. Earlier Job 3 small outputs were not overwritten. Later sessions attach this kernel output and must not re-stream.

`run_meta.json`: `git.ic041_repo` = `e0acbfd149053ef4b115be7a0e05252336920235`.
