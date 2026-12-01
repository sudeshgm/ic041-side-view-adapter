# Job 3 v1 (V0, official PDM preflight, V2, then train arms)

Status: `final=running` at the last written `status.json`. The run streamed the reserved scoring assets and then exited with an uncaught error while rewriting metric-cache metadata, so `stop()` did not run and no `small_outputs.tar.gz` was packed. These files are the small outputs left under the work directory.

Code pin: ic041 `b821e91a988180a72f8d689fb6181be663c95f03`. Drive-JEPA `548bb8215e3aae18e162a0f12f1ba83b4d3eb57e`, navsim `0a380a9063d7162ec93d0f51e9990ebac585f720`. `--assert-head` matched that pin. `--stream-limit-bytes 6410358417`.

Billed stream: **4,153,507,771 B** (no retries): `metric_cache.tar` 3,182,510,080 B, then `nuplan-maps-v1.1.zip` 970,997,691 B. The maps SHA-256 recorded at download is `444860429f9a3bcf89a6459d683fa82eb9219aa259d8d9b8cdefdb37f0b56b05` and matches the pin in `CHECKSUMS.md`. Checkpoint SHA-256 matched `CHECKSUMS.md` (attached, not streamed): `982960aed9e82900584d20c676ba9a7498add912bed94a3e7fa5f4d22bff6237`.

V0 did not run. The metric-cache metadata rewrite assumed `cache_root/<token>/metric_cache.pkl`; the archive layout is `<log>/<scenario_type>/<token>/metric_cache.pkl` (scenario_type is often `unknown`). The official `MetricCacheLoader` takes the token as `path.split("/")[-2]`. That path assumption was the stop; it is recorded here and was corrected for later runs. The eval set is unchanged (12,146 tokens in 136 logs). Per-run cap unchanged at 6,410,358,417 B. Free single T4; no paid compute.

`phases_done` is empty in the last `status.json`. `run_meta.json` records `git.ic041_repo` = `b821e91a988180a72f8d689fb6181be663c95f03`.
