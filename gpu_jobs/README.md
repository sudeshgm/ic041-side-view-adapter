# GPU jobs for IC041

Each job is a self-contained specification: inputs, pinned versions, steps, stop conditions and the small outputs that must come back. Jobs are sized for a single T4 GPU. If a job does not fit the limits of the environment it runs in, it stops after writing partial outputs and reports.

| Spec | What | Est. T4 time (estimate) |
|---|---|---|
| `extract_features_train.md` | Job 1: Step 0 checks, then frozen-encoder token features (front, left, right) for the 20k-scene training subset and the 2k validation subset, in one pass over the 29 archives that hold four fixed log windows (frames matched across archives; continues after the last verified archive within a session). Self-contained free-Kaggle notebook recipe with one entry point, `tools/run_job1.py` | ≈ 3–4 T4-h wall time; stream-limited (≈ 150 GB of archives, ≈ 161 GB in total; limit 240 GB) |
| `extract_features_navtest.md` | Job 2: Step 0 checks on navtest, then frozen-encoder token features (front, left, right) for all 12,146 navtest scenes, in one pass over the 32 camera archives. Self-contained free-Kaggle notebook recipe, `tools/run_job2.py`. Feature shards stay in the private notebook output. | ≈ 1.5–2.5 T4-h wall time; stream-limited (127.88 GB of archives; v5 completed: billed 129,081,644,427 B, 2,256,850,646 B under the 131,338,495,073 B cap; checkpoint attached, not streamed; after the measured bill, 160.8 + 3.72 + 1.076034809 + 1.053366009 + 1.065787129 + 0.792809209 + 129.081644427 + 4.153507771 + 2.256850646 = 304.000) |
| `job3_train_arms.md` | Job 3: V0 then V2 on attached v5 navtest features and streamed scoring assets; if both pass, train and score A1–A5 (A6 excluded). `tools/run_job3.py`. Per-scene features stay private. | ≈ 2–5 T4-h; stream cap 6,410,358,417 B (scoring 4,153,507,771 + 2,256,850,646 remainder under 304.000 GB) |

Pre-registration: `PREREG.md` (frozen; commit hash in `PREREG.githash`).

## Rules for all jobs
- Raw OpenScene images and per-scene features are licence-restricted (non-commercial). Keep them in private storage of the compute environment and **never commit them**. Only manifests, checksums, logs and aggregate scores come back.
- Per-scene features stay in the notebook's private output; only the small files named in each spec (stats JSON, counts, checksums, logs) are copied back. Record every package version, every checkpoint SHA-256 and the exact commit of each cloned repository in `out/run_meta.json`.
- Every download uses `--http1.1 --connect-timeout 30 --retry … --retry-all-errors` and is verified (exit code, byte count against the server's size, published SHA-256) before it is used, and the whole driver runs under a wall-clock `timeout`. Write partial outputs and `out/status.txt` incrementally so that a cancelled session keeps finished shards.
