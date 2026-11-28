# Run plan and environment pins

## Environment
- Drive-JEPA at `548bb8215e3aae18e162a0f12f1ba83b4d3eb57e`, NAVSIM devkit at `0a380a9063d7162ec93d0f51e9990ebac585f720`. The released environment is Python 3.9, torch 2.1.0 (cu121). Where the compute image ships Python 3.11 or newer, apply the class-property fix noted in `gpu_jobs/extract_features_train.md` (NAVSIM's index enums use chained `@classmethod @property`, removed in Python 3.13).
- Packages are pinned in `requirements-lock.txt`; source commits and checksums are in `CHECKSUMS.md`. The extraction job needs only the pinned V-JEPA sub-package of Drive-JEPA (plus `timm`, `einops`), not NAVSIM or nuPlan. Compute: a free notebook GPU (T4) with data streamed rather than stored.

## Order of work
1. **Metadata-only (CPU):** navtest primary-subset labels and counts (§6): **done**, counts in `out_meta/navtest_subset_counts.json` (`tools/build_navtest_labels.py`). Training/validation manifest (§5): tool written and tested (`tools/build_train_manifest.py`); it needs the 7.05 GB trainval metadata, which job 1 streams. **Commit counts only, no model outputs.**
2. **Job 1 (`gpu_jobs/extract_features_train.md`, a Kaggle notebook recipe run through `tools/run_job1.py`):** Step 0 checks (encoder construction, archive layout, metadata, side-crop token statistics S1–S5, preprocessing identity), then one pass over the archives of four fixed log windows (frames matched across archives) with the matching criteria P1–P2, manifests and checks C1–C3. Run 2 settled the side-crop [VERIFY] by criteria fixed in advance and showed that `current_n` / `history_n` are not log-aligned; the revised job measures matching on the windows.
3. **Validity checks V0–V3** on a small sample.
4. **Freeze:** commit `PREREG_DRAFT.md` (with all [VERIFY] items resolved and the subset thresholds and counts recorded) as `PREREG.md` on `cpu-agent`; write its commit hash to `PREREG.githash`.
5. **Job 2 (to be written):** navtest feature extraction, A0 trajectories.
6. **Training arms** (A1, A1b, A2, A3, A4, A5) on cached features; **scoring** on navtest; analysis exactly as in `PREREG.md`.
7. Report the verdict by the pre-registered rule (GO / KILL / INCONCLUSIVE). A KILL gets a failure report in the repository.

## Hygiene
- No raw OpenScene images or per-scene features are committed. Only aggregate scores, checksums and manifests are.
- Large intermediate files go to the compute environment's private storage, not to this repository.
