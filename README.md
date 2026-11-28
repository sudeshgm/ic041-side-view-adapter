# IC041: Can pooled side-camera tokens be retrofitted onto a frozen front-camera planner?

**Status: preparation.** `main` holds the launch-preparation documents only. The pre-registration is a draft (`PREREG_DRAFT.md`); it becomes `PREREG.md` on branch `cpu-agent` and is committed (with its git hash recorded) before any real result is computed. Experimental code and results live on `cpu-agent`.

## Question
Drive-JEPA's perception-free planner (V-JEPA ViT-L encoder + 3-layer transformer decoder) reads only the front camera. Does a small **zero-gated residual adapter** that injects **pooled live tokens from the left and right cameras** into that frozen planner recover information that front-only input lacks, in particular on lane-change, merge and turn scenes? "Frozen" means that no released weight is changed. Only the adapter (about 0.5 M parameters) is trained.

## Method in one paragraph
The released encoder (same pooling and projection as the released planner) encodes the left and right camera images. Each camera's 8×16 token grid is pooled to K tokens (K = 8 by default; learned-query attention pooling for the method, plain average pooling as a control). A cross-attention adapter lets the planner's decoder hidden states read these side tokens. Its output is multiplied by a gate initialised at zero and added to the hidden states just before the trajectory head, so at initialisation the model is exactly the released planner.

## Files
- `PREREG_DRAFT.md`: **DRAFT** pre-registration (method, arms, subset rule, decision rules). Not frozen.
- `GATES.md`: novelty, strength and feasibility checks (28 Nov 2026), with sources.
- `PREP_STEPS.md`: ordered run plan and environment pins.
- `DATA.md`: data and weights needed, sizes, licences.
- `LAUNCH_PACKET.md`: one-page summary.
- `gpu_jobs/`: self-contained job specifications for work that needs a GPU.
- `ic041/`, `tools/`, `tests/`: code on branch `cpu-agent`. `ic041/` has the released-planner replica, the adapter, LoRA and multi-camera arms, cached-feature training, scoring/analysis and the streaming extraction logic; `tools/` has the scene-subset, manifest and extraction drivers; `tests/` has the unit tests (run with `pytest tests`).
- `out_meta/`: counts only (no per-scene files). `CHECKSUMS.md`, `requirements-lock.txt`: pinned checksums and environment.
- `evidence/`: search outputs and upstream file snapshots used in `GATES.md` (small text/JSON only).

## Closest prior work
ForeseeDrive (arXiv:2611.14286), DriveZero (arXiv:2609.06055), FROST-Drive (arXiv:2601.03460), DrivoR (arXiv:2601.05083), SV-WAM (arXiv:2609.03602), Drive-JEPA (arXiv:2601.22032). See `PREREG_DRAFT.md` §3.
