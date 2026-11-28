# IC041 launch packet (one page)
**Idea:** retrofit live pooled left/right camera tokens onto the frozen front-only Drive-JEPA planner with a zero-gated residual adapter (about 0.5 M trainable parameters), and test whether it helps on lane-change, merge and turn scenes.
**Why it could fail (and why we test it cheaply):** extra cameras are worth only about +1.2 EPDMS overall in a model trained with them, and a gated adapter on a frozen NAVSIM planner gave +0.12 PDM in the closest prior work. The experiment is cheap because everything after feature extraction runs on cached tokens.
**Pre-registered arms:** frozen planner; planner LoRA with no side views (two ranks); the adapter; average-pooled side tokens; shuffled-view control; planner-only multi-camera reference (frozen encoder). A faithful full retrain is listed as optional and is not run.
**Primary metric:** PDMS on a navtest subset of turn and lane-change/merge scenes defined from ground-truth kinematics (rule fixed in advance), plus overall PDMS; at least 3 seeds (5 for the key arms).
**KILL:** adapter gain over the best planner-LoRA arm < 2× seed SD (this includes "LoRA alone matches"). **GO** additionally needs a gain over the shuffled-view control of ≥ 2× SD and no overall regression.
**Known confound:** NAVSIM train and test roads overlap heavily (arXiv:2611.33878). Handled by LoRA and shuffled controls, a near/far-from-training-roads stratification, and a stated limitation.
**Data movement:** about 227 GB streamed once; only per-view token features (≈ 6 GB) and small result files are kept.
**Status:** draft pre-registration (not frozen; two [VERIFY] items open), job 1 specification revised (`gpu_jobs/extract_features_train.md`), CPU-side code and unit tests on branch `cpu-agent`; no GPU job has run.
