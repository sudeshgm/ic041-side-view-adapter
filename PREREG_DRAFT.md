# IC041 pre-registration: **DRAFT, NOT FROZEN**
Draft of 28 Nov 2026. It is frozen only by committing it as `PREREG.md` on branch `cpu-agent` and recording that commit hash in `PREREG.githash`, before any real result (any PDMS/EPDMS of any trained arm on navtest, or any seed-level metric) is computed. Items marked **[VERIFY]** are implementation facts that the first feature-extraction job checks. If a check fails, the draft is revised before freezing.

## 1. Question and claim under test
Front-only planners such as Drive-JEPA ignore the side cameras. Claim: a small zero-gated residual adapter that injects **pooled live tokens from the left and right cameras** into the **frozen** Drive-JEPA perception-free planner improves NAVSIM scores on scenes whose outcome depends on the sides (lane change, merge, turn), beyond what extra fine-tuning of the planner without side views gives, and the gain depends on the content of the side images.

## 2. Method (ZG-PSA: zero-gated pooled side-view adapter)
Base model P = the released checkpoint `drive_jepa_perception_free_agent_vitl.ckpt` (SHA-256 in `DATA.md`): V-JEPA ViT-L encoder E, 2×2 average pooling, linear projection `image_fc` (1024→256), status encoding, `torch.nn.Transformer` with 3 encoder and 3 decoder layers (d = 256, 8 heads, feed-forward 1024, no dropout), 8 learnable pose queries, trajectory head (256→1024→3). The encoder inside the released checkpoint is the one fine-tuned during planner training (the checkpoint holds 292 encoder tensors). Key names and shapes of the replica planner and of the ViT-L were checked against the checkpoint header (`tests/test_released_ckpt_layout.py`). Inputs are the front frames at t and t−1 at 512×256 (crop rows 28:-28). E sees the two frames as a 2-frame clip and returns a 16×32 token grid, pooled to 8×16 = 128 tokens, plus 1 status token (129 keys).

All released weights are frozen in every method arm except where an arm says otherwise (LoRA arms, upper bound).

For each side camera v ∈ {L0, R0}:
1. Crop rows 28:-28 (full width), resize to 512×256, and encode the frames t and t−1 with the same E, pooling and `image_fc` as the front view. This gives S_v ∈ R^{128×256}. **[VERIFY] side crops.** *Resolved so far (28 Nov 2026, CPU, no weights):* the encoder is built with RoPE and non-square support (`use_rope=True`, `handle_nonsquare_inputs=True`), and the pinned constructor maps a 2-frame 256×512 clip to 512 tokens × 1024 (`tests/test_encoder_builds.py`); side crops are resized to the same 256×512, so shapes are identical to the front view. Source: Drive-JEPA code at 548bb82, `vjepa2/src/models/vision_transformer.py`. *Still open:* the token statistics of side crops from the released (front-fine-tuned) encoder, which need the encoder weights and a GPU (job 1, Step 0 item 4). **Criteria, fixed before any real side token is seen** (`ic041/stepchecks.py`, evaluated by `tools/step0_checks.py` on 8 real scenes of F0, L0 and R0): S1 every token finite; S2 for each side view the median over the 256 channels of SD_side / SD_front lies in [0.1, 10]; S3 at least 90% of channels have that ratio in [0.1, 10]; S4 mean over scenes of cos(mean token of L0, mean token of R0) < 0.99; S5 the scene-to-scene SD of the per-scene mean token (median over channels) exceeds 1e-3 times the median per-channel token SD. This item is resolved iff S1–S5 all hold on ≥ 6 scenes; otherwise the side-view design is revised before freezing.
2. Pool S_v to K tokens. **Method:** K learned queries cross-attend over S_v (1 head layer, d = 256). **Control (arm A3):** fixed average pooling of the 8×16 grid into a 2×4 grid of 4×4 cells (K = 8). Default K = 8; K ∈ {1, 4, 16} are secondary ablations.
3. Add a learned view embedding (L/R) and a learned position embedding. The adapter memory is M ∈ R^{2K×256}.
4. Let H ∈ R^{8×256} be the decoder output of P (before the trajectory head). Adapter: ΔH = MLP(CrossAttn(LN(H), M)) with a residual MLP of width 512. Output H' = H + g ⊙ ΔH, where g ∈ R^{256} is a **gate initialised at zero**. The trajectory head of P maps H' to the trajectory.
At initialisation g = 0, so the output equals P's output exactly (identity test, §8). Nothing else is trained.

Loss follows the released code: length-normalised L1 on 8 waypoints (α = 5.0, `l1_length_normalized_loss`, Drive-JEPA `drive_jepa_agent.py`). The paper text says MSE; the released code and training script use this L1, which is what is used here. Optimiser: AdamW (weight decay 0) with a cosine schedule and bf16 autocast, batch 128 on cached features. (The released script uses plain Adam at 1e-4, 40 epochs, batch 32, no schedule, with the encoder trained at a lower rate; none of that applies to frozen cached features.) Because the gate and the adapter output are both zero-initialised, the adapter weights receive no gradient at the first step and the gate must leave zero first; the learning-rate grid therefore also includes a gate learning-rate multiplier g_lr ∈ {1, 10} (applied to the gate of A2, A3, A4 only and chosen on validation L1 like the other hyper-parameters). Trainable parameters, counted by the code: A2/A4 662–668k (K = 8: 664,064; K = 1/4/16: 660,480 / 662,016 / 668,160), A3 529,920, A5 5,895,427 (transformer, head, keyval embeddings); LoRA rank r₁ = 21 gives 661,311 (A1) and 4r₁ = 84 gives 2,645,244 (A1b).

## 3. How this differs from prior work (to be kept up to date)
| Paper | What it does | Difference from this study |
|---|---|---|
| **ForeseeDrive**, arXiv:2611.14286 v1 (10 Nov 2026) | Keeps a pretrained NAVSIM generator frozen and trains a bias-free **zero-token-gated residual adapter** that injects **predicted future tokens** (from a learned predictor, with privileged future supervision at train time). Reports +0.12 PDM in its controlled NAVSIM diagnostic. | Same adapter template (frozen planner, zero-initialised residual, aligned/shuffled/zero controls). Different input: here the tokens are **live observations from additional cameras that the planner never saw**, not predicted future content. Different purpose: **retrofitting surround views** to a front-only planner. No predictor or privileged supervision. The shuffled-view control mirrors its shuffled-token control. |
| **DriveZero**, arXiv:2609.06055 v1 (5 Sep 2026) | Camera-only planner distilled from an RL teacher. Takes CAM_F0/B0/L0/R0 from the start, compresses each camera to 16 registers (DrivoR-style), frozen backbone plus rank-32 LoRA, **trains the planner**. | Multi-camera input is part of the original training; there is no frozen planner, no gate, no retrofit and no front-only baseline. |
| **FROST-Drive**, arXiv:2601.03460 v1 (6 Jan 2026) | Frozen VLM **vision encoder**, BLIP-2-style query adapter fusing 5 cameras, trained transformer planner and GRU decoder; Waymo E2E. | Freezes the encoder, not the planner. All views are fused from the start and the planner is trained. A different benchmark. |
| **DrivoR**, arXiv:2601.05083 v2 | 16 registers per camera, trained jointly. | Source of the per-camera pooling idea; planner trained, not retrofitted. |
| **SV-WAM**, arXiv:2609.03602 v3 | Controlled C×1/C×3/C×6 on NAVSIMv2: 89.3 / 90.5 / 91.0 EPDMS for a model **trained** with those views. | Gives the headroom: front → three cameras is +1.2 EPDMS. Our retrofit cannot be expected to exceed it overall, so the primary metric is on a subset. |
| **Drive-JEPA**, arXiv:2601.22032 v2 | The base planner; front camera only, 89.0 PDMS (perception-free, NAVSIM v1). | Base model. |
| R2R, arXiv:2611.31814 | Adapts released models to new camera rigs (geometry, frozen perception weights). | Handles a changed rig, not extra views for a front-only planner. |
No paper found by 28 Nov 2026 adds live side-camera tokens to a frozen front-only planner (`GATES.md`).

## 4. Arms
All arms start from the same released weights, use the same training samples, step budget, batch size and optimiser family, and the same seeds where applicable. Hyper-parameters (learning rate from {3e-4, 1e-3, 3e-3}, epochs) are chosen per arm on the validation set (§5) by L1 loss only; **never on navtest**.

| Arm | Trained part | Inputs | Purpose |
|---|---|---|---|
| A0 | none | front | the released planner; reference and identity check |
| A1 | LoRA on all linear layers of the transformer and trajectory head, rank r₁ chosen so trainable parameters match A2 within ±10% | front | **planner LoRA with no side views**: any gain from extra fine-tuning on this training subset |
| A1b | same, rank 4×r₁ | front | stronger LoRA; the better of A1 and A1b on the primary metric is "A1best" |
| A2 | adapter (method) | front + L + R (live) | **the method** |
| A3 | adapter with fixed **average pooling** (K = 8), same cross-attention | front + L + R | tests whether learned pooling matters / pooled average suffices |
| A4 | adapter as A2 | front + **shuffled** L + R | **shuffled-view control**: side tokens of sample i replaced by those of a different sample j from a different log with the same driving command; fixed permutation per seed; applied in training and evaluation |
| A5 | transformer + trajectory head + keyval embeddings (extended to 129 + 256 positions) retrained from released weights on frozen multi-camera features | front + full L + R tokens | **planner-only multi-camera upper bound** (encoder, pooling and `image_fc` frozen) |
| A6 (optional, NOT RUN under this draft) | full model retrained with the released `front_only=false` stitched 1024×256 input, encoder unfrozen | L0+F0+R0 stitched | faithful multi-camera retrain. Listed for completeness only. Running it needs its own written decision and a dated addendum. |
Diagnostic, no training: A2 evaluated with shuffled side tokens at test time only (A2-shufeval).
Seeds (adapter initialisation, data order, shuffle permutation): **0–4 for A1, A2, A4; 0–2 for A1b, A3, A5.** Seed SD is the sample SD (n−1) over seeds.

## 5. Data
- **Training subset:** from the navtrain scenes (NAVSIM `navtrain` scene filter at the pinned devkit commit) whose logs are found in both archives of the archive pairs processed (Hugging Face layout, pairs n = 1, 2, … in ascending order until at least 22,000 complete candidate scenes exist; a scene is complete if the t and t−1 frames of F0, L0 and R0 are all found). **[VERIFY pairing]** the extraction job reports, for each pair, the logs seen in `current_n`, in `history_n` and in both; the draft assumes they coincide, as implied by NAVSIM's download scripts (`current_split_n` and `history_split_n` are extracted into one tree). **Criteria, fixed beforehand** (`ic041/stepchecks.py::pairing_report`; evaluated for each pair processed, and only on archives verified complete: curl exit code 0, byte count equal to the server's size, SHA-256 equal to the published checksum when one is given): P1 at least 90% of the logs seen in `current_n` are also seen in `history_n`; P2 the number of complete scenes is at least half of the navtrain-filter scenes in the logs seen in both. Resolved iff P1 and P2 hold for every pair processed; on failure the job stops after that pair and the pairing is revisited before freezing. Sort tokens by SHA-256(token + "ic041"). Logs with SHA-256(log name) mod 10 ≠ 0 supply training tokens: first 20,000 of the sorted list (all, if fewer). Logs with SHA-256(log name) mod 10 = 0 supply up to 2,000 validation tokens. Counts and the token list are recorded in a manifest.
- **Test set:** the full NAVSIM v1 `navtest` split with its released metric cache. No navtest sample is used for training or model selection.
- The released planner saw all of navtrain during its own training. This is part of the baseline and is handled in §7.

## 6. Primary metric and subset (rule fixed now, from metadata only)
For every navtest scene, from the ground-truth ego trajectory over the next 4 s (the 8th future pose, in the current ego frame): heading change ψ, lateral offset y, longitudinal offset x.
- **TURN:** |ψ| ≥ 30°.
- **LANE-CHANGE/MERGE (LCM):** |ψ| < 5° and |y| ≥ 2.0 m and x ≥ 15 m. Merges and lane changes cannot be told apart without map layers, so they form one kinematic class. A constant-curvature curve with |y| ≥ 2 m at x ≈ 40 m has |ψ| above 5°, so ordinary gentle curves are excluded.
- **Primary subset = TURN ∪ LCM.** TURN and LCM are also reported separately. The subset is chosen from ground truth (an oracle label), as is usual for scenario-stratified NAVSIM analyses. It is a property of the scene, not of any model output.
- Thresholds may be changed only before freezing, and only after looking at the scene counts of navtest metadata (no model output). The frozen file records the thresholds and counts. If the primary subset has fewer than 400 scenes, results are still reported and flagged under-powered; thresholds are not relaxed after the freeze.
- **Counts from navtest metadata (28 Nov 2026; `out_meta/navtest_subset_counts.json`, `tools/build_navtest_labels.py`; no model output used):** 12,146 scenes in 136 logs and 4 map locations (all tokens of the navtest filter found). With the thresholds above: TURN 2,418, LCM 150, primary subset 2,568 (≥ 400). Driving command in the primary subset: left 1,514, straight 205, right 849. LCM alone has 150 scenes and is **under-powered** (flagged now); the primary subset is 94% TURN, so its PDMS mostly measures turn scenes. The thresholds are left unchanged. Sensitivity (counts only, in the JSON): LCM is 412 at |y| ≥ 1.5 m, 57 at |y| ≥ 2.5 m, 469 at |ψ| < 8°, 44 at |ψ| < 3°; TURN is 3,154 / 2,777 / 1,517 at |ψ| ≥ 20° / 25° / 45°.
- **Primary metric:** PDMS (NAVSIM v1 PDM score, 0–100) on the primary subset. Reported with NC, DAC, EP, TTC, C components.
- **Overall metric:** PDMS on all of navtest. EPDMS (NAVSIM v2) is secondary and computed only if the v2 scorer and metric cache can be applied to stored trajectories; no v2 perception-free checkpoint exists, so A0's EPDMS is computed by us, not taken from a paper.

## 7. Road-overlap confound (NAVSIM train/test locations overlap)
arXiv:2611.33878 reports that about 95% of NAVSIM test samples lie within 10 m of a training sample, and that turn scores track memorised road geometry. Gains on the primary subset could therefore reflect memorisation of road layout rather than side-view information. Handling:
1. Controls A1/A1b (front-only fine-tuning on the same data) and A4 (shuffled views) absorb memorisation that does not need live side content: a gain over both is not explained by training on the same roads alone.
2. **Pre-registered stratification:** for each primary-subset scene, compute the distance from its start ego pose to the nearest ego pose in the training subset (same map, global coordinates). Report the primary metric and all arm differences for **near (< 10 m)** and **far (≥ 10 m)** strata, with seed SD.
3. **Secondary, if the training subset spans ≥ 2 map locations:** evaluate on navtest scenes from a map location absent from the adapter's training subset (location-held-out adapter evaluation).
4. **Limitation (will be stated in any write-up):** the frozen planner and encoder were trained on all of navtrain, including the test-overlapping locations. A location-disjoint training of the base model is outside this study.
Reading rule: if the A2 − A1best gain is ≥ 2× SD overall in the subset but < 1× SD in the far stratum, the verdict text must say the gain is not shown to survive away from training roads.

## 8. Validity checks (run before any arm is scored; failure means INVALID, not KILL)
- V0 **identity:** A2 and A3 with g = 0 reproduce A0's trajectories (max abs difference < 1e-5 in fp32) on 256 random scenes. Checks the gate.
- V1 **cache fidelity:** trajectories from cached front tokens match the released end-to-end agent path (NAVSIM `eval_drive_jepa_perception_free.sh` code path) within 1e-2 m on 64 scenes.
- V2 **reproduction:** A0's PDMS on full navtest is within 1.0 of the published 89.0 (Drive-JEPA, arXiv:2601.22032 v2, Tables 1 and 2: perception-free ViT-L, 89.0 PDMS).
- V3 **side-token sanity:** side tokens satisfy S1–S5 above (finite; per-channel SD within a factor 10 of the front tokens'; L0 and R0 differ, cosine similarity of the token means < 0.99; scene-to-scene variation present), on the real encoder, first on the 8 Step 0 scenes (`step0_stats.json`) and again on the first 2,000 training scenes (`c2.json`).

## 9. Predicted effects (numbers, before data)
Overall PDMS refers to all of navtest. Subset PDMS refers to the primary subset.
- P1: overall PDMS, A2 − A1best ∈ [0.0, +0.8] (central +0.3).
- P2: subset PDMS, A2 − A1best ∈ [+0.3, +2.5] (central +1.0).
- P3: subset PDMS, A2 − A4 ≥ +0.5.
- P4: subset PDMS, A5 − A2 ≥ +0.5 (the retrained planner uses side information at least as well).
- P5: |A3 − A2| ≤ 0.5 on the subset (average pooling suffices).
- P6: far-stratum gain ≥ 50% of near-stratum gain.
- Prior probability that the pre-registered rule returns GO: about 35%.

## 10. Decision rules (computed on the primary subset PDMS; seed means m and sample SDs s)
- G = m(A2) − m(A1best); s* = max(s(A2), s(A1best)).
- **KILL:** G < 2·s*. This also covers "planner LoRA alone matches the adapter" (m(A1best) ≥ m(A2) − 2·s*).
- **GO:** not KILL, **and** m(A2) − m(A4) ≥ 2·max(s(A2), s(A4)) (the gain depends on the live side content), **and** overall PDMS m(A2) ≥ m(A0) − 0.5 (no overall regression).
- **INCONCLUSIVE:** not KILL, but the attribution condition or the no-regression condition fails, or a validity check cannot be completed. INCONCLUSIVE is not a kill. At most one re-application with a documented change (for example K ∈ {4, 16} or the memory-side variant) is allowed and must be pre-announced in a dated addendum.
- A KILL on this rule is reported as a KILL, even if secondary analyses look favourable.
- Scene-level paired bootstrap 95% CIs (10,000 resamples, seeds averaged) are reported for G but do not enter the rule.

## 11. Exploratory (not part of the rule)
Memory-side variant (gated residual added to the front keys), K ablation, TURN-only vs LCM-only, a "decisive agent at the side" split using the base model's PDM sub-score failures, EPDMS, A3 vs A2.

## 12. Compute and reproducibility
Feature extraction and training run on a single T4 GPU (fp16/bf16). All trained arms use cached frozen features (per-view 128×256 fp16 tokens after the frozen `image_fc`), so adapter training is minutes to under an hour per run. Environments are pinned in `requirements-lock.txt`, and checkpoint and data checksums are in `CHECKSUMS.md` and the manifests.
