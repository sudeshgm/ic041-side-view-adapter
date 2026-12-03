# Pre-registration addenda

Dated notes after the freeze of `PREREG.md`. This file does not change the frozen text, the method, or the arms.

## 2026-12-01 — Job 2 Step 0 store rule and stream cap

Step 0 item 2 of the navtest extraction job stored the first 32 members of each of CAM_F0, CAM_L0 and CAM_R0 in tar (hash) order. Item 4 matches stored files to metadata `data_path` values of complete F0/L0/R0 frames in pickle (time) order. Those two orders do not coincide, so the third attempt found no complete scenes (`n_scenes_found=0`) even though 32 images of each camera had been stored.

The store rule is now: for each named head archive, load that log's metadata pickle, walk frames in pickle order, and take the first 32 frames whose F0, L0 and R0 `data_path` values are all present. A tar member is stored only if its relpath is in that target set. Scanning continues until every target image is stored, or until the 500 MB head cap, and does not stop at the first CAM_R0. Item 2 pass criteria are otherwise unchanged (32 of each camera as the store target; R0 is not waived; a cap hit after R0 has been seen with fewer than 32 stored of some camera still passes item 2 on the R0-seen / decode / size rule). Item 4 still requires at least six complete F0/L0/R0 frames, and a failure names whether the head cap was hit or the stored members did not match the metadata.

The third attempt billed 1,065,787,129 B (metadata 476,034,809 B + heads 589,752,320 B) and did not start the 32-archive pass (0 of 32 archives read). There is no resume state for that pass. A later run that starts at archive 0 is the first pass, not a restart. The stream cap of this job is 130,131,304,282 B, from a total compute stream budget of 302 GB (302,000,000,000 B) minus locked study bytes 170,802,908,589 B minus the third-attempt bill 1,065,787,129 B. Study identity: 160.8 + 3.72 + 1.076034809 + 1.053366009 + 1.065787129 + 130.131304282 + 4.153507771 = 302.000 GB (302,000,000,000 B).

Heads re-read at Step 0 are billed inside the cap. Fit check: archives 127,882,665,618 + metadata 476,034,809 + worst-case heads 1,000,000,000 = 129,358,700,427 B, under the cap by 772,603,855 B. If the running total would exceed the cap, the job stops and reports.

## 2026-12-01 — Job 2 head-log metadata pickles and stream cap

The fourth navtest extraction attempt streamed the test metadata tarball (476,034,809 B) and kept only the 136 navtest-filter pickles of the 147 logs present in that tarball. Step 0 item 2 then failed on the second named head archive: its first log is in that archive and in the official shard-to-log index, but is not one of the 136 navtest logs, so its metadata pickle was not on disk (`missing_pickle` after 174,080 B). The first named head passed. Item 4 passed on eight complete scenes from that first head (S0–S5 all held). Item 3 recorded 12,146 scenes in 136 logs. The 32-archive pass did not start. The fourth attempt billed 792,809,209 B (metadata 476,034,809 B + heads 316,774,400 B).

Metadata extraction now also keeps the pickles of the Step 0 head logs (the first log of each named head archive, as recorded in the archive plan), even when those logs are not in the navtest filter. Those pickles are metadata only and are used only in Step 0. The eval set is unchanged: 12,146 tokens in 136 logs. Item 3 and the downstream scene list still use only the navtest filter. If a head log's pickle is still missing after extraction, item 2 continues to fail clearly with `missing_pickle`.

The stream cap of this job is 131,338,495,073 B, from a total compute stream budget of 304 GB (304,000,000,000 B) minus locked study bytes through the fourth attempt (172,661,504,927 B). Study identity: 160.8 + 3.72 + 1.076034809 + 1.053366009 + 1.065787129 + 0.792809209 + 131.338495073 + 4.153507771 = 304.000 GB (304,000,000,000 B). Fit check: archives 127,882,665,618 + metadata 476,034,809 + worst-case heads 1,000,000,000 = 129,358,700,427 B, under the cap by 1,979,794,646 B (about 1.98 GB). That margin is larger than the smallest archive (1,629,921,998 B), so one retry fits. If the running total would exceed the cap, the job stops and reports.

## 2026-12-01 — Job 2 v5 completed; Job 3 streams reserved scoring assets

The fifth navtest extraction attempt completed (`evidence/job2_v5/`). All 32 camera archives were verified on the first attempt (127,882,665,618 B). Step 0 items 1–5 passed. N1/N2 and C1/C2/C3 passed. 12,146 of 12,146 navtest scenes in 136 logs were extracted. The billed stream is 129,081,644,427 B (test metadata 476,034,809 B + Step 0 heads 722,944,000 B + archives 127,882,665,618 B), under the job cap of 131,338,495,073 B by 2,256,850,646 B.

The study table now records that measured bill in place of the unused remainder of the job-2 cap. Study identity: 160.8 + 3.72 + 1.076034809 + 1.053366009 + 1.065787129 + 0.792809209 + 129.081644427 + 4.153507771 + 2.256850646 = 304.000 GB (304,000,000,000 B). The 4,153,507,771 B of scoring assets (metric_cache 3,182,510,080 B + maps 970,997,691 B) stay reserved and are streamed in Job 3; they are not added a second time. Job 3's stream cap is 6,410,358,417 B (the reserved scoring assets plus the 2,256,850,646 B remainder). If a retry would exceed the cap, the job stops and reports. The total compute stream budget remains 304 GB. The method, arms, eval set and decision rule are unchanged.

## 2026-12-01 — Job 3 v1 stream bill (budget only)

Job 3's first attempt streamed the reserved scoring assets and stopped before V0. The measured bill is **4,153,507,771 B** (`metric_cache.tar` 3,182,510,080 B, then `nuplan-maps-v1.1.zip` 970,997,691 B). There were no retry bytes: each asset completed on the first attempt, and the running total was 3,182,510,080 B after the cache and 4,153,507,771 B after the maps, equal to the planned scoring-asset size. The SHA-256 of the maps zip, recorded at download, is `444860429f9a3bcf89a6459d683fa82eb9219aa259d8d9b8cdefdb37f0b56b05`.

The study total rises from 304,000,000,000 B by that measured bill: 304,000,000,000 + 4,153,507,771 = **308,153,507,771 B** (308.153507771 GB). The Job 3 per-run stream cap stays **6,410,358,417 B**. The method, arms, metrics, eval set and decision rule are unchanged.

## 2026-12-01 — Job 3 v2 stream bill (budget only)

Job 3's second attempt streamed the reserved scoring assets, loaded 12,146 navtest scenes, and passed V0 (256/256, max abs difference 0.0). It then stopped at official-scorer preflight because the kernel environment did not have nuplan-devkit (`No module named 'nuplan'`). The measured bill is **4,153,507,771 B** (`metric_cache.tar` 3,182,510,080 B, then `nuplan-maps-v1.1.zip` 970,997,691 B). There were no retry bytes: each asset completed on the first attempt, and the running total was 3,182,510,080 B after the cache and 4,153,507,771 B after the maps, equal to the planned scoring-asset size.

The study total rises from 308,153,507,771 B by that measured bill: 308,153,507,771 + 4,153,507,771 = **312,307,015,542 B** (312.307015542 GB). The Job 3 per-run stream cap stays **6,410,358,417 B**. The method, arms, metrics, eval set and decision rule are unchanged.

## 2026-12-01 — Job 3 v3 stream bill (budget only)

Job 3's third attempt streamed the reserved scoring assets, passed the env gate, passed V0 (256/256, max abs difference 0.0), passed official-scorer preflight (8 scenes, PDMS 95.85171979522678), and passed V2 (A0 PDMS 89.21657996148328 versus published 89.0, abs difference 0.2165799614832764, 12,146 of 12,146 scenes). It then stopped during the first learning-rate selection of a trained arm, when LoRA factors allocated on CPU were combined with planner weights on cuda:0. The measured bill is **4,153,507,771 B** (`metric_cache.tar` 3,182,510,080 B, then `nuplan-maps-v1.1.zip` 970,997,691 B). There were no retry bytes: each asset completed on the first attempt, and the running total was 3,182,510,080 B after the cache and 4,153,507,771 B after the maps, equal to the planned scoring-asset size.

The study total rises from 312,307,015,542 B by that measured bill: 312,307,015,542 + 4,153,507,771 = **316,460,523,313 B** (316.460523313 GB). The Job 3 per-run stream cap stays **6,410,358,417 B**. The method, arms, metrics, eval set and decision rule are unchanged.

## 2026-12-02 — Job 3 v5 stream bill (budget only)

Job 3's fifth attempt streamed the reserved scoring assets, passed the env gate and the training smoke, passed V0 (256/256, max abs difference 0.0), passed official-scorer preflight (8 scenes, PDMS 95.85171979522678), and passed V2 (A0 PDMS 89.21657996148328 versus published 89.0, abs difference 0.2165799614832764, 12,146 of 12,146 scenes). Every pre-registered seed of A1–A5 was then trained. Official PDM scoring of the trained arms stopped when the 9 h session budget was exhausted while scoring A1. The measured bill is **4,153,507,771 B** (`metric_cache.tar` 3,182,510,080 B, then `nuplan-maps-v1.1.zip` 970,997,691 B). There were no retry bytes: each asset completed on the first attempt, and the running total was 3,182,510,080 B after the cache and 4,153,507,771 B after the maps, equal to the planned scoring-asset size. The fourth attempt (v4) billed 0 B and did not change the study total.

The study total rises from 316,460,523,313 B by that measured bill: 316,460,523,313 + 4,153,507,771 = **320,614,031,084 B** (320.614031084 GB). The Job 3 per-run stream cap stays **6,410,358,417 B**. The method, arms, metrics, eval set and decision rule are unchanged.

## 2026-12-02 — Job 3 v6 session C stream bill (budget only)

Job 3 session C (cache-prep) streamed the reserved scoring assets, passed the env gate, and packed the compressed metric cache and maps plus their extracts as kernel output (`final=cache_complete`). The measured bill is **4,153,507,771 B** (`metric_cache.tar` 3,182,510,080 B, then `nuplan-maps-v1.1.zip` 970,997,691 B). There were no retry bytes: each asset completed on the first attempt, and the running total was 3,182,510,080 B after the cache and 4,153,507,771 B after the maps, equal to the planned scoring-asset size. The packed `status.json` recorded `streamed_bytes` 0; the measured bill is taken from the orchestrator log (`billed_total=4153507771` after the maps zip), not from that field.

The study total rises from 320,614,031,084 B by that measured bill: 320,614,031,084 + 4,153,507,771 = **324,767,538,855 B** (324.767538855 GB). The Job 3 per-run stream cap stays **6,410,358,417 B**. Later train and score sessions attach this kernel output and bill 0 B if they do not re-stream. The method, arms, metrics, eval set and decision rule are unchanged.

## 2026-12-03 — A5 not trained (compute limits); analysis uses A0–A4

This note is written before any official trained-arm PDMS table exists. Scoring of A0 and of the already-trained A1, A1b, A2 and A3 arms has been started; those scores have not been read and are not used here. No trained-arm result is used in this note.

A5, the planner-only multi-camera upper bound (PREREG.md §4), will not be trained. The remaining compute budget is not sufficient for A5 training (three seeds plus learning-rate selection on a T4, about 1.5–2.9 T4-h after the already-written A1–A4 checkpoints) together with official scoring of the remaining arms. Training of A5 is therefore not continued. Checkpoints already exist for A1, A1b, A2, A3 and A4, and for the untrained baseline A0. Official PDM scoring proceeds for A0–A4. The eval set, official scorer, frozen method, seeds, and the section 10 decision rule are unchanged.

The section 10 KILL / GO / INCONCLUSIVE rule is computed from primary-subset seed means of A2, A1best (the better of A1 and A1b), and A4, and from overall PDMS of A2 and A0. It does not use A5. A5 enters only predicted effect P4 (subset PDMS, A5 − A2 ≥ +0.5; PREREG.md §9), which is not part of the rule. With A5 not trained, P4 is reported as not evaluated, and A5 is reported as not run. Secondary or exploratory comments that would have used A5 are omitted.

A scoring session with `--score-runs S2A4` covers A4 seeds 0–4 only and is restartable in the same way as S2. The CPU merge accepts the union of S1 and S2A4 (A0–A4) and writes `decision.json` under the frozen rule. If A5 score tables are later present they are included and P4 is evaluated; they are not required.
