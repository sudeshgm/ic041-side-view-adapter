# Pre-registration addenda

Dated notes after the freeze of `PREREG.md`. This file does not change the frozen text, the method, or the arms.

## 2026-12-01 — Job 2 Step 0 store rule and stream cap

Step 0 item 2 of the navtest extraction job stored the first 32 members of each of CAM_F0, CAM_L0 and CAM_R0 in tar (hash) order. Item 4 matches stored files to metadata `data_path` values of complete F0/L0/R0 frames in pickle (time) order. Those two orders do not coincide, so the third attempt found no complete scenes (`n_scenes_found=0`) even though 32 images of each camera had been stored.

The store rule is now: for each named head archive, load that log's metadata pickle, walk frames in pickle order, and take the first 32 frames whose F0, L0 and R0 `data_path` values are all present. A tar member is stored only if its relpath is in that target set. Scanning continues until every target image is stored, or until the 500 MB head cap, and does not stop at the first CAM_R0. Item 2 pass criteria are otherwise unchanged (32 of each camera as the store target; R0 is not waived; a cap hit after R0 has been seen with fewer than 32 stored of some camera still passes item 2 on the R0-seen / decode / size rule). Item 4 still requires at least six complete F0/L0/R0 frames, and a failure names whether the head cap was hit or the stored members did not match the metadata.

The third attempt billed 1,065,787,129 B (metadata 476,034,809 B + heads 589,752,320 B) and did not start the 32-archive pass (0 of 32 archives read). There is no resume state for that pass. A later run that starts at archive 0 is the first pass, not a restart. The stream cap of this job is 130,131,304,282 B, from a total compute stream budget of 302 GB (302,000,000,000 B) minus locked study bytes 170,802,908,589 B minus the third-attempt bill 1,065,787,129 B. Study identity: 160.8 + 3.72 + 1.076034809 + 1.053366009 + 1.065787129 + 130.131304282 + 4.153507771 = 302.000 GB (302,000,000,000 B).

Heads re-read at Step 0 are billed inside the cap. Fit check: archives 127,882,665,618 + metadata 476,034,809 + worst-case heads 1,000,000,000 = 129,358,700,427 B, under the cap by 772,603,855 B. If the running total would exceed the cap, the job stops and reports.
