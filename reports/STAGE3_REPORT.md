# Stage 3 · When Should Search Return Nothing?

## 1. Retained Stage 2 Architecture & Baseline

Stage 3 builds directly on the submitted Stage 2 regional CLIP pipeline (`cc83b4fefdc575de4ccd4e6ed5aa435cfeeb685b`):
- **Videos**: `V1.mp4`, `V2.mp4`, `V3.mp4` (`1920x1080`), and `V4.mp4` (`1920x1072`), all 60.0 s at 30.0 FPS (1,800 frames each).
- **Indexing**: 2 FPS uniform sampling (`484` parent frames) with dynamic multi-scale regional square crops (`1,452` normalized 512-D embeddings from `openai/clip-vit-base-patch32`, revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`).
- **Scoring**: `combined_score = 0.50 * global_score + 0.50 * best_local_score`.
- **Frozen Stage 2 Baseline on 20 Queries**: All 20 queries (`Q01`–`Q13` + `Q14`–`Q20`) return `FOUND` without rejection (`reports/stage3_baseline_results.json`, `reports/stage3_baseline_contact_sheet.png`).

---

## 2. Visual Ground-Truth Review

All four videos were visually inspected at full resolution (`reports/ground_truth_review.csv`). Crucially, Stage 2 retrieval misses were **not** assumed absent:
- **`Q06`** (camouflage backpack on black bench): **GENUINE_MATCH** — clearly visible on the back-right black bench in `V1`.
- **`Q07`** (small red fire hydrant on grass at parking lot edge): **GENUINE_MATCH** — visible on the far-left grass edge (`x ≈ 135 px`) in `V2`.
- **`Q11`** (person in black jacket, green shoes, high bun bending over bag): **GENUINE_MATCH** — visible beside the snack table in `V4` around `33–37 s`.
- **`Q15`** (small freestanding sign on slim black pole beside pale wall): **GENUINE_MATCH** — visible on the far left of `V1`.
- **`Q17`** (light-colored handbag on black bench beside person in light top): **GENUINE_MATCH** — visible on the middle-right black bench in `V1`.
- **`Q19`** (exchange across snack table by customer in dark sunglasses): **GENUINE_MATCH** — visible in `V4` around `53–59 s`.
- **Negative examples (4)**: `Q14` (**ABSENT**: no cyclist in gym `V3`), `Q16` (**NEAR_MATCH**: white bus in `V2`, not bright yellow school bus), `Q18` (**ABSENT**: no yellow motorcycle helmet in hallway `V4`), `Q20` (**ABSENT**: no red bicycle in waiting room `V1`).

---

## 3. Calibration Subset & Threshold Selection

A balanced 6-query calibration subset was selected prior to held-out evaluation:
- **Positive (3)**: `Q01` (`0.2898`, scene), `Q08` (`0.2564`, regional small object), `Q06` (`0.2277`, small peripheral object).
- **Negative (3)**: `Q14` (`0.2873`, ABSENT), `Q16` (`0.2732`, NEAR_MATCH), `Q20` (`0.2430`, ABSENT).

| Threshold | TP | FP | TN | FN | Precision | Recall | Specificity | F1 | Balanced Acc |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.240` | 2 | 3 | 0 | 1 | 0.400 | 0.667 | 0.000 | 0.500 | 0.333 |
| **`0.245`** | **2** | **2** | **1** | **1** | **0.500** | **0.667** | **0.333** | **0.571** | **0.500** |
| `0.260` | 1 | 2 | 1 | 2 | 0.333 | 0.333 | 0.333 | 0.333 | 0.333 |
| `0.275` | 1 | 1 | 2 | 2 | 0.500 | 0.333 | 0.667 | 0.400 | 0.500 |
| `0.288` | 1 | 0 | 3 | 2 | 1.000 | 0.333 | 1.000 | 0.500 | 0.667 |

`threshold = 0.245` was frozen using the **maximum F1 / recall-preserving criterion** (`F1 = 0.571`, avoiding `0.288` which rejects 2/3 of genuine calibration matches). Note that this small 6-query calibration sample cannot guarantee generalization to unseen query distributions.

---

## 4. Rejection Logic, Held-Out Evaluation & Score Distributions

In `main.py`, `search` accepts `--threshold` (default `0.245`). Queries with `score >= threshold` return the Stage 1/2 `FOUND` object; queries below threshold return `{"id": ..., "status": "NOT_FOUND"}` with no `video_id`, `time_s`, or `score`.

### Held-Out Evaluation (14 Queries: 13 Genuine, 1 Negative)
- **Confusion Matrix**: `TP = 10` (`Q02, Q03, Q04, Q05, Q09, Q10, Q11, Q12, Q13, Q15`), `FP = 1` (`Q18` at `0.3033`), `TN = 0`, `FN = 3` (`Q07` `0.2316`, `Q17` `0.2428`, `Q19` `0.2400`).
- **Metrics**: Precision `0.909`, Recall `0.769`, Specificity `0.000`, F1 `0.833`, Balanced Accuracy `0.385`.

### Full 20-Query Summary (`reports/rejection_confusion_matrix.json`, `reports/stage3_comparison.csv`)
- **Confusion Matrix**: `TP = 12`, `FP = 3` (`Q14, Q16, Q18`), `TN = 1` (`Q20` rejected), `FN = 4` (`Q06, Q07, Q17, Q19` lost).
- **Note on `Q05`**: Submitted `answers.json` and `stage3_improved_results.json` retain `Q05` as `FOUND` (`V2 @ 47.0 s`, `0.293010`) per the Stage 1/2 submission.
- **Positive retrieval vs. rejection**: `Q11` and `Q15` pass the threshold (`FOUND`) yet retrieve wrong-video frames (`V1` and `V4`), illustrating that threshold acceptance does not guarantee correct localization.
- **Score Distribution Overlap**: Genuine matches span **`[0.2277, 0.3043]`**, while negative queries span **`[0.2430, 0.3033]`**. Because CLIP similarity behaves like a bag-of-concepts lexical/scene score, absent queries that name a real scene (`"wooden floor of the gym"` in `Q14`: `0.2873`; `"locker-lined hallway"` in `Q18`: `0.3033`) or a near-match (`"bus driving past parked cars"` in `Q16`: `0.2732`) outscore genuine small-object queries (`Q06`: `0.2277`, `Q07`: `0.2316`). A single global cosine threshold therefore cannot cleanly separate all genuine and absent queries.

---

## 5. Performance, Tests & Limitations

- **Index**: `484` parent frames, `1,452` embeddings, `30,929,449 B` (`29.50 MiB`), indexed in `543.36 s` on CPU.
- **Search**: `104.44 ms` avg warm query latency across 20 queries; threshold check overhead averages `0.0013 ms` per query.
- **Automated Tests**: `python -m unittest discover -s tests -v` ran **6 tests** (Stage 1, Stage 2, and Stage 3 in `tests/test_stage3.py`) — **all 6 passed**. `python tests/check_checkpoint.py` validated `4 videos, 484 parent frames, 1452 vectors and 20 ordered answers`.
- **Future Improvements**: Attribute-aware / compositional verification (e.g., object detectors or VLM cross-encoders on top-K candidates) to reject near-matches (`Q16`) and scene-distractor false positives (`Q14`, `Q18`) without losing small-object queries (`Q06`, `Q07`).
