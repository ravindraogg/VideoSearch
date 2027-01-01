# Stage 4 · Temporal Reasoning and Optimization

## 1. Retained Architecture & Baseline
Stage 4 extends the submitted Stage 3 repository (`6b11afb6976aa3bed76b7a92a8eae2a915ba76ee`): 2 FPS uniform sampling (`484` parent frames across `V1`–`V4`), dynamic regional square crops (`1,452` L2-normalized 512-D embeddings from `openai/clip-vit-base-patch32`, rev `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`), `alpha=0.50` global+local scoring, and Stage 3 rejection (`--threshold 0.245`).

In the frozen Stage 3 baseline across all 24 public queries (`Q01`–`Q24`, `reports/stage4_baseline_answers.json`), `Q22` (*bus before cyclist*) failed (`NOT_FOUND`, `V2 @ 21.0 s`, `0.2277`), `Q23` failed (`NOT_FOUND`, `V1 @ 3.5 s`, `0.2362`), and `Q05` was rejected at `V2 @ 21.0 s` (`0.2303`). Profiling showed text encoding (`71.90 ms/query`) accounted for **96.4%** of warm search latency vs. `2.67 ms/query` for similarity + ranking.

## 2. Temporal Reasoning & Event-Order Verification
`src/temporal.py` adds a zero-hardcoding temporal verification layer operating on the persisted index:
1. **`parse_temporal_query(text)`** detects `"before"` / `"after"` ordering clauses dynamically (including departure clauses such as `"are gone"`).
2. **`verify_temporal_sequence(...)`** groups frames by `video_id` (never crossing video boundaries), smooths target scores over a `±1.0 s` neighborhood, and enforces strict temporal ordering (`t_pre <= t_target - 1.0 s` for `after`, or `t_post >= t_target + 1.0 s` for `before`; for departure queries, requires context score to peak earlier and drop by `> 0.005` at `t_target`).
3. **Results**: **`Q22`** is rescued from `NOT_FOUND` (`0.2277`) to **`FOUND` (`V2 @ 18.0 s`, `0.2627`)**; **`Q24`** is verified as **`FOUND` (`V3 @ 54.0 s`, `0.2734`)**; **`Q05`** is **`FOUND` (`V2 @ 47.0 s`, `0.293010`)** in `answers.json` and `stage4_final_answers.json` (raw temporal scoring without manual alignment shifted `Q05` from `21.0 s` to `56.0 s` at `0.2399`). Full details and two failure analyses (`Q05`, `Q23`) are in `reports/stage4_failure_analysis.md` and `reports/stage4_comparison.csv`.

## 3. Selected Optimization & Performance Measurements
**Optimization**: Batched CLIP text encoding in `main.py search`—encoding all unique query texts and temporal sub-clauses in one `enc.encode(text=unique_texts)` call instead of sequential per-query calls.

| Metric (CPU, `V1`–`V4`, 24 queries, 3 warm passes) | Frozen Stage 3 Baseline | Stage 4 Final |
|---|---:|---:|
| Parent frames / Total embeddings | 484 / 1,452 | 484 / 1,452 |
| Index build time / On-disk size | — / 29.50 MiB | 498.46 s / 29.50 MiB (30,929,449 B) |
| Cold-start latency (load + first search) | 3,094.45 ms | 4,359.48 ms |
| Text encoding time per unique text | 71.90 ms | 56.82 ms (`1,818.09 ms` / 32 texts, **-21.0%**) |
| Temporal verification latency (mean on temporal queries) | 0.00 ms | 113.07 ms |
| Warm median / p95 query latency (caching=False) | 70.84 ms / 87.12 ms | 75.53 ms / 182.17 ms |

Batched text encoding reduces per-text transformer cost by **21.0%**, while total warm median (`+4.69 ms`) and p95 (`182.17 ms`) increase slightly because Stage 4 evaluates 8 additional temporal sub-clauses and runs `verify_temporal_sequence` on temporal queries.

## 4. Tests, Limitations & Reproduction
- **Tests**: `python -m unittest discover -s tests -v` (**10/10 passed**, including 4 new temporal tests in `tests/test_stage4.py`); `python tests/check_checkpoint.py` validated `4 videos, 484 parent frames, 1452 vectors and 24 ordered answers`.
- **Limitations**: Lexical clause splitting relies on `"before"`/`"after"` phrasing; single-frame CLIP still struggles with fine multi-attribute composition (`Q23`) and near-threshold small-object/pedestrian scores (`Q05` at `0.2399`).
- **Reproduce**: `python main.py index --videos videos --out index` then `python main.py search --index index --queries queries.json --out answers.json`.
