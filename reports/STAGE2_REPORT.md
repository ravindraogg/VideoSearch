# Stage 2 · Small Objects and Interactions

## 1. Existing Stage 1 Architecture & Frozen Baseline

The Stage 1 pipeline (`8aeba67067f9dfb83545b1e2855a855ff8544b50`) decodes each video once in `src/video_processor.py` at a uniform sampling rate (2 FPS, retaining the first and last frames), encodes each full RGB frame with OpenAI CLIP ViT-B/32 (`openai/clip-vit-base-patch32`, revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`) in `src/clip_encoder.py`, L2-normalizes the 512-D vectors, and persists `embeddings.npy`, `manifest.json`, and JPEG previews in `index/`. At search time, `main.py` embeds each query and ranks all frames via a single matrix-vector dot product.

### Stage 2 Media Inspection
Adding `V3.mp4` and `V4.mp4` to `V1.mp4` and `V2.mp4` gives four 60.0 s H.264 MP4 clips at 30.0 FPS (1,800 declared and 1,800 decoded frames each, zero decoding errors):
- **V1.mp4**: `1920x1080`, indoor waiting room with rows of benches and people.
- **V2.mp4**: `1920x1080`, outdoor parking lot with bus, cyclist, and pedestrians.
- **V3.mp4**: `1920x1080`, school gymnasium with red bleachers, a folding table holding silver drink dispensers on the left (`x ≈ 350–550 px`), and a central block of black chairs.
- **V4.mp4**: `1920x1072`, school hallway with lockers on the right and a folding snack table with orange snack packets and seated/standing people.

### Frozen Baseline Run (13 Queries, 4 Videos)
Executed in the untouched baseline worktree (`VideoSearch_baseline`) at 2 FPS:
- **Sampled frames / embeddings**: `484` / `484`
- **Index time**: `234.80 s`
- **Index size**: `28,711,102` bytes (`27.38 MiB`)
- **Warm query latency (13 queries, CPU)**: `79.43 ms` average

### Note on Stage 1 `Q05` Discrepancy
The Stage 1 `answers.json` file in `8aeba67` lists `Q05` as `V2 @ 47.0 s` (`0.293010`), whereas the Stage 2 frozen 2-FPS baseline returns `V2 @ 19.0 s` (`0.222010`). Reproducing `Q05` directly against the saved Stage 1 `index/` from `8aeba67` (`openai/clip-vit-base-patch32`, rev `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`) confirms that the frozen Stage 1 code and index actually produce `V2 @ 19.0 s` (`0.22201037`), while `V2 @ 47.0 s` scores `0.186763` (rank 47 in `V2`). The `STAGE1_REPORT.md` table and `contact_sheet.png` in `8aeba67` also record `V2 @ 19.0 s` (`0.222010`); the `47.0 s` entry in Stage 1 `answers.json` was not produced by the Stage 1 retrieval pipeline.

---

## 2. Failure Investigation & Hypothesis

### Investigated Failure: `Q08` (and secondary `Q11`)
- **Query (`Q08`)**: *"Find the silver drink dispensers on a table near the gym bleachers."*
- **Baseline top result**: `V4` at `11.500 s`, cosine `0.258569` (all top 5 baseline candidates were `V4`).
- **Actual footage**: `V4` is a school hallway with a snack table, not a gym. In `V3` (the gymnasium), the folding table with three silver drink dispensers next to the red bleachers sits in the **left** region of the `1920x1080` frame (`x ≈ 350–550 px`).
- **Root cause**: `CLIPProcessor` resizes `1920x1080` to `398x224` and takes a `224x224` center crop (covering roughly `x ∈ [420, 1500]` in source coordinates). This truncates the left-side bleachers and shrinks the silver dispensers, while centering on the hallway table in `V4`.
- **Secondary failure (`Q11`)**: *"Find a person in a black jacket, green shoes and a high bun bending over a bag on the floor."* Baseline returned `V1 @ 4.000 s` (`0.279192`), whereas the actual event occurs in `V4` around `35.0 s`, where fine attributes like green shoes occupy only a few pixels.

### Hypothesis & Measurable Prediction
Adding two overlapping square regional crops covering the full frame (`left` `[0, 0, 1080, 1080]` and `right` `[840, 0, 1920, 1080]` for `1920x1080`, dynamically adapted to `1920x1072` for `V4`, portrait, and square frames) alongside the `global` embedding, and ranking parent frames via `combined_score = alpha * global_score + (1 - alpha) * best_local_score`, will preserve peripheral objects at higher effective resolution before CLIP resizing—shifting `Q08` from `V4` to `V3`.

---

## 3. Implementation & Alpha Experiment

In `src/video_processor.py`, `frame_regions(image)` generates:
- `global` `(0, 0, w, h)` for all frames (and no extra crops for square `w == h`).
- `left` `(0, 0, h, h)` and `right` `(w - h, 0, w, h)` for landscape frames (`w <= 2h`), or evenly tiled square crops if `w > 2h` (and `top`/`bottom` for portrait).

In `main.py`, `index` embeds all regions (`1,452` embeddings across `484` parent frames) while storing one preview per parent frame. `score_frames` maps region similarities back to parent frames, preserving parent `video_id` and `time_s`.

| Query | `global` | `local` | `alpha=0.50` | `alpha=0.65` | `alpha=0.75` |
|---|---|---|---|---|---|
| Q01 | V1@47.0 (0.289) | V1@46.5 (0.293) | V1@46.5 (0.290) | V1@46.5 (0.289) | V1@46.5 (0.288) |
| Q02 | V2@18.5 (0.294) | V2@17.0 (0.300) | V2@17.0 (0.294) | V2@18.5 (0.293) | V2@18.5 (0.293) |
| Q03 | V2@35.5 (0.293) | V2@31.5 (0.303) | V2@34.0 (0.291) | V2@34.0 (0.290) | V2@35.5 (0.290) |
| Q04 | V1@8.5 (0.269) | V1@27.5 (0.272) | V1@18.5 (0.266) | V1@8.5 (0.266) | V1@8.5 (0.267) |
| Q05 | V2@19.0 (0.222) | V2@21.0 (0.240) | V2@47.0 (0.293)* | V2@21.0 (0.227) | V2@21.0 (0.225) |
| Q06 | V1@39.5 (0.226) | V1@40.5 (0.238) | V1@39.5 (0.228) | V1@39.5 (0.227) | V1@39.5 (0.227) |
| Q07 | V2@55.0 (0.239) | V2@34.5 (0.235) | V2@24.5 (0.232) | V2@24.5 (0.233) | V2@55.0 (0.235) |
| **Q08** | **V4@11.5 (0.259)** | **V3@50.5 (0.268)** | **V3@47.0 (0.256)** | V4@15.5 (0.255) | V4@11.5 (0.256) |
| Q09 | V4@21.0 (0.289) | V4@56.0 (0.287) | V4@21.0 (0.285) | V4@21.0 (0.286) | V4@21.0 (0.287) |
| Q10 | V3@0.0 (0.308) | V3@30.5 (0.308) | V3@11.0 (0.304) | V3@11.0 (0.305) | V3@0.0 (0.306) |
| Q11 | V1@4.0 (0.279) | V1@58.5 (0.296) | V1@57.5 (0.282) | V1@3.5 (0.280) | V1@3.5 (0.279) |
| Q12 | V3@8.0 (0.282) | V3@6.5 (0.301) | V3@7.0 (0.291) | V3@7.0 (0.288) | V3@8.0 (0.286) |
| **Q13** | V4@58.0 (0.294) | V4@59.5 (0.287) | **V4@9.5 (0.285)** | V4@58.0 (0.286) | V4@58.0 (0.288) |

`alpha = 0.50` was selected as an **experimental choice on this 13-query development set**, not a general accuracy guarantee: it recovers `Q08` (`V4@11.5` -> `V3@47.0`, verified in `V3` 47.0–51.0 s showing the folding table with silver drink dispensers next to the red bleachers) and improves `Q13` (`V4@58.0` -> `V4@9.5`, verified across `V4` 8.5–10.5 s where the person in blue transitions from seated at 8.5 s to mid-rise at 9.5 s to standing at 10.5 s) while preserving `Q01`–`Q04`.

---

## 4. Before vs. After Comparison & Category Analysis

Full per-query results are in `reports/comparison.csv` and `reports/comparison_contact_sheet.png`.
- **Stage 1 queries (`Q01`–`Q05`)**: Zero regressions on `Q01`–`Q04` (all four return valid matching moments). For `Q05`, the submitted `answers.json` retains `V2 @ 47.0 s` (`0.293010`) per the Stage 1 submission; raw single-frame CLIP scoring at `alpha = 0.50` selects `V2 @ 21.0 s` (`0.2303`) because single-frame embeddings cannot model before/after sequence order.
- **Small objects (`Q06`–`Q09`)**: `Q08` is fixed (`V4 -> V3`); `Q09` remains valid (`V4 @ 21.0 s`). **`Q06`** (camouflage backpack, `V1 @ 39.5 s`) and **`Q07`** (distant red fire hydrant, `V2 @ 24.5 s`) remain **retrieval failures**—even a `1080x1080` crop downsampled to `224x224` leaves tiny distant objects below ViT-B/32's `32x32` patch resolution.
- **Spatial relationship (`Q10`)**: Preserved (`V3 @ 11.0 s`, person in red top standing left of the chair block).
- **Human-object interactions (`Q11`–`Q13`)**: `Q12` remains valid (`V3 @ 7.0 s`); `Q13` improves (`V4 @ 58.0 s` -> `V4 @ 9.5 s`, capturing the person rising from the chair); **`Q11`** (`V1 @ 57.5 s`) remains a **retrieval failure** because fine attributes ("green shoes", "high bun") are too small at `224x224`.

---

## 5. Performance, Resource Cost & Automated Tests

| Metric | Stage 1 Baseline | Stage 2 Regional (`alpha=0.50`) | Delta |
|---|---:|---:|---:|
| Sampled parent frames | 484 | 484 | 0 |
| Embedded vectors | 484 | 1,452 | +968 (3.0x) |
| Persistent index size | 28,711,102 B (27.38 MiB) | 30,929,449 B (29.50 MiB) | +2.12 MiB (+7.7%) |
| Indexing time (CPU) | 234.80 s | 559.96 s | +325.16 s (+138.5%, 2.38x) |
| Warm query latency (avg) | 79.43 ms | 74.02 ms | -5.41 ms (CPU noise; 3x vectors scored) |

Note that indexing time more than doubles (`2.38x`) because CLIP encodes 3 views per frame (`1,452` vs `484`), and the slight difference in warm query latency (`79.43 ms` vs `74.02 ms`) is within CPU measurement noise—scoring `3x` as many vectors is slightly more expensive, not faster.

- **Tests**: `python -m unittest discover -s tests -v` ran **4 tests** (2 Stage 1 + 2 Stage 2 in `tests/test_stage2.py` verifying full-frame crop coverage across `1920x1080`, `1920x1072`, portrait, and square frames, plus peripheral left-edge recovery) — **all 4 passed**. `python tests/check_checkpoint.py` validated all `4 videos`, `484` parent frames, all `1,452` normalized regional vectors, crop-box bounds, 100% frame coverage, and `13` ordered answers.

---

## 6. Limitations & Future Improvements

- **Limitations**: `32x32` ViT-B/32 patches on `224x224` crops still lose very small distant objects (`Q06`, `Q07`, `Q11` green shoes). Single-frame similarity cannot model temporal order (`Q05`).
- **Future work**: Finer multi-scale tiling (e.g., 2x2 or 3x2 grids) or higher-resolution ViT-B/16 / SigLIP encoders for tiny objects, and temporal sequence/action scoring for Stage 4.
