# Changelog

## Stage 2

Added dynamic multi-scale regional cropping (`frame_regions` in `src/video_processor.py`) covering landscape, portrait, and square frames alongside global embeddings, region-to-parent-frame aggregation (`score_frames` in `main.py`, default `alpha=0.50`), Stage 2 evaluation artifacts (`reports/STAGE2_REPORT.md`, `reports/comparison.csv`, contact sheets), and regional retrieval tests (`tests/test_stage2.py`).

## Stage 1

Added clip-relative frame sampling, persistent CLIP image embeddings and previews, exact cosine search, ordered JSON answers, contact-sheet rendering and timing measurements.
