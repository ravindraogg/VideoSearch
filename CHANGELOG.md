# Changelog

## Stage 3

Added configurable negative-query rejection (`--threshold`, default `0.245`) in `main.py` returning exact `{"id", "status": "NOT_FOUND"}` objects below threshold, `NOT_FOUND` contact-sheet rendering in `src/reporting.py`, extended `tests/check_checkpoint.py` for `NOT_FOUND` schema validation, Stage 3 unit tests (`tests/test_stage3.py`), and Stage 3 calibration/evaluation artifacts (`reports/STAGE3_REPORT.md`, `reports/ground_truth_review.csv`, `reports/stage3_comparison.csv`, `reports/rejection_confusion_matrix.json`).

## Stage 2

Added dynamic multi-scale regional cropping (`frame_regions` in `src/video_processor.py`) covering landscape, portrait, and square frames alongside global embeddings, region-to-parent-frame aggregation (`score_frames` in `main.py`, default `alpha=0.50`), Stage 2 evaluation artifacts (`reports/STAGE2_REPORT.md`, `reports/comparison.csv`, contact sheets), and regional retrieval tests (`tests/test_stage2.py`).

## Stage 1

Added clip-relative frame sampling, persistent CLIP image embeddings and previews, exact cosine search, ordered JSON answers, contact-sheet rendering and timing measurements.
