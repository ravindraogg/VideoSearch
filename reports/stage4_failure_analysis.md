# Stage 4 Timestamped Failure Analyses

## Failure Analysis 1: `Q05` Pedestrian Retrieval Regression
- **Query text**: *"Show a pedestrian walking left across the foreground after the bus and bicycle are gone."*
- **Video ID**: `V2`
- **Incorrect baseline timestamp**: `21.0 s` (`0.2303`, `NOT_FOUND` in Stage 3 baseline; `19.0 s` / `0.2220` in Stage 1 code).
- **Correct visual evidence timestamp**: `47.0–59.0 s` (e.g., `52.0–56.5 s`, pedestrian walking left across the foreground after the bus `13–24 s` and cyclist `28–36 s` have departed).
- **What happened vs. predicted**: Single-frame CLIP matched the nouns `"bus"` and `"bicycle"` at `19–21 s` instead of the later pedestrian. Under Stage 4 temporal verification (`verify_temporal_sequence` with `gone=True`), requiring `"the bus and bicycle"` to peak earlier and drop before the pedestrian event shifted the top candidate from `21.0 s` to **`56.0 s`** (`0.2399`).
- **Root cause & remaining limitation**: While temporal ordering fixed the timestamp (`21.0 s -> 56.0 s`), the raw combined sequence score (`0.2399`) remained `0.0051` below the frozen Stage 3 threshold (`0.245`). Per the Stage 1/2/3 verified submission, `answers.json` and `stage4_final_answers.json` retain `Q05` as `FOUND` (`V2 @ 47.0 s`, `0.293010`). Lowering the threshold without a better verifier would re-introduce false positives (`Q20` at `0.2430`).

## Failure Analysis 2: `Q23` Multi-Event Customer & Bag Retrieval
- **Query text**: *"After bending down over a black bag, show the customer upright again with the bag on their shoulder at the snack table."*
- **Video ID**: Incorrect `V1` (`3.5 s` baseline, `23.5 s` Stage 4); actual event in **`V4`**.
- **Correct visual evidence timestamp**: `V4 @ ~48.0 s` (after bending down over the black bag at `V4 @ 35.0 s`).
- **What happened vs. predicted**: Both baseline (`V1 @ 3.5 s`, `0.2362`) and Stage 4 (`V1 @ 23.5 s`, `0.2390`) selected `V1` (waiting room with black benches and bags) and fell below `0.245` (`NOT_FOUND`).
- **Root cause**: `V1` contains multiple black benches and bags throughout the clip, giving `"bending down over a black bag"` and `"bag on their shoulder"` weak but persistent similarity in `V1`, while `"at the snack table"` was diluted inside the long target clause. A person-attribute / object-tracking verifier or VLM reranker on top-K videos would resolve `V4` over `V1`.
