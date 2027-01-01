# Agent log

1. Followed the instruction to search a saved index in a separate process.
2. Deleted a synthetic source video before searching and verified its last-frame result and query order.
3. Kept JPEG previews inside the persistent index so rendering needs no source decoding.
4. Preserved the Stage 1 submission commit (`8aeba67`) and ran the frozen Stage 1 baseline on V1–V4 and Q01–Q13 in an isolated worktree before modifying any code.
5. Investigated `Q08` (`V4 @ 11.5 s` false positive vs. left-side drink dispensers in `V3`) and `Q11` (`V1 @ 4.0 s` vs. `V4` hallway), then implemented dynamic regional square crops (`frame_regions`) and evaluated `global`, `local`, and `alpha in {0.50, 0.65, 0.75}`.
6. Selected `alpha = 0.50` as an experimental choice on this 13-query development set based on `Q08` recovery (`V4 @ 11.5 s` -> `V3 @ 47.0 s`) and `Q13` improvement (`V4 @ 58.0 s` -> `V4 @ 9.5 s`) without regressing `Q01`–`Q04`.
7. Completed final Stage 2 audit: verified Stage 1 `Q05` discrepancy against `8aeba67` saved index (`V2 @ 19.0 s` = `0.222010` vs `V2 @ 47.0 s` = `0.186763`), visually verified `V3` 47–51 s (`Q08`) and `V4` 8.5–10.5 s (`Q13`), and extended `tests/check_checkpoint.py` to validate all `1,452` regional embeddings, crop boxes, and full-frame coverage.
8. Ran frozen Stage 2 baseline on all 20 queries (`Q01`–`Q20`) in `VideoSearch_stage3` and visually labeled all 20 queries at full resolution (`16` genuine matches including `Q06`, `Q07`, `Q11`, `Q15`, `Q17`, `Q19`; `4` negatives: `Q14`, `Q16`, `Q18`, `Q20`).
9. Calibrated `--threshold 0.245` on a 6-query subset (`Q01, Q06, Q08` vs `Q14, Q16, Q20`), evaluated separately on the 14-query held-out set, documented score overlap (`[0.2277, 0.3043]` vs `[0.2430, 0.3033]`), and verified all 6 unit tests and `check_checkpoint.py`.
