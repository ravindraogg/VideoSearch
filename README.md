# AI2SEE Stage 3 · Semantic video retrieval (Negative-Query Rejection)

Search a local video collection with natural language. Indexing creates normalized CLIP image vectors and JPEG previews. Search reloads those files, embeds each query, and returns the frame with the highest cosine similarity across the collection.

## Run

Use Python 3.13 (tested with 3.13.5). In a fresh virtual environment, install the dependencies. For a CUDA system, install the matching CUDA-enabled PyTorch build first. The encoder selects CUDA when PyTorch detects it, otherwise CPU.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Put the supplied clips in `videos/`. Each filename stem becomes a unique video ID, including when videos are in subdirectories. Supported extensions are MP4, M4V, MOV, MKV, WebM and AVI with an OpenCV-readable codec. Provide a fresh output directory for each index build.

```powershell
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
python -m unittest discover -s tests -v
```

The first index build needs internet access to download the OpenAI CLIP ViT-B/32 weights and processor (roughly 600 MB). Keep the Hugging Face cache available for subsequent processes. An offline run can set `HF_HUB_OFFLINE=1` after downloading the snapshot. To keep the cache in the ignored project directory on Windows, set `$env:HF_HOME = "$PWD/.cache/huggingface"` before indexing and searching.

Pass `--fps 1` or another positive sampling rate to the index command to change the sample grid. The pipeline decodes sequentially and includes each clip’s first and final decoded frames. The manifest records frame positions, clip-relative seconds, previews and the model revision used for text search.

Queries are a JSON array with an `id` and a nonempty `text` for each item. The answers retain the input order. Each `FOUND` answer contains the top frame’s clip ID, timestamp in seconds, and raw cosine similarity. Scores range from −1 to 1 and have no probability calibration. Exact ties select the first indexed frame.

Search writes the contact sheet and per-query timings to `reports/` beside the answer file. The index build writes its measurements to `reports/` beside the index directory. See [the Stage 1 report](reports/STAGE1_REPORT.md) and [the Stage 2 report](reports/STAGE2_REPORT.md) for checkpoint measurements, regional CLIP experiments, and visual reviews.

In Stage 3, `search` adds configurable negative-query rejection via `--threshold` (default `0.245`, calibrated on a 6-query subset). Queries with combined similarity `>= threshold` return `FOUND`; queries below threshold return `{"id": ..., "status": "NOT_FOUND"}` without `video_id`, `time_s`, or `score`. See [the Stage 3 report](reports/STAGE3_REPORT.md) for visual ground truth, calibration, held-out evaluation, and score-overlap analysis. Dataset attribution is in [CREDIT.txt](CREDIT.txt). The model and preprocessing come from [OpenAI CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) through Hugging Face Transformers.
