import argparse
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

from src.clip_encoder import Encoder, MODEL
from src.reporting import contact_sheet


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def index(args):
    from src.video_processor import samples
    start = perf_counter()
    if not args.videos.is_dir():
        raise ValueError(f"Missing video directory: {args.videos}")
    formats = {".mp4", ".avi", ".mkv", ".mov", ".webm", ".m4v"}
    files = sorted(p for p in args.videos.rglob("*") if p.is_file() and p.suffix.lower() in formats)
    if not files or len({p.stem for p in files}) != len(files):
        raise ValueError("Supply supported video files with unique filename stems")
    if not math.isfinite(args.fps) or args.fps <= 0:
        raise ValueError("Sampling FPS must be positive and finite")
    if args.out.exists():
        raise ValueError(f"Index destination already exists: {args.out}. Choose a fresh directory.")
    enc = Encoder()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(suffix=".partial", dir=args.out.parent))
    try:
        rows, vectors, batch, videos = [], [], [], {}
        (tmp / "previews").mkdir()
        for file in files:
            stats = videos[file.stem] = {}
            for pos, ts, image in samples(file, args.fps, stats):
                preview = f"previews/{len(rows):08d}.jpg"
                rows.append(dict(video_id=file.stem, frame=pos, time_s=ts, preview=preview))
                batch.append(image.copy())
                image.thumbnail((640, 420))
                image.save(tmp / preview, quality=86)
                if len(batch) == 8:
                    vectors.append(enc.encode(images=batch))
                    batch.clear()
        if batch:
            vectors.append(enc.encode(images=batch))
        matrix = np.concatenate(vectors)
        if not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-5):
            raise ValueError("Invalid image embedding norms")
        np.save(tmp / "embeddings.npy", matrix)
        save(tmp / "manifest.json", dict(model=MODEL, revision=enc.revision, device=enc.device,
             videos=videos, sampling_fps=args.fps, frames=rows))
        tmp.rename(args.out)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    metrics = dict(index_seconds=perf_counter()-start,
                   index_bytes=sum(p.stat().st_size for p in args.out.rglob("*") if p.is_file()),
                   sampled_frames=len(rows))
    save(args.out.parent / "reports" / f"{args.out.name}_metrics.json", metrics)
    print(metrics)


def search(args):
    data = json.loads((args.index / "manifest.json").read_text(encoding="utf-8"))
    matrix = np.load(args.index / "embeddings.npy", allow_pickle=False)
    rows = data["frames"]
    if matrix.ndim != 2 or len(rows) != len(matrix) or not rows:
        raise ValueError("Incomplete index")
    queries = json.loads(args.queries.read_text(encoding="utf-8-sig"))
    if not isinstance(queries, list) or any(not isinstance(q, dict) or "id" not in q or
           not isinstance(q.get("text"), str) or not q["text"].strip() for q in queries):
        raise ValueError("Expected a JSON array of objects with id and nonempty text")
    enc = Encoder(data["model"], data["revision"])
    def rank(text):
        scores = matrix @ enc.encode(text=[text])[0]
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite cosine similarity")
        best = int(scores.argmax())
        return rows[best], float(scores[best])
    rank("a photograph")
    answers, panels, times = [], [], []
    for q in queries:
        start = perf_counter()
        row, score = rank(q["text"])
        times.append((perf_counter()-start)*1000)
        answer = dict(id=q["id"], status="FOUND", video_id=row["video_id"], time_s=row["time_s"], score=score)
        answers.append(answer)
        panels.append((answer, q["text"], args.index / row["preview"]))
    reports = args.out.parent / "reports"
    contact_sheet(panels, reports / "contact_sheet.png")
    save(reports / "search_metrics.json", dict(device=enc.device, warm_query_ms=times))
    save(args.out, answers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    idx = commands.add_parser("index")
    idx.add_argument("--videos", type=Path, required=True)
    idx.add_argument("--fps", type=float, default=2)
    idx.add_argument("--out", type=Path, required=True)
    query = commands.add_parser("search")
    query.add_argument("--index", type=Path, required=True)
    query.add_argument("--queries", type=Path, required=True)
    query.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        (index if args.command == "index" else search)(args)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        sys.exit(f"{args.command} failed: {exc}")
