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
from src.temporal import parse_temporal_query, temporal_clauses, verify_temporal_sequence


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def index(args):
    from src.video_processor import frame_regions, samples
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
        rows, regions, vectors, batch, videos = [], [], [], [], {}
        (tmp / "previews").mkdir()
        for file in files:
            stats = videos[file.stem] = {}
            for pos, ts, image in samples(file, args.fps, stats):
                frame_idx = len(rows)
                preview = f"previews/{frame_idx:08d}.jpg"
                w, h = image.size
                rows.append(dict(video_id=file.stem, frame=pos, time_s=ts, preview=preview,
                                 width=w, height=h))
                for region_id, box, view in frame_regions(image):
                    regions.append(dict(frame_idx=frame_idx, region_id=region_id, box=list(box)))
                    batch.append(view.copy())
                    if len(batch) == 8:
                        vectors.append(enc.encode(images=batch))
                        batch.clear()
                image.thumbnail((640, 420))
                image.save(tmp / preview, quality=86)
        if batch:
            vectors.append(enc.encode(images=batch))
        matrix = np.concatenate(vectors)
        if not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-5):
            raise ValueError("Invalid image embedding norms")
        np.save(tmp / "embeddings.npy", matrix)
        save(tmp / "manifest.json", dict(model=MODEL, revision=enc.revision, device=enc.device,
             videos=videos, sampling_fps=args.fps, frames=rows, regions=regions))
        tmp.rename(args.out)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    metrics = dict(index_seconds=perf_counter()-start,
                   index_bytes=sum(p.stat().st_size for p in args.out.rglob("*") if p.is_file()),
                   sampled_frames=len(rows))
    save(args.out.parent / "reports" / f"{args.out.name}_metrics.json", metrics)
    print(metrics)


def score_frames(scores, rows, regions, alpha=0.50, mode="combined"):
    """Aggregate region similarities back to parent frames."""
    if not regions:
        return scores
    n = len(rows)
    global_scores = np.full(n, -np.inf, dtype=np.float64)
    local_scores = np.full(n, -np.inf, dtype=np.float64)
    for idx, reg in enumerate(regions):
        fi = reg["frame_idx"]
        val = float(scores[idx])
        if reg["region_id"] == "global":
            global_scores[fi] = val
        elif val > local_scores[fi]:
            local_scores[fi] = val
    has_local = np.isfinite(local_scores)
    local_filled = np.where(has_local, local_scores, global_scores)
    if mode == "global":
        return global_scores
    if mode == "local":
        return local_filled
    return alpha * global_scores + (1.0 - alpha) * local_filled


def search(args):
    data = json.loads((args.index / "manifest.json").read_text(encoding="utf-8"))
    matrix = np.load(args.index / "embeddings.npy", allow_pickle=False)
    rows = data["frames"]
    regions = data.get("regions")
    expected_rows = len(regions) if regions else len(rows)
    if matrix.ndim != 2 or expected_rows != len(matrix) or not rows:
        raise ValueError("Incomplete index")
    queries = json.loads(args.queries.read_text(encoding="utf-8-sig"))
    if not isinstance(queries, list) or any(not isinstance(q, dict) or "id" not in q or
           not isinstance(q.get("text"), str) or not q["text"].strip() for q in queries):
        raise ValueError("Expected a JSON array of objects with id and nonempty text")
    enc = Encoder(data["model"], data["revision"])
    alpha = getattr(args, "alpha", 0.50)
    mode = getattr(args, "mode", "combined")
    threshold = getattr(args, "threshold", 0.245)
    if not math.isfinite(threshold):
        raise ValueError("Rejection threshold must be finite")
    # Warm-up
    enc.encode(text=["a photograph"])

    # Batched text encoding optimization: encode all queries and temporal sub-clauses together
    t_batch0 = perf_counter()
    parsed = [parse_temporal_query(q["text"]) for q in queries]
    unique_texts = []
    seen = {}
    def add_text(txt):
        if txt not in seen:
            seen[txt] = len(unique_texts)
            unique_texts.append(txt)
    for q, spec in zip(queries, parsed):
        add_text(q["text"])
        if spec is not None:
            for cl in temporal_clauses(spec):
                add_text(cl)
    text_vectors = enc.encode(text=unique_texts)
    batch_encode_ms = (perf_counter() - t_batch0) * 1000.0

    def rank_from_vec(vec):
        raw_scores = matrix @ vec
        if not np.isfinite(raw_scores).all():
            raise ValueError("Nonfinite cosine similarity")
        return score_frames(raw_scores, rows, regions, alpha=alpha, mode=mode)

    answers, panels, times, thresh_ms, temp_ms = [], [], [], [], []
    per_query_encode_ms = batch_encode_ms / max(1, len(queries))
    for q, spec in zip(queries, parsed):
        start = perf_counter()
        frame_scores = rank_from_vec(text_vectors[seen[q["text"]]])
        t_temp = 0.0
        if spec is not None:
            t_t0 = perf_counter()
            c_texts = temporal_clauses(spec)
            if spec["mode"] == "after":
                c_scores = rank_from_vec(text_vectors[seen[c_texts[0]]])
                t_scores = rank_from_vec(text_vectors[seen[c_texts[1]]])
            else:
                t_scores = rank_from_vec(text_vectors[seen[c_texts[0]]])
                c_scores = rank_from_vec(text_vectors[seen[c_texts[1]]])
            best, score = verify_temporal_sequence(rows, t_scores, c_scores, spec)
            t_temp = (perf_counter() - t_t0) * 1000.0
            if best < 0:
                best = int(frame_scores.argmax())
                score = float(frame_scores[best])
        else:
            best = int(frame_scores.argmax())
            score = float(frame_scores[best])
        temp_ms.append(t_temp)
        row = rows[best]
        t_start = perf_counter()
        accepted = score >= threshold
        thresh_ms.append((perf_counter() - t_start) * 1000)
        times.append(per_query_encode_ms + (perf_counter() - start) * 1000)
        if accepted:
            answer = dict(id=q["id"], status="FOUND", video_id=row["video_id"], time_s=row["time_s"], score=score)
            panels.append((answer, q["text"], args.index / row["preview"]))
        else:
            answer = dict(id=q["id"], status="NOT_FOUND")
            panels.append((answer, q["text"], None))
        answers.append(answer)
    reports = args.out.parent / "reports"
    contact_sheet(panels, reports / "contact_sheet.png")
    save(reports / "search_metrics.json", dict(device=enc.device, threshold=threshold,
         batch_encode_ms=batch_encode_ms, warm_query_ms=times,
         temporal_verify_ms=temp_ms, threshold_overhead_ms=thresh_ms))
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
    query.add_argument("--alpha", type=float, default=0.50)
    query.add_argument("--mode", choices=["combined", "global", "local"], default="combined")
    query.add_argument("--threshold", type=float, default=0.245)
    args = parser.parse_args()
    try:
        (index if args.command == "index" else search)(args)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        sys.exit(f"{args.command} failed: {exc}")
