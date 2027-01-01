import re
import numpy as np


_BEFORE_RE = re.compile(r"^(.+?)[,\s]+\bbefore\b\s+(.+?)\.?$", re.IGNORECASE)
_AFTER_LEAD_RE = re.compile(r"^\bafter\b\s+(.+?),\s+(.+?)\.?$", re.IGNORECASE)
_AFTER_MID_RE = re.compile(r"^(.+?)[,\s]+\bafter\b\s+(.+?)\.?$", re.IGNORECASE)
_GONE_RE = re.compile(r"\b(?:are|is)\s+(?:gone|away|absent)\b|\b(?:have|has)\s+left\b", re.IGNORECASE)
_LEAD_VERB_RE = re.compile(r"^(?:show|find)\s+", re.IGNORECASE)


def _clean_clause(text):
    return _LEAD_VERB_RE.sub("", text.strip().rstrip("."))


def parse_temporal_query(text):
    """Parse temporal ordering clauses ('before' / 'after') without query-specific rules."""
    m = _AFTER_LEAD_RE.match(text.strip())
    if m:
        pre, target = _clean_clause(m.group(1)), _clean_clause(m.group(2))
        return dict(mode="after", pre=pre, target=target, gone=bool(_GONE_RE.search(pre)))
    m = _AFTER_MID_RE.match(text.strip())
    if m:
        target, pre = _clean_clause(m.group(1)), _clean_clause(m.group(2))
        return dict(mode="after", pre=pre, target=target, gone=bool(_GONE_RE.search(pre)))
    m = _BEFORE_RE.match(text.strip())
    if m:
        target, post = _clean_clause(m.group(1)), _clean_clause(m.group(2))
        return dict(mode="before", target=target, post=post, gone=False)
    return None


def temporal_clauses(spec):
    """Return the sub-query text clauses needed to verify a temporal spec."""
    if spec["mode"] == "after":
        pre = _GONE_RE.sub("", spec["pre"]).strip(" ,")
        return [pre, spec["target"]]
    return [spec["target"], spec["post"]]


def verify_temporal_sequence(rows, target_scores, context_scores, spec, min_gap_s=1.0, neighbor_s=1.0):
    """Score candidate frames per video enforcing strict timestamp ordering."""
    by_video = {}
    for idx, r in enumerate(rows):
        by_video.setdefault(r["video_id"], []).append(idx)

    best_idx = -1
    best_score = -np.inf

    for vid, idxs in by_video.items():
        idxs.sort(key=lambda i: rows[i]["time_s"])
        times = np.array([rows[i]["time_s"] for i in idxs], dtype=np.float64)
        t_scores = np.array([target_scores[i] for i in idxs], dtype=np.float64)
        c_scores = np.array([context_scores[i] for i in idxs], dtype=np.float64)

        # Smooth target score over a small local temporal window to favor sustained events
        smooth_t = np.array([
            t_scores[np.abs(times - t) <= neighbor_s].mean() for t in times
        ], dtype=np.float64)

        for pos, t_val in enumerate(times):
            if spec["mode"] == "after":
                valid = np.where(times <= t_val - min_gap_s)[0]
                if len(valid) == 0:
                    continue
                ctx_best = float(c_scores[valid].max())
                if spec["gone"] and ctx_best <= float(c_scores[pos]) + 0.005:
                    continue
            else:
                valid = np.where(times >= t_val + min_gap_s)[0]
                if len(valid) == 0:
                    continue
                ctx_best = float(c_scores[valid].max())

            seq_score = 0.5 * float(smooth_t[pos]) + 0.5 * ctx_best
            if seq_score > best_score:
                best_score = seq_score
                best_idx = idxs[pos]

    return best_idx, float(best_score)
