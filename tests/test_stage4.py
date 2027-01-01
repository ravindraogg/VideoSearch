import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

import main
from src.temporal import parse_temporal_query, verify_temporal_sequence


class TemporalTestEncoder:
    """Mock encoder mapping Red/Green/Blue frames and clauses to orthogonal vectors."""

    device = "cpu"
    revision = "fixture-stage4"

    def __init__(self, *args):
        pass

    def encode(self, *, images=None, text=None):
        if images is not None:
            vecs = []
            for im in images:
                arr = np.asarray(im, dtype=np.float32)
                # RGB channels: Red=[1,0,0], Green=[0,1,0], Blue=[0,0,1]
                v = np.array([arr[:, :, 0].mean(), arr[:, :, 1].mean(), arr[:, :, 2].mean()], dtype=np.float32)
                norm = np.linalg.norm(v)
                vecs.append(v / norm if norm > 0 else np.array([1.0, 0.0, 0.0], dtype=np.float32))
            return np.array(vecs, dtype=np.float32)
        vecs = []
        for t in text:
            tl = t.lower()
            v = np.array([
                1.0 if ("bus" in tl or "red" in tl) else 0.0,
                1.0 if ("cyclist" in tl or "green" in tl) else 0.0,
                1.0 if ("pedestrian" in tl or "blue" in tl) else 0.0,
            ], dtype=np.float32)
            norm = np.linalg.norm(v)
            vecs.append(v / norm if norm > 0 else np.array([0.0, 0.0, 0.0], dtype=np.float32))
        return np.array(vecs, dtype=np.float32)


class Stage4TemporalTest(unittest.TestCase):
    def test_parse_temporal_query_before_and_after(self):
        s1 = parse_temporal_query("Show the bus crossing, before the cyclist appears.")
        self.assertEqual(s1["mode"], "before")
        s2 = parse_temporal_query("Show a pedestrian walking left after the bus is gone.")
        self.assertEqual(s2["mode"], "after")
        self.assertTrue(s2["gone"])
        self.assertIsNone(parse_temporal_query("Find a red bench near a window."))

    def test_temporal_windows_do_not_cross_video_boundaries(self):
        rows = [
            {"video_id": "V1", "time_s": 0.0},
            {"video_id": "V1", "time_s": 2.0},
            {"video_id": "V2", "time_s": 5.0},
        ]
        # Event A only in V1@0.0, Event B only in V2@5.0 -> no single video has A before B
        t_scores = np.array([0.0, 0.0, 1.0])
        c_scores = np.array([1.0, 0.0, 0.0])
        spec = {"mode": "after", "pre": "A", "target": "B", "gone": False}
        idx, score = verify_temporal_sequence(rows, t_scores, c_scores, spec)
        # V2 has only 1 frame so valid is empty; V1 has c=1.0 at 0.0s, t=0.0 at 2.0s -> score 0.5
        self.assertEqual(rows[idx]["video_id"], "V1")
        self.assertAlmostEqual(score, 0.5)

    def test_reversed_event_order_rejected_or_penalized(self):
        rows = [
            {"video_id": "V1", "time_s": 0.0},
            {"video_id": "V1", "time_s": 3.0},
        ]
        # Target occurs at 0.0s, context occurs at 3.0s -> 'after' cannot be satisfied at 0.0s
        t_scores = np.array([1.0, 0.0])
        c_scores = np.array([0.0, 1.0])
        spec = {"mode": "after", "pre": "ctx", "target": "tgt", "gone": False}
        idx, score = verify_temporal_sequence(rows, t_scores, c_scores, spec)
        # Only 3.0s has a prior frame (0.0s where c=0.0), so score is 0.0 rather than 1.0
        self.assertEqual(idx, 1)
        self.assertLess(score, 0.2)

    @patch("main.Encoder", TemporalTestEncoder)
    def test_temporal_pipeline_end_to_end_and_24_query_order(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            vid = root / "street.avi"
            writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 2, (64, 64))
            # 0.0s: Red (bus), 0.5s: Red, 1.0s: Green (cyclist), 1.5s: Blue (pedestrian)
            for bgr in [(0, 0, 255), (0, 0, 255), (0, 255, 0), (255, 0, 0)]:
                writer.write(np.full((64, 64, 3), bgr, dtype=np.uint8))
            writer.release()

            idx = root / "index"
            main.index(SimpleNamespace(videos=root, out=idx, fps=2))
            vid.unlink()  # Search must work without source video

            q_list = [
                {"id": "T_AFTER", "text": "Show the pedestrian after the bus is gone."},
                {"id": "T_BEFORE", "text": "Show the bus before the cyclist appears."},
                {"id": "T_NEG", "text": "Find a yellow elephant."},
            ] + [{"id": f"Q{i:02d}", "text": "Find the blue pedestrian."} for i in range(4, 25)]
            queries = root / "queries.json"
            main.save(queries, q_list)

            out = root / "answers.json"
            main.search(SimpleNamespace(index=idx, queries=queries, out=out, threshold=0.5))
            res = json.loads(out.read_text(encoding="utf-8"))

            self.assertEqual(len(res), 24)
            self.assertEqual([r["id"] for r in res], [q["id"] for q in q_list])
            self.assertEqual(res[0]["status"], "FOUND")
            self.assertEqual(res[0]["time_s"], 1.5)  # Pedestrian timestamp, not bus
            self.assertEqual(res[1]["status"], "FOUND")
            self.assertIn(res[1]["time_s"], (0.0, 0.5))  # Bus before cyclist
            self.assertEqual(res[2], {"id": "T_NEG", "status": "NOT_FOUND"})
