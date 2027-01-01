import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

import main


class ThresholdTestEncoder:
    """Mock encoder separating bright (positive) vs dark (negative) queries."""

    device = "cpu"
    revision = "fixture-stage3"

    def __init__(self, *args):
        pass

    def encode(self, *, images=None, text=None):
        if images is not None:
            return np.array([[1.0, 0.0] if np.asarray(im).mean() > 128 else [0.0, 1.0]
                             for im in images], dtype=np.float32)
        out = []
        for t in text:
            if "bright" in t:
                out.append([1.0, 0.0])
            else:
                v = np.array([0.1, 0.9949874], dtype=np.float32)
                out.append(v / np.linalg.norm(v))
        return np.array(out, dtype=np.float32)


class Stage3RejectionTest(unittest.TestCase):
    def test_missing_index_raises(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(FileNotFoundError):
                main.search(SimpleNamespace(index=Path(temp) / "missing_index"))

    @patch("main.Encoder", ThresholdTestEncoder)
    def test_rejection_schema_order_and_dynamic_ids(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            vid = root / "clip.avi"
            writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 2, (64, 64))
            writer.write(np.full((64, 64, 3), 255, dtype=np.uint8))
            writer.write(np.full((64, 64, 3), 255, dtype=np.uint8))
            writer.release()

            idx = root / "index"
            main.index(SimpleNamespace(videos=root, out=idx, fps=2))
            vid.unlink()  # Search must work independently without source video

            queries = root / "queries.json"
            q_list = [{"id": f"Q{i:02d}", "text": "bright scene" if i % 2 == 0 else "missing purple elephant"}
                      for i in range(1, 21)]
            q_list[0]["id"] = "arbitrary_neg"
            q_list[1]["id"] = "arbitrary_pos"
            main.save(queries, q_list)

            out = root / "answers.json"
            main.search(SimpleNamespace(index=idx, queries=queries, out=out, threshold=0.50))
            res = json.loads(out.read_text(encoding="utf-8"))

            self.assertEqual(len(res), 20)
            self.assertEqual([r["id"] for r in res], [q["id"] for q in q_list])

            for idx_q, r in enumerate(res):
                if idx_q % 2 == 1:
                    self.assertEqual(r["status"], "FOUND")
                    self.assertEqual(set(r.keys()), {"id", "status", "video_id", "time_s", "score"})
                    self.assertEqual(r["video_id"], "clip")
                    self.assertGreaterEqual(r["score"], 0.50)
                else:
                    self.assertEqual(r["status"], "NOT_FOUND")
                    self.assertEqual(set(r.keys()), {"id", "status"})
            self.assertTrue((root / "reports/contact_sheet.png").is_file())
