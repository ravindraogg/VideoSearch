import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

import main


class FakeEncoder:
    device = "cpu"
    revision = "fixture"

    def __init__(self, *args):
        pass

    def encode(self, *, images=None, text=None):
        if images is None:
            return np.array([[0, 1]], dtype=np.float32)
        return np.array([[1, 0] if np.asarray(im).mean() < 128 else [0, 1]
                         for im in images], dtype=np.float32)


class PipelineTest(unittest.TestCase):
    def test_invalid_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args = SimpleNamespace(videos=root, fps=2, out=root / "index")
            with self.assertRaisesRegex(ValueError, "supported video"):
                main.index(args)
            (root / "broken.mp4").write_bytes(b"invalid")
            with patch("main.Encoder", FakeEncoder), self.assertRaisesRegex(ValueError, "frame rate"):
                main.index(args)
            self.assertFalse(args.out.exists())
            self.assertEqual(list(root.glob("*.partial")), [])
            with self.assertRaises(FileNotFoundError):
                main.search(SimpleNamespace(index=args.out))

    @patch("main.Encoder", FakeEncoder)
    def test_index_then_search_with_source_removed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            video = root / "unseen.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (48, 32))
            for i in range(13):
                writer.write(np.full((32, 48, 3), 255 if i == 12 else 0, np.uint8))
            writer.release()
            idx = root / "index"
            main.index(SimpleNamespace(videos=root, out=idx, fps=2))
            video.unlink()
            manifest = json.loads((idx / "manifest.json").read_text())
            np.testing.assert_allclose([r["time_s"] for r in manifest["frames"]], [0, .5, 1, 1.2])
            np.testing.assert_allclose(np.linalg.norm(np.load(idx / "embeddings.npy"), axis=1), 1)
            queries = root / "queries.json"
            main.save(queries, [dict(id=i, text="bright") for i in ["z", "a"]])
            answers = root / "answers.json"
            main.search(SimpleNamespace(index=idx, queries=queries, out=answers))
            result = json.loads(answers.read_text())
            self.assertEqual([a["id"] for a in result], ["z", "a"])
            for a in result:
                self.assertEqual(a["video_id"], "unseen")
                self.assertAlmostEqual(a["time_s"], 1.2)
                self.assertEqual(a["score"], 1)
            self.assertTrue((root / "reports/contact_sheet.png").is_file())
