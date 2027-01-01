import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

import main
from src.video_processor import frame_regions


class CenterCropBiasEncoder:
    """Mock encoder that simulates global center-crop blindness to far-left objects."""

    device = "cpu"
    revision = "fixture-stage2"

    def __init__(self, *args):
        pass

    def encode(self, *, images=None, text=None):
        if images is None:
            return np.array([[1.0, 0.0]], dtype=np.float32)
        out = []
        for im in images:
            w, h = im.size
            arr = np.asarray(im)
            if w > h:
                # Simulate CLIP center-crop discarding peripheral x < 420 and x > 1500
                left = (w - h) // 2
                arr = arr[:, left:left + h]
            # Target signature: bright red channel (R - B)
            score_target = float(arr[:, :, 0].mean() - arr[:, :, 2].mean())
            if score_target > 5.0:
                out.append([1.0, 0.0])
            elif arr[:, :, 2].mean() > 5.0:
                out.append([0.3, float(np.sqrt(1.0 - 0.09))])
            else:
                out.append([0.0, 1.0])
        return np.array(out, dtype=np.float32)


class Stage2RegionalTest(unittest.TestCase):
    def test_frame_regions_cover_all_aspect_ratios(self):
        for w, h, expected_ids in [
            (1920, 1080, ["global", "left", "right"]),
            (1920, 1072, ["global", "left", "right"]),
            (1080, 1920, ["global", "top", "bottom"]),
            (512, 512, ["global"]),
        ]:
            regions = frame_regions(Image.new("RGB", (w, h)))
            self.assertEqual([r[0] for r in regions], expected_ids)
            if w != h:
                covered = np.zeros((h, w), dtype=bool)
                for rid, (x0, y0, x1, y1), crop in regions:
                    if rid == "global":
                        continue
                    self.assertEqual(crop.size, (x1 - x0, y1 - y0))
                    self.assertEqual(crop.size[0], crop.size[1])
                    covered[y0:y1, x0:x1] = True
                self.assertTrue(covered.all(), f"Uncovered pixels for {(w, h)}")

    @patch("main.Encoder", CenterCropBiasEncoder)
    def test_peripheral_object_recovered_via_regional_crop(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            vid = root / "gym.avi"
            writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 2, (1920, 1080))
            # Frame 0 (0.0s): red target on far left (x=40..240), invisible to center crop
            f0 = np.zeros((1080, 1920, 3), dtype=np.uint8)
            f0[400:700, 40:240] = (0, 0, 255)  # BGR red
            writer.write(f0)
            # Frame 1 (0.5s): blue distractor in center (x=860..1060)
            f1 = np.zeros((1080, 1920, 3), dtype=np.uint8)
            f1[400:700, 860:1060] = (255, 0, 0)  # BGR blue
            writer.write(f1)
            writer.release()

            idx = root / "index"
            main.index(SimpleNamespace(videos=root, out=idx, fps=2))
            manifest = json.loads((idx / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(manifest["frames"]), 2)
            self.assertEqual(len(manifest["regions"]), 6)

            queries = root / "queries.json"
            main.save(queries, [{"id": "Q08", "text": "peripheral red target"}])

            out_global = root / "ans_global.json"
            main.search(SimpleNamespace(index=idx, queries=queries, out=out_global, mode="global", alpha=1.0))
            res_global = json.loads(out_global.read_text(encoding="utf-8"))[0]
            self.assertEqual(res_global["time_s"], 0.5)

            out_combined = root / "ans_combined.json"
            main.search(SimpleNamespace(index=idx, queries=queries, out=out_combined, mode="combined", alpha=0.5))
            res_combined = json.loads(out_combined.read_text(encoding="utf-8"))[0]
            self.assertEqual(res_combined["video_id"], "gym")
            self.assertEqual(res_combined["time_s"], 0.0)
