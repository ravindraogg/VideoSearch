"""Run from the project root after the two assessment commands."""
import json
from pathlib import Path

import numpy as np
from PIL import Image


def read(file):
    return json.loads(Path(file).read_text(encoding="utf-8"))


if __name__ == "__main__":
    manifest = read("index/manifest.json")
    videos = manifest["videos"]
    rows = manifest["frames"]
    vectors = np.load("index/embeddings.npy", allow_pickle=False)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    assert len(rows) == len(vectors)
    assert set(videos) == {r["video_id"] for r in rows}
    for video_id, video in videos.items():
        clip = [r for r in rows if r["video_id"] == video_id]
        assert video["decoded_frames"] == video["declared_frames"]
        assert clip[0]["frame"] == 0 and clip[-1]["frame"] == video["decoded_frames"] - 1
        assert np.all(np.diff([r["time_s"] for r in clip]) > 0)
        assert all(0 <= r["time_s"] < video["duration_s"] for r in clip)
    answers = read("answers.json")
    assert [a["id"] for a in answers] == [q["id"] for q in read("queries.json")]
    positions = {(r["video_id"], r["time_s"]): r for r in rows}
    for answer in answers:
        assert answer["status"] == "FOUND" and -1.00001 <= answer["score"] <= 1.00001
        row = positions[answer["video_id"], answer["time_s"]]
        with Image.open(Path("index") / row["preview"]) as preview:
            preview.verify()
    with Image.open("reports/contact_sheet.png") as sheet:
        sheet.verify()
    print(f"Validated {len(videos)} videos, {len(rows)} vectors and {len(answers)} ordered answers.")
