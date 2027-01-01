from pathlib import Path
from textwrap import wrap

from PIL import Image, ImageDraw, ImageFont, ImageOps


def contact_sheet(rows, path):
    canvas = Image.new("RGB", (900, max(1, len(rows)) * 228), "#f4f6f8")
    draw = ImageDraw.Draw(canvas)
    title = ImageFont.load_default(size=24)
    body = ImageFont.load_default(size=20)
    for i, (answer, text, preview) in enumerate(rows):
        y = i * 228
        if preview is not None:
            with Image.open(preview) as im:
                canvas.paste(ImageOps.contain(im, (382, 212)), (8, y+8))
        else:
            draw.rectangle((8, y+8, 390, y+220), fill="#dfe4ea", outline="#b2bec3")
            draw.text((135, y+102), "NOT_FOUND", font=title, fill="#636e72")
        draw.text((408, y+12), str(answer["id"]), font=title, fill="#173956")
        draw.multiline_text((408, y+50), "\n".join(wrap(text, 42)), font=body, fill="#18232d")
        detail = (f'{answer["video_id"]}   {answer["time_s"]:.3f} s   cosine {answer["score"]:.4f}'
                  if answer.get("status") != "NOT_FOUND" else "NOT_FOUND (rejected)")
        draw.text((408, y+185), detail, font=body, fill="#173956")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
