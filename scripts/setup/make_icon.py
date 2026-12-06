"""Generate the app icon.

The mark is the product in miniature: a frame (the image) and an arrow
(the bridge to text). Drawn at 4x and downsampled so the rounded corners and
the arrow stay crisp at 16 px.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "apps" / "desktop" / "src-tauri" / "app-icon.png"

GREEN = (20, 101, 90, 255)
CREAM = (250, 249, 245, 255)
S = 4096


def main() -> None:
    image = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)

    # macOS-style squircle, kept inside the safe area so it never clips.
    margin = int(S * 0.075)
    draw.rounded_rectangle(
        (margin, margin, S - margin, S - margin),
        radius=int(S * 0.22),
        fill=GREEN,
    )

    stroke = int(S * 0.052)
    left = int(S * 0.245)
    top = int(S * 0.30)
    width = int(S * 0.235)
    height = int(S * 0.40)

    draw.rounded_rectangle(
        (left, top, left + width, top + height),
        radius=int(S * 0.045),
        outline=CREAM,
        width=stroke,
    )

    mid_y = top + height // 2
    arrow_x0 = left + width + int(S * 0.055)
    arrow_x1 = int(S * 0.775)
    draw.line((arrow_x0, mid_y, arrow_x1, mid_y), fill=CREAM, width=stroke)

    head = int(S * 0.085)
    draw.line(
        (arrow_x1 - head, mid_y - head, arrow_x1, mid_y),
        fill=CREAM,
        width=stroke,
    )
    draw.line(
        (arrow_x1 - head, mid_y + head, arrow_x1, mid_y),
        fill=CREAM,
        width=stroke,
    )

    image.resize((1024, 1024), Image.LANCZOS).save(OUT)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
