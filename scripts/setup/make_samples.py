"""Generate the bundled sample images (no downloads, no personal data).

Run:  .venv/bin/python ../scripts/setup/make_samples.py
Outputs into samples/input/.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "samples" / "input"
OUT.mkdir(parents=True, exist_ok=True)

REG = "/System/Library/Fonts/Supplemental/Arial.ttf"
BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
MONO = "/System/Library/Fonts/Supplemental/Courier New.ttf"


def font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def arrow(draw: ImageDraw.ImageDraw, start, end, width=2, color=(40, 40, 40)):
    draw.line([start, end], fill=color, width=width)
    ang = math.atan2(end[1] - start[1], end[0] - start[0])
    head = 13
    for delta in (2.6, -2.6):
        draw.line(
            [
                end,
                (
                    end[0] + head * math.cos(ang + delta),
                    end[1] + head * math.sin(ang + delta),
                ),
            ],
            fill=color,
            width=width,
        )


def plant_cell_diagram() -> Image.Image:
    W, H = 1280, 900
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)

    d.text((40, 30), "Plant cell structure", font=font(BOLD, 40), fill="black")

    # cell wall (outer rounded rect) and membrane (inner)
    d.rounded_rectangle([300, 150, 1000, 800], radius=28, outline=(60, 110, 60), width=10)
    d.rounded_rectangle([318, 168, 982, 782], radius=22, outline=(120, 170, 120), width=4)

    # nucleus
    d.ellipse([600, 400, 760, 540], fill=(200, 210, 240), outline=(70, 80, 130), width=4)
    d.ellipse([640, 440, 720, 500], fill=(150, 160, 200))

    # chloroplasts
    for cx, cy in [(430, 280), (830, 330), (470, 660), (810, 640)]:
        d.ellipse([cx - 45, cy - 25, cx + 45, cy + 25], fill=(90, 160, 90))

    # vacuole
    d.rounded_rectangle([380, 380, 570, 600], radius=40, outline=(90, 130, 200), width=4)

    # Every arrow starts clear of its label and points away from it, so the
    # sample exercises the extractor rather than ambiguous geometry.
    left = [
        ("Cell wall", 200, (296, 240)),
        ("Cell membrane", 300, (314, 340)),
        ("Cytoplasm", 430, (352, 640)),
    ]
    right = [
        ("Chloroplast", 250, (878, 300)),
        ("Nucleus", 430, (766, 470)),
        ("Vacuole", 620, (578, 590)),
    ]
    lf, rf = font(REG, 30), font(REG, 30)
    for text, y, target in left:
        d.text((40, y), text, font=lf, fill="black")
        start = (40 + d.textlength(text, font=lf) + 12, y + 18)
        arrow(d, start, target)
    for text, y, target in right:
        tw = d.textlength(text, font=rf)
        d.text((1240 - tw, y), text, font=rf, fill="black")
        start = (1240 - tw - 14, y + 18)
        arrow(d, start, target)

    return img


def line_chart() -> Image.Image:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 6), dpi=130)
    x = [0, 5, 10, 15, 20, 25, 30]
    a = [12, 14, 19, 24, 27, 31, 33]
    b = [20, 21, 20, 22, 21, 23, 22]
    ax.plot(x, a, marker="o", label="Series A")
    ax.plot(x, b, marker="s", linestyle="--", label="Series B")
    ax.set_title("Mean temperature over time")
    ax.set_xlabel("Time (minutes)")
    ax.set_ylabel("Temperature (°C)")
    ax.set_xticks(x)
    ax.set_yticks([10, 20, 30])
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = OUT / "_chart_tmp.png"
    fig.savefig(path)
    plt.close(fig)
    return Image.open(path).convert("RGB")


def worksheet() -> Image.Image:
    W, H = 1000, 1300
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)

    d.text((50, 40), "Year 8 Science — Worksheet 4", font=font(BOLD, 36), fill="black")
    d.text((50, 100), "Name: ______________    Date: ________", font=font(REG, 24), fill=(60, 60, 60))
    d.line([(50, 140), (950, 140)], fill=(120, 120, 120), width=2)

    body = [
        ("1.", "Define photosynthesis in one sentence."),
        ("   a)", "Which gas is taken in?"),
        ("   b)", "Which gas is released?"),
        ("2.", "The table below shows plant growth over four weeks."),
        ("3.", "A plant cell has a cell wall, whereas an animal cell does not. Explain why."),
        ("4.", "Calculate the mean of 12, 15, 18 and 20."),
    ]
    y = 180
    for num, text in body:
        d.text((50, y), num, font=font(BOLD, 26), fill="black")
        d.text((110 if num.startswith(" ") else 100, y), text, font=font(REG, 26), fill=(20, 20, 20))
        y += 46 if not text.startswith("The table") else 40

    # table
    top = y + 10
    rows = [
        ["Week", "Height (cm)", "Leaves"],
        ["1", "4", "2"],
        ["2", "9", "3"],
        ["3", "15", "5"],
        ["4", "23", "7"],
    ]
    col_x = [80, 380, 640, 900]
    row_h = 52
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            x0, x1 = col_x[c], col_x[c + 1]
            d.rectangle([x0, top + r * row_h, x1, top + (r + 1) * row_h], outline=(80, 80, 80), width=2)
            f = font(BOLD if r == 0 else REG, 24)
            d.text((x0 + 16, top + r * row_h + 14), cell, font=f, fill="black")

    y2 = top + len(rows) * row_h + 40
    d.text((50, y2), "5.", font=font(BOLD, 26), fill="black")
    d.text((100, y2), "Sketch the growth curve from the table above.", font=font(REG, 26), fill="black")
    return img


def screenshot() -> Image.Image:
    W, H = 1100, 700
    img = Image.new("RGB", (W, H), (245, 246, 248))
    d = ImageDraw.Draw(img)

    d.rectangle([0, 0, W, 56], fill=(52, 58, 70))
    d.text((22, 16), "Terminal — local-vision-bridge", font=font(BOLD, 22), fill="white")

    lines = [
        ("$ python -m lvb.cli process samples/input/worksheet.png", (200, 200, 200)),
        ("Loading image ... ok", (170, 220, 170)),
        ("Running OCR ...", (200, 200, 200)),
        ("Traceback (most recent call last):", (240, 120, 120)),
        ('  File "lvb/cli.py", line 84, in process', (240, 150, 150)),
        ("    result = pipeline.run(path)", (240, 150, 150)),
        ("ValueError: unsupported image mode 'RGBA'", (240, 120, 120)),
        ("", (0, 0, 0)),
        ("Suggested fix: convert the image to RGB before OCR.", (200, 200, 160)),
    ]
    y = 90
    for text, color in lines:
        d.text((26, y), text, font=font(MONO, 20), fill=color)
        y += 34

    d.rectangle([640, 430, 1050, 640], fill=(255, 255, 255), outline=(200, 202, 208), width=2)
    d.text((662, 448), "Error details", font=font(BOLD, 22), fill=(30, 30, 30))
    d.text((662, 486), "Stage: 3 of 7 (OCR)", font=font(REG, 20), fill=(70, 70, 70))
    d.text((662, 516), "Code: LVB_E_IMAGE_MODE", font=font(REG, 20), fill=(70, 70, 70))
    d.rectangle([662, 560, 800, 606], fill=(56, 120, 220))
    d.text((692, 572), "Copy log", font=font(BOLD, 20), fill="white")
    d.rectangle([820, 560, 940, 606], outline=(160, 160, 170), width=2)
    d.text((850, 572), "Dismiss", font=font(REG, 20), fill=(60, 60, 60))
    return img


def main() -> None:
    items = {
        "diagram_plant_cell.png": plant_cell_diagram(),
        "chart_temperature.png": line_chart(),
        "worksheet_science.png": worksheet(),
        "screenshot_error.png": screenshot(),
    }
    for name, img in items.items():
        path = OUT / name
        img.save(path)
        print(f"wrote {path.relative_to(ROOT)}  {img.size[0]}x{img.size[1]}")
    tmp = OUT / "_chart_tmp.png"
    if tmp.exists():
        tmp.unlink()


if __name__ == "__main__":
    main()
