"""Draw the app icon (a ghost turning to dust) and save it for macOS and Windows."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent
S = 2048  # drawn at double size, then scaled down


def draw() -> Image.Image:
    rng = np.random.default_rng(11)
    y = np.linspace(0, 1, S)[:, None]
    top, bottom = np.array([58, 66, 104.0]), np.array([17, 19, 30.0])
    shade = (top + (bottom - top) * y)[:, None, :].repeat(S, axis=1).reshape(S, S, 3)
    tile = Image.fromarray(shade.astype(np.uint8)).convert("RGBA")

    # The ghost: a dome with a wavy hem.
    cx, r, head, hem = 930, 400, 860, 1500
    ghost = Image.new("L", (S, S), 0)
    d = ImageDraw.Draw(ghost)
    d.ellipse((cx - r, head - r, cx + r, head + r), fill=255)
    d.rectangle((cx - r, head, cx + r, hem), fill=255)
    foot = 2 * r / 3
    for i in range(3):
        x = cx - r + i * foot
        d.ellipse((x, hem - foot / 2, x + foot, hem + foot / 2), fill=255)
    for side in (-1, 1):
        d.ellipse((cx + side * 150 - 52, 800, cx + side * 150 + 52, 940), fill=0)

    # Its right side breaks up into dust that drifts away.
    solid = np.asarray(ghost, np.float32) / 255
    layer = Image.fromarray((solid * 255).astype(np.uint8))
    d = ImageDraw.Draw(layer)
    cell = 34
    for gy in range(420, 1740, cell):
        for gx in range(cx - 20, cx + r + cell, cell):
            t = (gx - (cx - 20)) / (r + 20)
            if rng.random() < t**1.5 * 1.05:
                d.rectangle((gx, gy, gx + cell - 1, gy + cell - 1), fill=0)
                if rng.random() < 0.85 and solid[min(gy, S - 1), min(gx, S - 1)] > 0:
                    drift = rng.random() ** 1.4 * 430 * t
                    x, yy = gx + 40 * t + drift, gy - drift * 0.55 + rng.normal(0, 26)
                    size = cell * (1.0 - 0.6 * drift / 430) * rng.uniform(0.55, 0.95)
                    d.rounded_rectangle((x, yy, x + size, yy + size), size / 4, fill=int(255 - 120 * drift / 430))
    glow = layer.filter(ImageFilter.GaussianBlur(60)).point(lambda v: v * 0.35)
    tile.paste(Image.new("RGBA", (S, S), (143, 180, 255, 255)), (0, 0), glow)
    tile.paste(Image.new("RGBA", (S, S), (240, 244, 255, 255)), (0, 0), layer)

    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle((200, 200, S - 200, S - 200), 370, fill=255)
    out = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    out.paste(tile, (0, 0), mask)
    return out.resize((1024, 1024), Image.LANCZOS)


if __name__ == "__main__":
    icon = draw()
    icon.save(HERE / "icon.png")
    icon.save(HERE / "Dustout.icns")
    trimmed = icon.crop((92, 92, 932, 932))  # Windows icons fill their square
    trimmed.save(HERE / "Dustout.ico", sizes=[(n, n) for n in (16, 24, 32, 48, 64, 128, 256)])
