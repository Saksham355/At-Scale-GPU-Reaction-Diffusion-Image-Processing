#!/usr/bin/env python3
"""Create reproducible, self-generated grayscale images for the batch demo."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate large input images")
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output-dir", type=Path, default=Path("data/inputs"))
    options = parser.parse_args()
    if options.count < 20 or options.size < 512:
        parser.error("batch dataset requires at least 20 images of at least 512x512")
    options.output_dir.mkdir(parents=True, exist_ok=True)

    for index in range(options.count):
        generator = random.Random(options.seed + index)
        image = Image.new("L", (options.size, options.size), 0)
        draw = ImageDraw.Draw(image)
        for _ in range(45):
            x = generator.randrange(options.size)
            y = generator.randrange(options.size)
            radius = generator.randrange(12, 55)
            brightness = generator.randrange(170, 256)
            line_width = generator.randrange(4, 11)
            draw.ellipse((x - radius, y - radius, x + radius, y + radius),
                         outline=brightness, width=line_width)
        for _ in range(15):
            x1, y1 = generator.randrange(options.size), generator.randrange(options.size)
            x2 = max(0, min(options.size - 1, x1 + generator.randrange(-110, 111)))
            y2 = max(0, min(options.size - 1, y1 + generator.randrange(-110, 111)))
            draw.line((x1, y1, x2, y2), fill=generator.randrange(170, 256),
                      width=generator.randrange(3, 9))
        path = options.output_dir / f"pattern_{index + 1:02d}.png"
        image.save(path)
        print(path)

    print(f"Generated {options.count} images at {options.size}x{options.size}")


if __name__ == "__main__":
    main()
