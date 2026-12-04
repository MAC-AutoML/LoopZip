"""Tile multi-image prompts in dataset order."""

import math

from PIL import Image, ImageDraw, ImageOps


def make_contact_sheet(image_paths: list[str], max_side: int = 3072) -> Image.Image:
    images: list[Image.Image] = []
    for path in image_paths:
        with Image.open(path) as handle:
            images.append(ImageOps.exif_transpose(handle).convert("RGB"))
    if not images:
        return Image.new("RGB", (336, 336), "white")
    if len(images) == 1:
        return images[0]

    cols = min(4, max(1, math.ceil(math.sqrt(len(images)))))
    rows = math.ceil(len(images) / cols)
    tile_w = max(192, max_side // cols)
    tile_h = max(192, max_side // rows)
    canvas = Image.new("RGB", (tile_w * cols, tile_h * rows), "white")
    draw = ImageDraw.Draw(canvas)
    for idx, image in enumerate(images):
        thumb = ImageOps.contain(image, (tile_w - 12, tile_h - 30))
        x0 = (idx % cols) * tile_w
        y0 = (idx // cols) * tile_h
        x = x0 + (tile_w - thumb.width) // 2
        y = y0 + 24 + (tile_h - 24 - thumb.height) // 2
        canvas.paste(thumb, (x, y))
        draw.text((x0 + 6, y0 + 5), f"Image {idx + 1}", fill="black")
        thumb.close()
        image.close()
    return canvas
