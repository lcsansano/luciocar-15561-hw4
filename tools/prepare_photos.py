"""Prepare the organizer's party photos for the webpage.

Run by the organizer only (the originals in pictures/ are never published):
    .venv/bin/python tools/prepare_photos.py

For each photo: crop, scale to web size, optionally blur (off by default,
the student chose sharp photos), and save as a new JPEG WITHOUT any
metadata (camera, editing software, dates) under a neutral file name in
docs/img/.
"""

from pathlib import Path

from PIL import Image, ImageEnhance, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "pictures"
OUT = ROOT / "docs" / "img"

# Originals are read in file-name order and published as night-1.jpg,
# night-2.jpg, ... Original file names are never written anywhere public.
# Crop box per photo, as fractions (left, top, right, bottom).
CROPS = [(0.0, 0.0, 1.0, 1.0), (0.24, 0.10, 1.0, 0.80)]  # photo 2: wall cropped out
BLURS = [0, 0]  # student's choice: photos shown sharp, not blurred
WIDTH = 1600
BLUR_RADIUS = 9       # at 1600 px wide: lights and crowd stay visible, faces do not
BRIGHTNESS = 1.0


def process(src, dst, box, blur=BLUR_RADIUS):
    """Crop, resize, blur, darken and save one photo without metadata.

    Args:
        src (pathlib.Path): Original photo.
        dst (pathlib.Path): Output JPEG path.
        box (tuple[float, float, float, float]): Crop as fractions
            (left, top, right, bottom).
        blur (float): Gaussian blur radius in pixels.

    Returns:
        None.
    """
    img = Image.open(src).convert("RGB")
    w, h = img.size
    img = img.crop((int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)))
    img = img.resize((WIDTH, int(img.height * WIDTH / img.width)), Image.LANCZOS)
    if blur > 0:
        img = img.filter(ImageFilter.GaussianBlur(blur))
    img = ImageEnhance.Brightness(img).enhance(BRIGHTNESS)
    img = ImageEnhance.Color(img).enhance(1.1)
    clean = Image.new("RGB", img.size)          # fresh image = no EXIF/XMP carried over
    clean.paste(img)
    clean.save(dst, "JPEG", quality=78, optimize=True, progressive=True)


def main():
    """Process every JPEG in pictures/ (file-name order).

    Returns:
        None.
    """
    OUT.mkdir(parents=True, exist_ok=True)
    originals = sorted(SRC.glob("*.jpg"))
    for i, src in enumerate(originals):
        box = CROPS[i] if i < len(CROPS) else (0.0, 0.0, 1.0, 1.0)
        out_name = f"night-{i + 1}.jpg"
        blur = BLURS[i] if i < len(BLURS) else BLUR_RADIUS
        process(src, OUT / out_name, box, blur)
        print(f"wrote docs/img/{out_name}")


if __name__ == "__main__":
    main()
