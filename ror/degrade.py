"""Real-world image damage for U2: what images go through when they are shared online or re-photographed."""
import functools
import random
import zlib
from io import BytesIO

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from ror.config import EQUAL_FORMAT_QUALITY, FORMAT_AUDIT, SHARED_QUALITY, SHARED_SCALE


def jpeg(img, quality):
    buffer = BytesIO()
    img.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def shrink(img, factor):
    w, h = img.size
    return img.resize((max(1, round(w * factor)), max(1, round(h * factor))), Image.BICUBIC)


def shared(img):
    """The test's "shared" condition, as a messaging app does it: half size, then JPEG 75."""
    return jpeg(shrink(img, SHARED_SCALE), SHARED_QUALITY)


def rescale(img, factor):
    """Shrink and enlarge back: detail is lost but the size is unchanged."""
    return shrink(img, factor).resize(img.size, Image.BICUBIC)


def downsize(img, short_side):
    """Shrink so the shorter side is at most short_side, as sharing apps do. Never enlarges."""
    factor = short_side / min(img.size)
    return shrink(img, factor) if factor < 1 else img


def blur(img, sigma):
    return img.filter(ImageFilter.GaussianBlur(sigma))


def noise(img, sigma):
    # Drawn from Python's random module, which PyTorch seeds separately in every DataLoader worker.
    rng = np.random.default_rng(random.getrandbits(32))
    pixels = np.asarray(img, dtype=np.float32) + rng.normal(0, sigma, (img.size[1], img.size[0], 3))
    return Image.fromarray(pixels.clip(0, 255).astype(np.uint8))


def colour(img, strength):
    for enhancer in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
        img = enhancer(img).enhance(1 + random.uniform(-strength, strength))
    return img


def rephotograph(img):
    """A rough stand-in for photographing a screen: slight tilt, brightness curve, softening and sensor noise."""
    w, h = img.size
    img = img.rotate(random.uniform(-3, 3), resample=Image.BICUBIC)
    img = img.crop((round(w * 0.05), round(h * 0.05), round(w * 0.95), round(h * 0.95)))
    gamma = random.uniform(0.8, 1.2)
    img = img.point(lambda v: 255 * (v / 255) ** gamma)
    img = blur(img, random.uniform(0.5, 1.2))
    return noise(img, random.uniform(2, 6))


def share_once(img, platform_downsize):
    """One trip through a sharing app: possibly downsized, filtered or noisy, usually recompressed.

    With platform_downsize the image can stay small, so JPEG damage lands at the scale the
    detector sees. Without it (U2's first version) every shrink is undone before compression.
    """
    if platform_downsize and random.random() < 0.4:
        img = downsize(img, random.randint(128, 384))
    elif random.random() < 0.4:
        img = rescale(img, random.uniform(0.25, 0.9))
    if random.random() < 0.3:
        img = blur(img, random.uniform(0.1, 2.0))
    if random.random() < 0.3:
        img = colour(img, 0.15)
    if random.random() < 0.2:
        img = noise(img, random.uniform(1, 8))
    if random.random() < 0.7:
        img = jpeg(img, random.randint(30, 95))
    return img


def real_world(img, platform_downsize):
    """U2's training damage. A fifth of images stay untouched so the head still sees clean ones."""
    if random.random() < 0.2:
        return img
    if random.random() < 0.1:
        img = rephotograph(img)
    for _ in range(random.randint(1, 3)):
        img = share_once(img, platform_downsize)
    return img


@functools.cache
def _real_jpeg_qualities():
    """The JPEG qualities of the real test images, measured by ror.format_check audit."""
    return np.load(FORMAT_AUDIT / "real_jpeg_qualities.npy")


def matched(img, training=False):
    """Give every image exactly one JPEG pass at a quality real images have, whatever its label.

    Images that arrived as JPEG stay untouched. Any other image is re-saved once as JPEG, at a quality
    drawn from the real images' qualities: at random in training, fixed per image in tests.
    """
    if img.info.get("source_format") == "JPEG":
        return img
    qualities = _real_jpeg_qualities()
    pick = random.randrange(len(qualities)) if training else zlib.crc32(img.tobytes()) % len(qualities)
    return jpeg(img, int(qualities[pick]))


def seeded(damage):
    """The same random damage for the same image in every session: seeds from the pixels, then restores."""

    def run(img):
        seed = zlib.crc32(img.tobytes())
        python_state, numpy_state = random.getstate(), np.random.get_state()
        random.seed(seed)
        np.random.seed(seed)
        try:
            return damage(img)
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)

    return run


def u2v2(img):
    """U2 v2's training damage: equal file format, then real-world sharing."""
    return real_world(jpeg(img, EQUAL_FORMAT_QUALITY), platform_downsize=True)


def matched_equal(img, training=False):
    """U4's base image: format-matched, then saved at the equal-format quality."""
    return jpeg(matched(img, training), EQUAL_FORMAT_QUALITY)
