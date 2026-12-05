"""What the demo app and the demo-set script share: which models, which images, and how they are loaded.

Both compare Frozen CLIP (our reproduction of the published UnivFD detector) with the final model chosen on
validation (results/final_model.json), seed 0, each at its own clean-validation cutoff.
"""
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from ror.config import RESULTS  # noqa: E402

SEED = 0
BASELINE = "retrained_sd14"
IMAGES = Path(os.environ.get("ROR_DEMO_IMAGES", REPO / "demo" / "images"))
SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def final_code():
    return json.loads((RESULTS / "final_model.json").read_text())["code"]


def models():
    """(label, code) in display order: the baseline first, then the final model."""
    return [("Frozen CLIP (baseline)", BASELINE), ("Final model", final_code())]


def images():
    """The fixed demo images, sorted by name (export HEIC photos as JPEG first)."""
    if not IMAGES.exists():
        return []
    return sorted(p for p in IMAGES.iterdir() if p.suffix.lower() in SUFFIXES)


def load_detectors():
    from ror.predict import Detector

    return {code: Detector(code, SEED) for _, code in models()}
