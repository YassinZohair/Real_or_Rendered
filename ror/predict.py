"""Score single images with any trained model: P(AI), the verdict at the model's validation cutoff, and for
noise-branch models the gate and the three compression cues.

    python -m ror.predict photo.jpg [more.png ...] [--model u4l] [--seed 0] [--shared]

Exactly the test pipeline of ror.evalx, for one image and with no cache:
- CLIP side: the "resize" view (resize to 256, centre crop 224, CLIP normalisation) through the model's own
  CLIP, frozen or with its LoRA adapters, then the model's head;
- noise side (U3/U4 models): a 128 px centre crop at the image's own resolution, as uint8 pixels (the "clean"
  crop view), mirror-padded when the image is smaller;
- the cutoff is the model's clean-validation cutoff (t_clean, ror.calibrate), never 0.5 and never a test value.
--shared applies the test's sharing damage first (ror.degrade.shared: half size, then JPEG 75); scoring the
damaged image is then identical to the "shared" test condition.

Needs ROR_OUT/checkpoints (the model's checkpoint, and its LoRA backbone's) and ROR_OUT/results
(calibration_cutoffs.csv, and u4_lambda.json for U4 models).
"""
import argparse
import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("ROR_CHECKPOINTING", "0")  # inference: no gradient checkpointing in the LoRA blocks

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.nn.utils import parametrize

from ror import degrade, zoo
from ror.config import CHECKPOINTS, RESULTS
from ror.device import DEVICE, autocast
from ror.features import load_univfd
from ror.patches import PATCH_VIEWS
from ror.views import VIEWS

DEFAULT_MODEL = "u4l"
CUES = ["blockiness", "noise level", "fine detail"]  # ror.cues: log blockiness, log SRM residual SD, log Laplacian energy
VERY_SURE = 0.9  # P(AI) above this (or below 1 - this) is "very likely"
UNSURE = 0.1  # within this distance of the cutoff is "uncertain"


@dataclass
class Result:
    p: float  # P(AI)
    cutoff: float
    gate: float | None  # how much the noise branch is used, 0 to 1 (gated models only)
    cues: list | None  # compression cues in SDs from typical training crops (U4 models only)
    crop: np.ndarray | None  # the 128 px crop the noise branch read, [128, 128, 3] uint8
    residual: np.ndarray | None  # what the fixed SRM filters see in that crop, [128, 128] uint8

    @property
    def ai(self):
        return self.p > self.cutoff

    @property
    def verdict(self):
        return "AI-generated" if self.ai else "Real"

    @property
    def confidence(self):
        if abs(self.p - self.cutoff) < UNSURE:
            return "uncertain"
        if self.p >= VERY_SURE:
            return "very likely AI"
        if self.p <= 1 - VERY_SURE:
            return "very likely real"
        return "likely AI" if self.ai else "likely real"


def validation_cutoff(code, seed):
    table = pd.read_csv(RESULTS / "calibration_cutoffs.csv")
    row = table[(table.code == code) & (table.seed == seed)]
    if row.empty:
        raise SystemExit(f"no validation cutoff for {code} seed {seed} in {RESULTS / 'calibration_cutoffs.csv'}")
    return float(row["t_clean"].iloc[0])


class Detector:
    """One trained model, loaded once; call it on PIL images."""

    def __init__(self, code=DEFAULT_MODEL, seed=0):
        self.code, self.seed = code, seed
        backbone = zoo.backbone(code)
        if backbone is None:
            self.clip = load_univfd()
        else:
            from ror.u1 import load_u1

            self.clip = load_u1(CHECKPOINTS / f"{backbone}_seed{seed}.pt").to(DEVICE)
        self.scorer = zoo.Scorer(code, seed)
        self.uses_crops = zoo.needs_crops(code)
        self.cutoff = validation_cutoff(code, seed)

    @torch.no_grad()
    def __call__(self, img, shared=False):
        img = img.convert("RGB")
        if shared:
            img = degrade.shared(img)
        x = VIEWS["resize"](img).unsqueeze(0).to(DEVICE)  # [1, 3, 224, 224]
        with parametrize.cached(), autocast():
            features = self.clip.model.encode_image(x).float().cpu().numpy()  # [1, 768]
        crop = PATCH_VIEWS["clean"](img).unsqueeze(0).numpy() if self.uses_crops else None  # [1, 3, 128, 128]
        p, gate, cues = self.scorer.predict(features, crop)
        return Result(
            p=float(p[0]),
            cutoff=self.cutoff,
            gate=None if gate is None or np.allclose(gate, 1) else float(gate[0]),
            cues=None if cues is None else [float(c) for c in cues[0]],
            crop=None if crop is None else crop[0].transpose(1, 2, 0),
            residual=None if crop is None else self._residual(crop),
        )

    def _residual(self, crop):
        """Mean absolute SRM residual over the 9 maps, stretched to 0-255 for display."""
        srm = self.scorer.model.noise.srm
        maps = srm(torch.from_numpy(crop).float().to(DEVICE)).abs().mean(1)[0].cpu().numpy()
        top = np.percentile(maps, 99.9) or 1.0
        return (np.clip(maps / top, 0, 1) * 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="a model code from ror.zoo, e.g. retrained_sd14, u4l")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--shared", action="store_true", help="apply the test's sharing damage first")
    args = parser.parse_args()

    detector = Detector(args.model, args.seed)
    print(f"model: {args.model} seed {args.seed}, cutoff {detector.cutoff:.3f}, device: {DEVICE}")
    for path in args.images:
        r = detector(Image.open(path), shared=args.shared)
        extra = f", gate {r.gate:.2f}" if r.gate is not None else ""
        print(f"{path.name}: P(AI) = {r.p:.3f} -> {r.verdict} ({r.confidence}){extra}")


if __name__ == "__main__":
    main()
