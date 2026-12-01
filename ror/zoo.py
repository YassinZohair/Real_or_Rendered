"""Every trained model under one interface: which CLIP it reads, whether it needs crops, how to score it.

Codes are the internal names used in file names; display names are in ror.collect.
A model is loaded with load(code, seed) and scored on cached CLIP features (and crops for noise models).
"""
import json

import numpy as np
import torch

from ror.config import CHECKPOINTS, RESULTS, SEEDS
from ror.device import DEVICE, autocast
from ror.head import load_head, new_head

HEADS = ["retrained_sd14", "u2v2"]
LORA = ["u1_r8", "u1u2_r8"]
FUSIONS = {"u3": None, "u2u3": None, "u1u3": "u1_r8", "full": "u1u2_r8"}  # variant -> LoRA run
# U4 models -> (backbone, gate type). u4a1 fixes lambda at 0; the others use the lambda chosen on validation.
U4 = {"u4a1": (None, "plain"), "u4a2": (None, "plain"), "u4f": (None, "cue"), "u4l": ("u1u2_r8", "cue")}
LAMBDA_FILE = RESULTS / "u4_lambda.json"


def codes():
    """Every model code that has all its checkpoints, in display order."""
    fusion = [f"{v}_{f}" for v in FUSIONS for f in ("concat", "gate")]
    every = HEADS + LORA + fusion + list(U4)
    return [c for c in every if all(checkpoint(c, s) is not None and checkpoint(c, s).exists() for s in SEEDS)]


def backbone(code):
    """The LoRA run the model's CLIP comes from, or None for frozen CLIP."""
    if code in LORA:
        return code
    if code in U4:
        return U4[code][0]
    return FUSIONS.get(code.rsplit("_", 1)[0])


def needs_crops(code):
    return code not in HEADS + LORA


def u4_run(code):
    """The training run behind a U4 code, e.g. u4f_cue_lam0.5 (None until lambda is chosen)."""
    base, gate = U4[code]
    if code == "u4a1":
        lam = 0.0
    elif LAMBDA_FILE.exists():
        lam = json.loads(LAMBDA_FILE.read_text())["lambda"]
    else:
        return None
    return u4_name(base, gate, lam)


def u4_name(base, gate, lam):
    return f"{'u4l' if base else 'u4f'}_{gate}_lam{lam:g}"


def checkpoint(code, seed):
    if code in HEADS:
        return CHECKPOINTS / f"{code}_seed{seed}.pth"
    if code in U4:
        run = u4_run(code)
        return run and CHECKPOINTS / f"{run}_seed{seed}.pt"
    return CHECKPOINTS / f"{code}_seed{seed}.pt"


class Scorer:
    """predict(clip_features, crops) -> (P(AI), gate, cues); gate and cues are None where a model has none."""

    def __init__(self, code, seed):
        path = checkpoint(code, seed)
        self.code = code
        if code in HEADS:
            self.model = load_head(path)
        elif code in LORA:
            self.model = new_head()
            self.model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["head"])
            self.model.to(DEVICE)
        else:
            self.model = _fusion(code, path)
        self.model.eval()

    @torch.no_grad()
    def predict(self, clip_features, crops=None, batch_size=256):
        n, out = len(clip_features), {"p": [], "gate": [], "cues": []}
        for start in range(0, n, batch_size):
            c = torch.as_tensor(clip_features[start : start + batch_size]).float().to(DEVICE)
            if crops is None:
                out["p"].append(torch.sigmoid(self.model(c).squeeze(1)).cpu())
                continue
            x = torch.from_numpy(np.array(crops[start : start + batch_size])).to(DEVICE)
            with autocast():
                result = self.model(c, x)
            out["p"].append(torch.sigmoid(result[0].float()).cpu())
            out["gate"].append(result[1].float().cpu())
            if len(result) > 2 and result[2] is not None:
                out["cues"].append(result[2].float().cpu())
        return tuple(torch.cat(out[k]).numpy() if out[k] else None for k in ("p", "gate", "cues"))


def _fusion(code, path):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    head = {k.removeprefix("clip_head."): v for k, v in saved["state"].items() if k.startswith("clip_head.")}
    if code in U4:
        from ror.robust import RobustFusion

        model = RobustFusion(head, saved["gate"])
    else:
        from ror.noise import FusionModel

        model = FusionModel(saved["fusion"], head)
    model.load_state_dict(saved["state"])
    return model.to(DEVICE)
