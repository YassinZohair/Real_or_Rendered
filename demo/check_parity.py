"""Does the demo score an image exactly as our tests did? Compares ror.predict with the saved test predictions.

    python demo/check_parity.py --generators BigGAN glide --per-generator 5

For each model the demo uses, picks test images from the saved predictions (results/preds/<model>/, seed 0,
clean and shared conditions), decodes them from the GenImage shards as the test loader did, scores them with
ror.predict.Detector (the demo's code path, with sharing applied by the demo) and compares P(AI).
Only floating-point differences are expected (half precision on different GPUs), so every difference must stay
below TOLERANCE. Downloads only the test shards of the generators named (BigGAN 1 GB, GLIDE 1.3 GB).
"""
import argparse
from io import BytesIO

import numpy as np
from huggingface_hub import snapshot_download
from PIL import Image

from common import SEED, models
from ror import data
from ror.config import DATA, HF_REPO, RESULTS
from ror.predict import Detector

TOLERANCE = 0.01
CONDITIONS = {"resize": False, "shared": True}  # saved test condition -> apply the demo's sharing first


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--generators", nargs="+", default=["BigGAN", "glide"])
    parser.add_argument("--per-generator", type=int, default=5)
    args = parser.parse_args()
    snapshot_download(HF_REPO, repo_type="dataset", local_dir=DATA,
                      allow_patterns=[f"data/test/{g}/*.arrow" for g in args.generators])
    rng = np.random.default_rng(0)
    worst = 0.0
    for label, code in models():
        detector = Detector(code, SEED)
        for protocol, shared in CONDITIONS.items():
            saved = np.load(RESULTS / "preds" / code / f"genimage__{protocol}__seed{SEED}.npz")
            for g in args.generators:
                images = data.open_table(data.shard_paths("test", g)).column("image")
                picks = rng.choice(len(saved[f"{g}/row"]), args.per_generator, replace=False)
                for i in picks:
                    row, expected = int(saved[f"{g}/row"][i]), float(saved[f"{g}/p"][i])
                    img = Image.open(BytesIO(images[row].as_py())).convert("RGB")
                    got = detector(img, shared=shared).p
                    worst = max(worst, abs(got - expected))
                    flag = "" if abs(got - expected) < TOLERANCE else "   <-- MISMATCH"
                    print(f"{label:24s} {protocol:6s} {g:8s} row {row:5d}  test {expected:.4f}  demo {got:.4f}{flag}")
    print(f"\nlargest difference {worst:.4f} (tolerance {TOLERANCE})")
    if worst >= TOLERANCE:
        raise SystemExit("the demo does NOT reproduce the test predictions")
    print("the demo reproduces the saved test predictions")


if __name__ == "__main__":
    main()
