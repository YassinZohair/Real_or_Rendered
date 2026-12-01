"""One format for every model's per-image predictions.

    results/preds/<model_code>/<testset>__<protocol>__seed<s>.npz
        <generator>/row, /label, /p   (+ /gate, /cues where the model has them)

    python -m ror.preds export_m2     converts the Milestone 2 style prediction files (and B+U2+U3, B+U1+U3)

Damaged test sets always hold the 1,000 + 1,000 images every model was scored on.
"""
import sys

import numpy as np

from ror.config import GENERATORS, PREDS, RESULTS, SEEDS
from ror.views import DEGRADED_TEST_VIEWS

GENIMAGE_PROTOCOLS = ["resize"] + DEGRADED_TEST_VIEWS


def path(code, testset, protocol, seed):
    return PREDS / code / f"{testset}__{protocol}__seed{seed}.npz"


def write(code, testset, protocol, seed, arrays):
    target = path(code, testset, protocol, seed)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(target)


def load(code, testset, protocol, seed):
    """{generator: {"row", "label", "p", ...}} for one model, seed and test condition."""
    out = {}
    with np.load(path(code, testset, protocol, seed)) as saved:
        for key in saved.files:
            generator, name = key.split("/")
            out.setdefault(generator, {})[name] = saved[key]
    return out


def load_seeds(code, testset, protocol):
    """{generator: (rows, labels, probs [seeds, images])}."""
    seeds = [load(code, testset, protocol, s) for s in SEEDS]
    out = {}
    for generator in seeds[0]:
        rows = seeds[0][generator]["row"]
        assert all((s[generator]["row"] == rows).all() for s in seeds), f"{code}: seeds hold different images"
        out[generator] = (rows, seeds[0][generator]["label"], np.stack([s[generator]["p"] for s in seeds]))
    return out


def has(code, testset, protocol):
    return all(path(code, testset, protocol, s).exists() for s in SEEDS)


def _subset(generator, protocol):
    """The rows every model was scored on (the crop models define them)."""
    with np.load(RESULTS / "probs_u3_gate_seed0.npz") as reference:
        return reference[f"{generator}/{protocol}_row"]


def export_m2():
    from ror import zoo
    from ror.collect import _seed_predictions

    for code in zoo.codes():
        if code in zoo.U4:
            continue  # U4 models are scored with ror.evalx, which writes this format itself
        for protocol in GENIMAGE_PROTOCOLS:
            for seed in SEEDS:
                if path(code, "genimage", protocol, seed).exists():
                    continue
                arrays = {}
                for generator in GENERATORS:
                    rows, labels, p = _seed_predictions(code, seed, generator, protocol)
                    keep = np.isin(rows, _subset(generator, protocol))
                    entry = {"row": rows[keep], "label": labels[keep], "p": p[keep]}
                    if code.endswith("_gate"):
                        with np.load(RESULTS / f"probs_{code}_seed{seed}.npz") as saved:
                            entry["gate"] = saved[f"{generator}/{protocol}_gate"][keep]
                    arrays |= {f"{generator}/{k}": v for k, v in entry.items()}
                write(code, "genimage", protocol, seed, arrays)
        print(f"{code}: exported")


if __name__ == "__main__":
    assert sys.argv[1:] == ["export_m2"], __doc__
    export_m2()
