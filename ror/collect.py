"""Every model's results under one set of names, for the report, the statistics and the figures.

Results were written by different scripts with different file layouts; this module is the one place
that knows them. Display names follow the proposal: B, then the updates added to it.
"""
import numpy as np
import pandas as pd

from ror.config import FEATURES, GENERATORS, RESULTS, SEEDS, TRAIN_GENERATOR, TRAIN_TAG

U1_RANK = 8
UNSEEN = [g for g in GENERATORS if g != TRAIN_GENERATOR]


def _u3_name(variant):
    """The fusion chosen by validation accuracy (never by test results), e.g. "u3_gate"."""
    scores = {}
    for fusion in ["concat", "gate"]:
        logs = [RESULTS / f"trainlog_{variant}_{fusion}_seed{s}.csv" for s in SEEDS]
        if all(log.exists() for log in logs):
            scores[fusion] = np.mean([pd.read_csv(log)["val_acc"].iloc[1:].max() for log in logs])
    return f"{variant}_{max(scores, key=scores.get)}" if scores else None


def models(both_fusions=False):
    """Display name -> results model name, for the models that have results."""
    names = {"B": "retrained_sd14", "B+U2": "u2v2", "B+U1": f"u1_r{U1_RANK}", "B+U1+U2": f"u1u2_r{U1_RANK}"}
    if both_fusions:
        for variant, label in [("u3", "B+U3"), ("full", "Full")]:
            for fusion in ["concat", "gate"]:
                names[f"{label} ({fusion})"] = f"{variant}_{fusion}"
    else:
        names |= {"B+U3": _u3_name("u3"), "Full (U1+U2+U3)": _u3_name("full")}
    return {label: name for label, name in names.items() if name and _files(name)}


def _files(name):
    if name in ("retrained_sd14", "u2v2"):
        return [RESULTS / "u2.csv"] if (RESULTS / "u2.csv").exists() else []
    return sorted(RESULTS.glob(f"{name}_seed[0-9].csv")) + sorted(RESULTS.glob(f"{name}_seed[0-9]_degraded.csv"))


def results(both_fusions=False):
    """Per-generator metrics: model (display name), seed, generator, protocol, acc, real_acc, fake_acc, ap, auc."""
    frames = []
    for label, name in models(both_fusions).items():
        frame = pd.concat([pd.read_csv(path) for path in _files(name)])
        frames.append(frame[frame["model"] == name].assign(model=label))
    return pd.concat(frames, ignore_index=True)


def predictions(label, protocol, both_fusions=False):
    """{generator: (rows, labels, probs [seeds, images])}: every seed's P(AI) for the same test images."""
    name = models(both_fusions)[label]
    out = {}
    for generator in GENERATORS:
        per_seed = [_seed_predictions(name, seed, generator, protocol) for seed in SEEDS]
        rows, labels, _ = per_seed[0]
        for r, _, _ in per_seed[1:]:
            assert (r == rows).all(), f"{label}: seeds were tested on different images"
        out[generator] = (rows, labels, np.stack([p for _, _, p in per_seed]))
    return out


def _seed_predictions(name, seed, generator, protocol):
    clean = protocol == "resize"
    if name in ("retrained_sd14", "u2v2"):  # ror.u2: all 2,000 + 2,000 images, in the frozen feature files' order
        probs = np.load(RESULTS / f"probs_u2_{name}_seed{seed}.npz")
        rows = np.load(FEATURES / f"test_{generator}.npz")["row"]
        return rows, probs[f"{generator}/label"], probs[f"{generator}/{protocol}"]
    if name.startswith(("u1_r", "u1u2_r")):  # ror.u1: rows are in the run's own feature files
        run = f"{name}_seed{seed}" + ("" if clean else "_degraded")
        probs = np.load(RESULTS / f"probs_{run}_{name}_seed{seed}.npz")
        rows = np.load(FEATURES / f"test_{generator}{TRAIN_TAG}_{name}_seed{seed}{'' if clean else '_degraded'}.npz")["row"]
        return rows, probs[f"{generator}/label"], probs[f"{generator}/{protocol}"]
    probs = np.load(RESULTS / f"probs_{name}_seed{seed}.npz")  # ror.u3 stores rows itself
    return probs[f"{generator}/{protocol}_row"], probs[f"{generator}/{protocol}_label"], probs[f"{generator}/{protocol}"]


def training_logs(name):
    """{seed: training log} for a U1 or U3 run, e.g. name="u1_r8"."""
    return {s: pd.read_csv(RESULTS / f"trainlog_{name}_seed{s}.csv") for s in SEEDS
            if (RESULTS / f"trainlog_{name}_seed{s}.csv").exists()}


# Final delivery names. Codes are the internal names in file names (ror.zoo); the factors are the three
# updates (LoRA, sharing augmentation, noise branch) of the 2 x 2 x 2 design.
FINAL = {
    # variant: (display name, short label, Milestone 2 code, (lora, aug, noise))
    "retrained_sd14": ("Frozen CLIP", "Frozen", "B", (0, 0, "none")),
    "u2v2": ("Frozen CLIP + Sharing Aug", "Frozen+Aug", "B+U2", (0, 1, "none")),
    "u3": ("Frozen CLIP + Noise", "Frozen+Noise", "B+U3", (0, 0, "noise")),
    "u2u3": ("Frozen CLIP + Sharing Aug + Noise", "Frozen+Aug+Noise", "B+U2+U3", (0, 1, "noise")),
    "u4a1": ("Frozen CLIP + Sharing Aug + Noise, format-matched", "A1", "new", (0, 1, "robust")),
    "u4a2": ("Frozen CLIP + Sharing Aug + Noise, format-matched + consistency", "A2", "new", (0, 1, "robust")),
    "u4f": ("Frozen CLIP + Sharing Aug + Robust Noise", "Frozen+Aug+RNoise", "new", (0, 1, "robust")),
    "u1_r8": ("LoRA CLIP", "LoRA", "B+U1", (1, 0, "none")),
    "u1u2_r8": ("LoRA CLIP + Sharing Aug", "LoRA+Aug", "B+U1+U2", (1, 1, "none")),
    "u1u3": ("LoRA CLIP + Noise", "LoRA+Noise", "B+U1+U3", (1, 0, "noise")),
    "full": ("LoRA CLIP + Sharing Aug + Noise", "LoRA+Aug+Noise", "Full", (1, 1, "noise")),
    "u4l": ("LoRA CLIP + Sharing Aug + Robust Noise", "LoRA+Aug+RNoise", "new", (1, 1, "robust")),
}


def final_models():
    """Display name -> (model code, factors) for every trained model; each noise variant with its validation-chosen fusion."""
    from ror import zoo

    trained, out = zoo.codes(), {}
    for variant, (display, _, _, factors) in FINAL.items():
        code = _u3_name(variant) if variant in zoo.FUSIONS else variant
        if code in trained:
            out[display] = (code, factors)
    return out
