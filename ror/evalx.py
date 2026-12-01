"""Score any trained model on any test set: the one command behind every new test.

    python -m ror.evalx matched                 every model on the format-matched test
    python -m ror.evalx genimage_val            every model on the SD v1.4 validation images
    python -m ror.evalx genimage --only u4f     a new model on the clean and damaged GenImage tests

CLIP features are cached per CLIP (frozen, or one LoRA run), crops per test set, predictions per model.
Finished files are skipped, so an interrupted run continues where it stopped.
"""
import argparse
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn.utils import parametrize

from ror import data, patches, preds, zoo
from ror.config import (
    CHECKPOINTS,
    DAMAGED_PER_CLASS,
    FEATURES,
    GENERATORS,
    SAMPLE_SEED,
    SEEDS,
    TEST_PER_CLASS,
    TRAIN_GENERATOR,
    TRAIN_TAG,
)
from ror.features import Job, cache, feature_path, load_univfd
from ror.views import DEGRADED_TEST_VIEWS


@dataclass
class Part:
    """Test conditions that share images and cached files. protocols: name -> (CLIP view, crop view)."""

    split: str
    generators: list
    protocols: dict
    per_class: int | None
    tag: str
    rows: str | None = None


TESTSETS = {
    "genimage": [
        Part("test", GENERATORS, {"resize": ("resize", "clean")}, TEST_PER_CLASS, ""),
        Part("test", GENERATORS, {v: (v, v) for v in DEGRADED_TEST_VIEWS}, DAMAGED_PER_CLASS, "_degraded"),
    ],
    "matched": [Part("test", GENERATORS, {"matched": ("matched", "matched")}, DAMAGED_PER_CLASS, "_matched")],
    "genimage_val": [
        Part(
            "train",
            [TRAIN_GENERATOR],
            {"resize": ("resize", "clean")} | {v: (v, v) for v in ("shared", "val_u2v2", "robust_val")},
            None,
            "_val",
            "val",
        )
    ],
}


def clip_tag(backbone, seed, part):
    """Tag of the CLIP feature files. Training files get the training-size tag from feature_path."""
    if backbone is None:
        return part.tag
    size_tag = "" if part.split == "train" else TRAIN_TAG
    return f"{size_tag}_{backbone}_seed{seed}{part.tag}"


def ensure_features(backbone, seed, part):
    tag = clip_tag(backbone, seed, part)
    missing = [g for g in part.generators if not feature_path(part.split, g, tag).exists()]
    if not missing:
        return
    from ror.u1 import load_u1

    FEATURES.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SAMPLE_SEED)
    model = load_univfd() if backbone is None else load_u1(CHECKPOINTS / f"{backbone}_seed{seed}.pt")
    views = {clip_view: 1 for clip_view, _ in part.protocols.values()}
    with parametrize.cached():
        for generator in missing:
            cache(model, Job(part.split, [generator], views, part.per_class, tag, part.rows), generator)


def ensure_crops(part):
    views = {crop_view: 1 for _, crop_view in part.protocols.values()}
    for generator in part.generators:
        patches.cache(Job(part.split, [generator], views, part.per_class, part.tag, part.rows), generator)


def positions(have, want):
    idx = np.searchsorted(have, want)
    assert (have[np.minimum(idx, len(have) - 1)] == want).all(), "cached sets hold different images"
    return idx


def run(code, seed, testset):
    todo = [
        (part, [p for p in part.protocols if not preds.path(code, testset, p, seed).exists()])
        for part in TESTSETS[testset]
    ]
    scorer = None
    for part, protocols in todo:
        if not protocols:
            continue
        backbone = zoo.backbone(code)
        ensure_features(backbone, seed, part)
        if zoo.needs_crops(code):
            ensure_crops(part)
        scorer = scorer or zoo.Scorer(code, seed)
        tag = clip_tag(backbone, seed, part)
        for protocol in protocols:
            clip_view, crop_view = part.protocols[protocol]
            arrays = {}
            for generator in part.generators:
                with np.load(feature_path(part.split, generator, tag)) as cached:
                    rows, labels, feats = cached["row"], cached["label"], cached[clip_view]
                # The frozen damaged features hold 2,000 + 2,000 images; keep the subset every model is scored on.
                all_labels, _ = data.read_index(part.split, generator)
                want = data.select_rows(all_labels, part.per_class, part.rows)
                take = positions(rows, want)
                crops = None
                if zoo.needs_crops(code):
                    crop_rows, crops = patches.load(part.split, generator, part.tag, crop_view)
                    assert (crop_rows == want).all(), "crops hold different images"
                p, gate, cues = scorer.predict(feats[take], crops)
                arrays |= {f"{generator}/row": want, f"{generator}/label": labels[take], f"{generator}/p": p}
                if gate is not None:
                    arrays[f"{generator}/gate"] = gate
                if cues is not None:
                    arrays[f"{generator}/cues"] = cues
            preds.write(code, testset, protocol, seed, arrays)
    print(f"{code} seed {seed} on {testset}: " + ("scored" if scorer else "done already"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("testset", choices=list(TESTSETS))
    parser.add_argument("--only", nargs="*", help="model codes (default: every trained model)")
    args = parser.parse_args()
    for code in args.only or zoo.codes():
        for seed in SEEDS:
            run(code, seed, args.testset)


if __name__ == "__main__":
    main()
