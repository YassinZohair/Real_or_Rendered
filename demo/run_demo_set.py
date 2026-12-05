"""Score every demo image with Frozen CLIP and the final model, as given and after simulated sharing.

    python demo/run_demo_set.py            print the table the app shows; save it to demo/demo_set.csv and
                                           results/demo_set.csv (the input of figure F30)
    python demo/run_demo_set.py --check    score everything again and compare with demo/demo_set.csv

The recorded demo and the live demo must show exactly the same numbers. Run this before recording, and run it
with --check before the live talk: it must report no differences.
"""
import argparse
import time
from io import StringIO

import pandas as pd
from PIL import Image

from common import REPO, RESULTS, images, load_detectors, models
from ror.predict import CUES

SAVED = REPO / "demo" / "demo_set.csv"
DECIMALS = 4


def score_all():
    detectors = load_detectors()
    names = dict((code, label) for label, code in models())
    rows, started = [], time.time()
    for path in images():
        img = Image.open(path)
        for code, detector in detectors.items():
            for condition, shared in (("as given", False), ("shared", True)):
                r = detector(img, shared=shared)
                rows.append({"image": path.name, "model": names[code], "code": code, "condition": condition,
                             "p_ai": round(r.p, DECIMALS), "verdict": r.verdict, "confidence": r.confidence,
                             "cutoff": round(r.cutoff, DECIMALS),
                             "gate": None if r.gate is None else round(r.gate, DECIMALS)}
                            | {f"cue_{c.replace(' ', '_')}": None if r.cues is None else round(v, DECIMALS)
                               for c, v in zip(CUES, r.cues or [None] * len(CUES))})
    n = len(images()) * len(detectors) * 2
    print(f"{n} scores in {time.time() - started:.1f} s ({(time.time() - started) / max(n, 1):.2f} s each)")
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="compare with the saved table instead of saving")
    args = parser.parse_args()
    if not images():
        raise SystemExit("no images in demo/images (jpg, jpeg, png or webp)")
    table = score_all()
    pd.set_option("display.width", 200)
    print(table[["image", "model", "condition", "p_ai", "verdict", "confidence", "gate"]].to_string(index=False))
    if args.check:
        saved = pd.read_csv(SAVED)
        now = pd.read_csv(StringIO(table.to_csv(index=False)))  # the table exactly as it would be saved
        if not saved.equals(now):
            merged = saved.merge(now, on=["image", "code", "condition"], suffixes=("_saved", "_now"), how="outer")
            diff = merged[merged.p_ai_saved != merged.p_ai_now]
            print(f"\nDIFFERENT from {SAVED.name}:\n" + diff[["image", "code", "condition", "p_ai_saved", "p_ai_now"]].to_string(index=False))
            raise SystemExit(1)
        print(f"\nidentical to {SAVED.name}: the live demo will show the recorded numbers")
        return
    table.to_csv(SAVED, index=False)
    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / "demo_set.csv", index=False)
    print(f"\nsaved to {SAVED} and {RESULTS / 'demo_set.csv'}")


if __name__ == "__main__":
    main()
