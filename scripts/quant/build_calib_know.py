"""Control calibration text with NO maths: ARC-Challenge train + HellaSwag train only.

Tests whether the imatrix accuracy gain on GSM8K/MGSM (docs/QUANT_RECIPES.md) needs in-domain
maths text (calib_en/calib_ml contain GSM8K-train worked solutions) or comes from any calibration.
Writes data/quant/calib_know.txt with enough text for 64 chunks of 512 tokens.
"""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(__file__))
from build_texts import OUT, arc_text, arrow, hellaswag_text  # noqa: E402

SEED = 20261202
N_ARC = 1000  # ARC-Challenge train has 1119 rows
N_HS = 500


def main():
    rng = random.Random(SEED)
    arc = arrow("allenai___ai2_arc/ARC-Challenge/*/*/ai2_arc-train.arrow")
    hs = arrow("Rowan___hellaswag/default/*/*/hellaswag-train.arrow")
    docs = [arc_text(r) for r in rng.sample(arc, N_ARC)] + [hellaswag_text(r) for r in rng.sample(hs, N_HS)]
    rng.shuffle(docs)
    path = os.path.join(OUT, "calib_know.txt")
    with open(path, "w") as f:
        f.write("\n\n".join(docs) + "\n")
    print(f"calib_know.txt: {len(docs)} docs, {sum(len(d) for d in docs)} chars")


if __name__ == "__main__":
    main()
