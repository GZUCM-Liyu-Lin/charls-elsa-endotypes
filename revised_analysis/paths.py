from pathlib import Path
import os
import argparse

for key in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[key] = "1"


def locations():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Directory with the authorized prepared inputs",
    )
    p.add_argument(
        "--out", type=Path, required=True, help="Directory for aggregate results"
    )
    args = p.parse_args()
    root = args.data.resolve(strict=True)
    out = args.out.resolve()
    if out == root or out.is_relative_to(root):
        p.error("Use an output directory outside the input tree")
    out.mkdir(exist_ok=True, parents=True)
    return (root, out)
