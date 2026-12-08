"""Verify the large-sample MNIST 5/9 (n=512) natural reversal witness (Section 6.1).

Rebuilds the three overlapping-crop raw-amplitude centered Gram operators directly
from the bundled MNIST test-set IDX files in ``code/data/mnist/`` and evaluates
all single views, two-view coalitions, and the three-view grand coalition with
exact circular-arc global 2-means readout (``circle_two_means.solve_operator``).
"""

import gzip
import itertools
import json
import os
from pathlib import Path
import struct
import sys

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"
sys.dont_write_bytecode = True

import numpy as np
from threadpoolctl import threadpool_limits

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
from circle_two_means import solve_operator  # noqa: E402

DATA_DIR = CODE_DIR / "data"
MNIST_DIR = Path(os.environ.get("COALITION_MNIST_DIR", str(DATA_DIR / "mnist")))
WITNESS_PATH = DATA_DIR / "mnist_59_witness.json"


def load_mnist_test_crops(mnist_dir: Path):
    """Load MNIST test-set 28x28 images and build three overlapping 21-column crops."""
    img_path = mnist_dir / "t10k-images-idx3-ubyte.gz"
    lbl_path = mnist_dir / "t10k-labels-idx1-ubyte.gz"
    with gzip.open(img_path, "rb") as stream:
        magic, count, height, width = struct.unpack(">4I", stream.read(16))
        assert magic == 2051 and height == width == 28
        images = np.frombuffer(stream.read(), dtype=np.uint8).reshape(count, height, width)
    with gzip.open(lbl_path, "rb") as stream:
        assert struct.unpack(">2I", stream.read(8)) == (2049, count)
        labels = np.frombuffer(stream.read(), dtype=np.uint8)
    assert len(labels) == count
    crops = [
        np.ascontiguousarray(images[:, :, a:b].reshape(count, -1))
        for a, b in ((0, 21), (3, 24), (7, 28))
    ]
    return crops, labels, ["left_0_21", "middle_3_24", "right_7_28"]


def centered_raw_gram(x: np.ndarray) -> np.ndarray:
    """Column-centered, unit-trace raw-amplitude Gram operator."""
    xc = x.astype(np.float64) - x.mean(axis=0)
    gram = xc @ xc.T
    return gram / np.trace(gram)


def pair_distance_and_flipped(a: np.ndarray, b: np.ndarray):
    """Exact pairwise partition distance d_pair(a, b) and aligned flipped-object count."""
    n = len(a)
    diff_direct = int(np.sum(a != b))
    moved = min(diff_direct, n - diff_direct)
    m = moved
    # For bipartitions, Hamming disagreement m changes m*(n-m) of C(n,2) pairs?
    # Compute exact pairwise co-clustering disagreement directly:
    ca = a[:, None] == a[None, :]
    cb = b[:, None] == b[None, :]
    d_pair = float(np.sum(np.triu(ca != cb, 1))) / (n * (n - 1) / 2.0)
    return d_pair, moved


def verify_mnist_59_witness():
    """Recompute and verify all Section 6.1 statistics for the MNIST 5/9 n=512 witness."""
    meta = json.loads(WITNESS_PATH.read_text(encoding="utf-8"))
    idx = np.asarray(meta["indices"], dtype=int)
    crops, true_labels, view_names = load_mnist_test_crops(MNIST_DIR)
    assert set(np.unique(true_labels[idx]).tolist()) == set(meta["classes"])

    operators = [centered_raw_gram(crop[idx]) for crop in crops]
    single_states = [solve_operator(op) for op in operators]
    single_labels = [st["labels"] for st in single_states]

    # Reference partition: medoid single view minimizing max pairwise distance
    radii = [
        max(pair_distance_and_flipped(li, lj)[0] for lj in single_labels)
        for li in single_labels
    ]
    medoid = int(np.argmin(radii))
    ref = single_labels[medoid]
    single_radius = float(radii[medoid])

    pair_results = []
    for i, j in itertools.combinations(range(len(operators)), 2):
        st = solve_operator(0.5 * (operators[i] + operators[j]))
        d_pair, moved = pair_distance_and_flipped(st["labels"], ref)
        pair_results.append({
            "views": [view_names[i], view_names[j]],
            "distance_to_reference": d_pair,
            "flipped_objects": moved,
            "spectral_gap": st["eigengap"],
            "arc_gap": st["arc_gap"],
        })

    grand = solve_operator(sum(operators) / len(operators))
    grand_dist, grand_moved = pair_distance_and_flipped(grand["labels"], ref)
    max_pair_dist = max(p["distance_to_reference"] for p in pair_results)

    summary = {
        "dataset": meta["dataset"],
        "classes": meta["classes"],
        "n": int(len(idx)),
        "task": int(meta["task"]),
        "views": view_names,
        "reference_view": view_names[medoid],
        "single_view_max_distance": single_radius,
        "two_view_max_distance": max_pair_dist,
        "grand_coalition_distance": grand_dist,
        "grand_coalition_flipped_objects": grand_moved,
        "grand_coalition_spectral_gap": grand["eigengap"],
        "grand_coalition_arc_gap": grand["arc_gap"],
        "single_view_spectral_gaps": [st["eigengap"] for st in single_states],
        "pair_coalitions": pair_results,
    }
    print(f"MNIST test 5/9 (n={summary['n']}, task={summary['task']}):")
    print(f"  Single-view max d_pair to reference : {single_radius * 100:.2f}%")
    print(f"  Two-view    max d_pair to reference : {max_pair_dist * 100:.2f}%")
    print(f"  Grand coalition flipped objects     : {grand_moved}/{summary['n']}")
    print(f"  Grand coalition spectral gap        : {grand['eigengap']:.4f}")
    print(f"  Grand coalition d_pair to reference : {grand_dist * 100:.2f}%")
    return summary


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        verify_mnist_59_witness()
