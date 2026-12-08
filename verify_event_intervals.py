#!/usr/bin/env python3
"""Verify the three fixed eight-image events and the entire [0, 1/3] paths.

Input: exact pixels and claimed A/B partitions in proof_minimal/constants.json.
No search log, cached spectrum, prior margin or PASS flag is read. The 21 hard
readouts, continuous eigengap and nonzero-row bounds are recomputed using
outward-rounded integer intervals. NumPy/SciPy propose bases; interval
orthogonalization and residual checks validate their use.

This entry is separate from proof_minimal/verify_switches.py, which certifies
only the three narrow neighborhoods of the unique global partition switches.
"""
from pathlib import Path
import argparse
import hashlib
import json
import time
import numpy as np
from threadpoolctl import threadpool_limits
from search_exact_digits import partition_bank
from fixed_image_events import DEFAULT_CONSTANTS, load_fixed_image_events
import interval_core as V

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / 'results' / 'verification' / 'full_path_certificate.json'
COALITIONS = [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ArithmeticError(message)


def run(constants_path: Path) -> dict:
    witnesses = load_fixed_image_events(constants_path)
    labels, _ = partition_bank(8)
    index_of = {tuple(row): i for i, row in enumerate(labels.tolist())}
    checks = []
    for witness in witnesses:
        sources = V.spectral_sources(witness['images'])
        readouts = []
        for coalition in COALITIONS:
            S = V.scale(V.sum_matrices([sources[i] for i in coalition]),
                        V.rat(1, len(coalition)))
            target = witness['B'] if len(coalition) == 3 else witness['A']
            out = V.validate_full(S, labels, index_of[tuple(target)])
            require(out['validated'], f"Unproved target: {witness['trial']}, {coalition}: {out}")
            out['coalition'] = [i+1 for i in coalition]
            out['target_labels'] = target
            readouts.append(out)

        S0 = V.scale(V.add(sources[0], sources[1]), V.rat(1, 2))
        D = V.sub(sources[2], S0)
        gaps, row_bounds = [], []
        for j in range(161):
            S = V.add(S0, V.scale(D, V.rat(j, 480)))
            ev, Q = V.eigen_enclosures(S)
            gaps.append(ev[-2].lo-ev[-3].hi)
            U = V.columns(Q, [6, 7])
            Uc = V.columns(Q, list(range(6)))
            Y = V.mm(S, U)
            H = V.mm(V.trans(U), Y)
            R = V.sub(Y, V.mm(U, H))
            a = V.eigen_enclosures(H)[0][0].lo
            b = V.eigen_enclosures(V.mm(V.trans(Uc), V.mm(S, Uc)))[0][-1].hi
            require(a > b, f"Unproved spectral order: {witness['trial']}, grid {j}")
            q = (V.rat(2).sqrt()*V.norm(R)/V.point(a-b)).hi
            ell = min(V.dot_square(row).sqrt().lo for row in U)
            row_bounds.append(ell-q)

        grid = min(gaps)
        dn = V.norm(D)
        continuous = grid-(dn/V.rat(480)).hi
        eps = (dn/V.rat(960)).hi
        require(2*eps < grid and continuous > 0,
                f"Unproved continuous eigengap: {witness['trial']}")
        row_lower = min(row_bounds)-(V.rat(4)*V.point(eps)/V.point(grid)).hi
        require(row_lower > 0, f"Unproved continuous nonzero rows: {witness['trial']}")
        result = dict(trial=witness['trial'], indices=witness['indices'],
                      A=witness['A'], B=witness['B'], readouts=readouts,
                      path_domain=['0', '1/3'], path_grid=161, grid_step='1/480',
                      grid_gap_lower=V.decimal(grid),
                      D_frobenius_upper=V.decimal(dn.hi),
                      continuous_path_gap_lower=V.decimal(continuous),
                      continuous_row_norm_lower=V.decimal(row_lower))
        checks.append(result)
        print(witness['trial'], result['continuous_path_gap_lower'], flush=True)
    return dict(
        input={'constants_sha256': hashlib.sha256(constants_path.read_bytes()).hexdigest(),
               'source': 'exact pixels and target labels in proof_minimal/constants.json',
               'search_logs_read': False, 'cached_results_read': False},
        summary=dict(real_readouts_verified=sum(len(x['readouts']) for x in checks),
                     continuous_paths_verified=len(checks),
                     paths=[{k: x[k] for k in ['trial', 'continuous_path_gap_lower',
                                               'continuous_row_norm_lower']} for x in checks]),
        real_witnesses=checks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--constants', type=Path, default=DEFAULT_CONSTANTS)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        report = run(args.constants.resolve())
    report['elapsed_seconds'] = time.perf_counter()-started
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report['summary'], ensure_ascii=False, indent=2))
    print('PASS; full-path certificate written to', args.output)


if __name__ == '__main__':
    main()
