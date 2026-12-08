"""Fixed binary tasks on complete native multiview inputs.

All native views and all unordered label pairs are retained.  Labels only
define task membership.  Centered, trace-one Gram operators are fused with
equal weights and read out by global two-means on the normalized top two
eigenvectors.  The protocol constants are fixed before the first run.
"""
from pathlib import Path
import argparse
import hashlib
import itertools
import json
import time

import h5py
import numpy as np
from threadpoolctl import threadpool_limits

from circle_two_means import solve_operator

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/general_reversal'
DATASETS = (
    ('3Sources', '3Sources_3v_169n_6c_fea_zscore_Per0.1.mat'),
    ('MSRC-v1', 'MSRC-v1_4v_210n_7c_fea_zscore_Per0.1.mat'),
)
SEED = 20261103
SIZES = (8, 16, 32)
REPEATS = 1000
OBJECTIVE_TOL = 1e-8
SPECTRAL_TOL = 1e-10


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def prepare(data_dir):
    arrays, descriptions = {}, []
    for di, (name, filename) in enumerate(DATASETS):
        path = data_dir / filename
        with h5py.File(str(path), 'r') as f:
            y = np.asarray(f['Y']).ravel().astype(np.int64)
            views = [np.asarray(f[ref], dtype=np.float64).T for ref in np.asarray(f['Xs']).ravel()]
        assert all(x.shape[0] == len(y) and np.isfinite(x).all() for x in views)
        assert all(np.count_nonzero(np.linalg.norm(x, axis=1) == 0) == 0 for x in views)
        arrays['y%d' % di] = y
        arrays['grams%d' % di] = np.asarray([x @ x.T for x in views])
        labels, counts = np.unique(y, return_counts=True)
        descriptions.append(dict(name=name, input_filename=filename, input_sha256=sha(path),
                                 n=len(y), views=len(views), dimensions=[x.shape[1] for x in views],
                                 class_counts=dict(zip(map(str, labels), map(int, counts))),
                                 zero_rows=[int(np.count_nonzero(np.linalg.norm(x, axis=1) == 0)) for x in views],
                                 feature_mean_max=[float(np.max(np.abs(x.mean(axis=0)))) for x in views],
                                 folds_used=False))
    np.savez_compressed(OUT / 'native_source_grams.npz', **arrays)
    save_json(OUT / 'native_inputs.json', descriptions)


def sources(grams, indices):
    g = grams[:, indices][:, :, indices].copy()
    g -= g.mean(axis=1, keepdims=True)
    g -= g.mean(axis=2, keepdims=True)
    g = (g + g.transpose(0, 2, 1)) / 2
    trace = np.trace(g, axis1=1, axis2=2)
    if np.any(trace <= 0):
        raise ArithmeticError('Nonpositive task trace')
    return g / trace[:, None, None]


def stable(o):
    return o['arc_gap'] > OBJECTIVE_TOL and o['eigengap'] > SPECTRAL_TOL


def task(ss, indices):
    singles, a = [], None
    for s in ss:
        o = solve_operator(s)
        singles.append(o)
        if not stable(o):
            return dict(status='singleton_boundary')
        if a is None:
            a = o['labels']
        elif not np.array_equal(a, o['labels']):
            return dict(status='disagreement')
    full = solve_operator(ss.mean(axis=0))
    n = len(a)
    mismatch = int(np.count_nonzero(a != full['labels']))
    pairs = mismatch * (n - mismatch)
    b = full['labels']
    local_score = sum(float(np.sum(full['embedding'][a == c].sum(axis=0) ** 2)) / np.count_nonzero(a == c) for c in (0, 1))
    detail = dict(indices=indices.tolist(), A=a.tolist(), B=b.tolist(),
                  changed=pairs > 0, changed_pairs=pairs, pair_fraction=2 * pairs / (n * (n - 1)),
                  full_boundary=not stable(full),
                  singleton_arc_gap_min=min(x['arc_gap'] for x in singles),
                  singleton_eigengap_min=min(x['eigengap'] for x in singles),
                  full_arc_gap=full['arc_gap'], full_eigengap=full['eigengap'],
                  normalized_objective_difference=float(full['score'] - local_score) / n)
    assert pairs == int(np.count_nonzero((a[:, None] == a) != (b[:, None] == b)) // 2)
    return dict(status='consensus', detail=detail)


def batch(grams, y, dataset_index, size):
    name = DATASETS[dataset_index][0]
    pairs = list(itertools.combinations(map(int, np.unique(y)), 2))
    rows, details, skipped = [], [], []
    start = time.time()
    for ca, cb in pairs:
        ia, ib = np.flatnonzero(y == ca), np.flatnonzero(y == cb)
        if size is not None and min(len(ia), len(ib)) < size // 2:
            skipped.append([ca, cb])
            continue
        rng = np.random.default_rng(np.random.SeedSequence([SEED, dataset_index, size or 0, ca, cb]))
        samples = [np.sort(np.r_[ia, ib])] if size is None else [
            np.sort(np.r_[rng.choice(ia, size // 2, replace=False), rng.choice(ib, size // 2, replace=False)])
            for _ in range(REPEATS)]
        count = dict(total=len(samples), consensus=0, changed=0, singleton_boundary=0, full_boundary=0)
        pair_details = []
        for trial, indices in enumerate(samples):
            out = task(sources(grams, indices), indices)
            if out['status'] == 'singleton_boundary':
                count['singleton_boundary'] += 1
            if out['status'] == 'consensus':
                count['consensus'] += 1
                d = out['detail']
                d.update(classes=[ca, cb], trial=trial)
                pair_details.append(d)
                count['full_boundary'] += int(d['full_boundary'])
                count['changed'] += int(d['changed'] and not d['full_boundary'])
        altered = [d['pair_fraction'] for d in pair_details if d['changed'] and not d['full_boundary']]
        row = dict(classes=[ca, cb], **count,
                   conditional_rate=count['changed'] / count['consensus'] if count['consensus'] else None,
                   changed_pair_fraction_mean=float(np.mean(altered)) if altered else None)
        rows.append(row)
        details.extend(pair_details)
    count = {key: sum(r[key] for r in rows) for key in ('total', 'consensus', 'changed', 'singleton_boundary', 'full_boundary')}
    altered = [d['pair_fraction'] for d in details if d['changed'] and not d['full_boundary']]
    result = dict(dataset=name, size=size or 'full_pair', pair_count=len(rows), skipped_pairs=skipped,
                  **count, conditional_rate=count['changed'] / count['consensus'] if count['consensus'] else None,
                  changed_pair_fraction_mean=float(np.mean(altered)) if altered else None,
                  changed_pair_fraction_median=float(np.median(altered)) if altered else None,
                  changed_pair_fraction_range=[float(min(altered)), float(max(altered))] if altered else None,
                  pair_rows=rows, consensus_tasks=details, seconds=time.time() - start)
    filename = '%s_n%s.json' % (name, size or 'full')
    save_json(OUT / filename, result)
    print(json.dumps({k: v for k, v in result.items() if k not in ('pair_rows', 'consensus_tasks')}, ensure_ascii=False), flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-dir', type=Path, default=ROOT / 'datasets')
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--full-only', action='store_true')
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    plan = dict(seed=SEED, samples_per_eligible_pair=REPEATS, sizes=list(SIZES), full_pair_tasks=True,
                all_native_views=True, all_class_pairs=True,
                scaling='Provided complete feature z-scores, then task centering and trace normalization.',
                missingness_masks_used=False, objective_tolerance=OBJECTIVE_TOL, spectral_tolerance=SPECTRAL_TOL,
                source_hashes={p.relative_to(ROOT).as_posix(): sha(p) for p in (Path(__file__).resolve(), ROOT / 'code/circle_two_means.py')})
    save_json(OUT / 'protocol.json', plan)
    with threadpool_limits(limits=1):
        if not (OUT / 'native_source_grams.npz').exists():
            prepare(args.dataset_dir)
        if args.prepare_only:
            return
        inputs = np.load(str(OUT / 'native_source_grams.npz'))
        results = []
        for di in range(len(DATASETS)):
            for size in ((None,) if args.full_only else (None,) + SIZES):
                results.append(batch(inputs['grams%d' % di], inputs['y%d' % di], di, size))
    save_json(OUT / 'native_summary.json', dict(protocol=plan, input_grams_sha256=sha(OUT / 'native_source_grams.npz'),
              batches=[{k: v for k, v in r.items() if k not in ('pair_rows', 'consensus_tasks')} for r in results]))


if __name__ == '__main__':
    main()
