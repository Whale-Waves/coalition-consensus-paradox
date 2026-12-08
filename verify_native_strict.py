"""Certify native-view strict reversals from exact binary64 feature values.

No cached eigenspectrum, margin or PASS flag is trusted. Exact integer dot
products construct native Gram matrices. Outward-rounded integer intervals
then enclose centering, trace normalization, the top-two subspace and all
127 nonempty unlabeled binary partitions at every coalition.
"""
from pathlib import Path
import itertools
import json
import time

import numpy as np
from threadpoolctl import threadpool_limits

import interval_core as V
from run_general_reversal import save_json, sha
from search_exact_digits import partition_bank

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/native_strict'


def exact_native_operator(x):
    fractions = [[float(v).as_integer_ratio() for v in row] for row in x]
    exponent = max(d.bit_length() - 1 for row in fractions for _, d in row)
    integers = [[a << (exponent - (d.bit_length() - 1)) for a, d in row]
                for row in fractions]
    denominator = 1 << (2 * exponent)
    gram = [[V.rat(sum(a * b for a, b in zip(r, s)), denominator)
             for s in integers] for r in integers]
    n = len(x)
    means = [sum(row, V.ZERO) / V.rat(n) for row in gram]
    overall = sum(means, V.ZERO) / V.rat(n)
    centered = [[gram[i][j] - means[i] - means[j] + overall
                 for j in range(n)] for i in range(n)]
    trace = sum((centered[i][i] for i in range(n)), V.ZERO)
    if trace.lo <= 0:
        raise ArithmeticError('Native source trace is not certified positive')
    return [[v / trace for v in row] for row in centered]


def brute_readout(s, labels):
    values, vectors = np.linalg.eigh(V.mid(s))
    x = vectors[:, -2:]
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    counts = labels.sum(axis=1)
    sums = labels @ x
    scores = ((sums * sums).sum(axis=1) / counts
              + ((x.sum(axis=0) - sums) ** 2).sum(axis=1) / (len(x) - counts))
    best = int(np.argmax(scores))
    return best, float(scores[best] - np.max(np.delete(scores, best))), float(values[-2] - values[-3])


def run():
    started = time.perf_counter()
    search = json.loads((OUT / 'search.json').read_text(encoding='utf-8'))
    features_path = OUT / 'witness_features.npz'
    if sha(features_path) != search['witness_features_sha256']:
        raise ValueError('Witness feature archive hash mismatch')
    inputs = np.load(str(features_path))
    labels, _ = partition_bank(8)
    index = {tuple(row): j for j, row in enumerate(labels.tolist())}
    records = []
    for w in search['witnesses']:
        sources = [exact_native_operator(inputs['%s_view%d' % (w['id'], i)])
                   for i in range(w['views'])]
        checks = []
        for size in range(1, w['views'] + 1):
            for ids in itertools.combinations(range(w['views']), size):
                s = V.scale(V.sum_matrices([sources[i] for i in ids]), V.rat(1, size))
                target = w['B'] if size == w['views'] else w['A']
                best, objective_gap, spectral_gap = brute_readout(s, labels)
                if best != index[tuple(target)] or min(objective_gap, spectral_gap) <= 0:
                    raise ArithmeticError('Independent exhaustive readout mismatch: ' + w['id'])
                out = V.validate_full(s, labels, index[tuple(target)])
                if not out['validated']:
                    raise ArithmeticError('Uncertified native readout: ' + w['id'])
                out.update(coalition=[i + 1 for i in ids], target_labels=target,
                           independent_exhaustive_gap=objective_gap,
                           independent_spectral_gap=spectral_gap)
                checks.append(out)
        record = {k: w[k] for k in ('id', 'dataset', 'classes', 'trial', 'indices',
                                    'views', 'n', 'A', 'B', 'changed_pairs', 'pair_fraction')}
        record.update(readouts=checks,
                      minimum_objective_gap_lower=min(float(c['verified_remainder_lower']) for c in checks),
                      minimum_spectral_gap_lower=min(float(c['spectral_gap_lower']) for c in checks))
        records.append(record)
        print(json.dumps({k: v for k, v in record.items() if k != 'readouts'}, ensure_ascii=False), flush=True)
    result = dict(status='PASS', arithmetic='Integer intervals scaled by 10**40, rounded outward.',
                  input='Exact rational interpretation of supplied binary64 native features; exact integer Gram dot products.',
                  source_features_sha256=sha(features_path), search_sha256=sha(OUT / 'search.json'),
                  witness_count=len(records), coalitions=sum(len(w['readouts']) for w in records),
                  partitions_per_coalition=127,
                  strict_competitor_comparisons=126 * sum(len(w['readouts']) for w in records),
                  witnesses=records, elapsed_seconds=time.perf_counter() - started,
                  sources_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in
                      (Path(__file__).resolve(), ROOT / 'code/interval_core.py', ROOT / 'code/verify_witness_intervals.py',
                       ROOT / 'code/search_exact_digits.py', ROOT / 'code/run_general_reversal.py')})
    save_json(OUT / 'certificate.json', result)
    print('PASS:', result['witness_count'], 'witnesses;', result['coalitions'], 'coalitions;',
          result['strict_competitor_comparisons'], 'strict comparisons', flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run()
