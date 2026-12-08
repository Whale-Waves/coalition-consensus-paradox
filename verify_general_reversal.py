"""Independent eigendecomposition and exhaustive checks of general reversals."""
from pathlib import Path
import functools
import hashlib
import itertools
import json

import numpy as np
from threadpoolctl import threadpool_limits

from circle_two_means import canonical, solve_embedding
from run_general_reversal import sources as native_sources
from search_larger_tasks import features, sources as digit_sources

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/general_reversal'


def independent_readout(s, exhaustive=False):
    vals, u = np.linalg.eigh(s)
    x = u[:, -2:]
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    result = solve_embedding(x)
    assert vals[-2] - vals[-3] > 1e-10
    if exhaustive:
        a = assignments(len(s))
        count = a.sum(axis=1)
        sums = a @ x
        score = np.sum(sums ** 2, axis=1) / count + np.sum((x.sum(axis=0) - sums) ** 2, axis=1) / (len(s) - count)
        best = int(np.argmax(score))
        assert np.array_equal(result['labels'], a[best].astype(np.int8))
        assert abs(result['score'] - score[best]) < 2e-11
        other = score.copy()
        other[best] = -np.inf
        assert score[best] - other.max() > 1e-8
    return result


@functools.lru_cache(None)
def assignments(n):
    assert n <= 16
    ids = np.arange(1, 1 << (n - 1), dtype=np.uint32)
    return np.column_stack([np.zeros(len(ids)), ((ids[:, None] >> np.arange(n - 1)) & 1)]).astype(np.float64)


def compare(ss, expected_a=None, expected_b=None, exhaustive=False):
    outputs = [independent_readout(s, exhaustive) for s in list(ss) + [ss.mean(axis=0)]]
    a, b = outputs[0]['labels'], outputs[-1]['labels']
    assert all(np.array_equal(a, o['labels']) for o in outputs[:-1])
    if expected_a is not None:
        assert np.array_equal(a, expected_a) and np.array_equal(b, expected_b)
    pairs = sum((a[i] == a[j]) != (b[i] == b[j]) for i in range(len(a)) for j in range(i))
    return pairs, len(outputs), int(exhaustive) * len(outputs)


def main():
    summary = json.loads((OUT / 'native_summary.json').read_text(encoding='utf-8'))
    inputs = np.load(str(OUT / 'native_source_grams.npz'))
    records, native_states, brute_states = [], 0, 0
    with threadpool_limits(limits=1):
        for row in summary['batches']:
            di = 0 if row['dataset'] == '3Sources' else 1
            filename = '%s_n%s.json' % (row['dataset'], 'full' if row['size'] == 'full_pair' else row['size'])
            data = json.loads((OUT / filename).read_text(encoding='utf-8'))
            changed, fractions, strict = 0, [], 0
            for d in data['consensus_tasks']:
                ss = native_sources(inputs['grams%d' % di], np.asarray(d['indices']))
                pairs, states, brute = compare(ss, np.asarray(d['A']), np.asarray(d['B']), exhaustive=d['changed'])
                native_states += states
                brute_states += brute
                assert pairs == d['changed_pairs']
                assert abs(2 * pairs / (len(ss[0]) * (len(ss[0]) - 1)) - d['pair_fraction']) < 1e-14
                if pairs:
                    changed += 1
                    fractions.append(d['pair_fraction'])
                    a = np.asarray(d['A'])
                    proper = True
                    for k in range(2, len(ss)):
                        for coalition in itertools.combinations(range(len(ss)), k):
                            out = independent_readout(ss[list(coalition)].mean(axis=0))
                            if not np.array_equal(out['labels'], a) or out['arc_gap'] <= 1e-8:
                                proper = False
                    strict += int(proper)
            assert changed == row['changed']
            if fractions:
                assert abs(float(np.mean(fractions)) - row['changed_pair_fraction_mean']) < 1e-14
            records.append(dict(dataset=row['dataset'], size=row['size'], consensus=row['consensus'],
                                changed=changed, numerical_all_proper_events=strict))
        digits = json.loads((OUT / 'digit_summary.json').read_text(encoding='utf-8'))
        image_data = np.load(str(ROOT / 'results/digits_audit_arrays.npz'))
        images = image_data['images']
        digit_states = 0
        for row in digits['records']:
            fs = features(images) if row['protocol'] == 'L' else [images[:, :, j:j+6].reshape(len(images), -1) for j in (0, 1, 2)]
            changes, fractions = 0, []
            for d in row['cases']:
                idx = np.asarray(d['indices'])
                if row['protocol'] == 'G':
                    ss = np.asarray([image_data['operator_%d' % i][np.ix_(idx, idx)].copy() for i in (1, 2, 3)])
                    ss /= np.trace(ss, axis1=1, axis2=2)[:, None, None]
                else:
                    ss = digit_sources(fs, idx)
                pairs, states, brute = compare(ss, exhaustive=d['changed'] and row['n'] <= 16)
                digit_states += states
                brute_states += brute
                assert pairs == d['changed_pairs']
                if pairs:
                    changes += 1
                    fractions.append(d['pair_fraction'])
            assert changes == row['basic_reversals']
            if fractions:
                assert abs(np.mean(fractions) - row['changed_pair_fraction_mean']) < 1e-14
    result = dict(status='PASS', independent_eigensolver='numpy.linalg.eigh, full spectrum',
                  native_readouts=native_states, digit_readouts=digit_states,
                  exhaustive_binary_readouts=brute_states, native_batches=records,
                  exhaustive_sizes=[8, 16], interval_certificates=False,
                  source_hashes={p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in (Path(__file__).resolve(), ROOT / 'code/run_general_reversal.py', ROOT / 'code/audit_general_digits.py')})
    (OUT / 'independent_checks.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
