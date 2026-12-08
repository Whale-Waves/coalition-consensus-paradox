"""Balanced G/L/O task budgets on the fixed 300-image pool."""
from pathlib import Path
import argparse
import hashlib
import json
import time

import numpy as np
from threadpoolctl import threadpool_limits

from run_general_reversal import task
from search_larger_tasks import features, sources

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/general_reversal'
PLAN = [('G', 8, 20000, 20261013), ('G', 16, 20000, 1221601),
        ('G', 32, 20000, 1223201), ('G', 64, 20000, 1226401),
        ('L', 64, 20000, 1206401), ('O', 8, 20000, 1210801),
        ('O', 64, 20000, 1216401)]


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def operators(data, protocol, indices):
    if protocol == 'G':
        ss = np.asarray([data['operator_%d' % i][np.ix_(indices, indices)].copy()
                         for i in (1, 2, 3)])
        return ss / np.trace(ss, axis1=1, axis2=2)[:, None, None]
    images = data['images']
    if protocol == 'L':
        return sources(features(images), indices)
    fs = [images[:, :, j:j+6].reshape(len(images), -1) for j in (0, 1, 2)]
    return sources(fs, indices)


def batch(data, protocol, n, budget, seed):
    rng = np.random.default_rng(seed)
    samples = np.asarray([np.sort(rng.choice(300, n, replace=False))
                          for _ in range(budget)])
    flags = np.zeros(budget, dtype=np.uint8)
    cases, start = [], time.time()
    for trial, indices in enumerate(samples):
        result = task(operators(data, protocol, indices), indices)
        if result['status'] == 'singleton_boundary':
            flags[trial] = 4
        elif result['status'] == 'consensus':
            detail = result['detail']
            detail['trial'] = trial
            cases.append(detail)
            flags[trial] = 1
            if detail['full_boundary']:
                flags[trial] |= 8
            elif detail['changed']:
                flags[trial] |= 2
        if (trial + 1) % 2000 == 0:
            print(protocol, n, trial + 1, 'consensus', len(cases),
                  'reversed', int(np.count_nonzero(flags & 2)),
                  'seconds', round(time.time() - start, 1), flush=True)
    changed = [c for c in cases if c['changed'] and not c['full_boundary']]
    row = dict(protocol=protocol, n=n, budget=budget, seed=seed,
               singletons=len(cases), basic_reversals=len(changed),
               basic_conditional_rate=len(changed) / len(cases) if cases else None,
               changed_pair_fraction_mean=float(np.mean([c['pair_fraction'] for c in changed])) if changed else None,
               singleton_boundary=int(np.count_nonzero(flags & 4)),
               grand_boundary=int(np.count_nonzero(flags & 8)),
               unique_sets=len(set(map(tuple, samples))),
               indices_sha256=hashlib.sha256(samples.astype('<i8').tobytes()).hexdigest(),
               seconds=time.time() - start, cases=cases)
    stem = 'digits_%s_n%d' % (protocol, n)
    np.savez_compressed(OUT / (stem + '_samples.npz'), indices=samples, flags=flags)
    save(OUT / (stem + '.json'), row)
    print(json.dumps({k: v for k, v in row.items() if k != 'cases'}), flush=True)
    return row


def aggregate():
    original = json.loads((OUT / 'digit_summary.json').read_text(encoding='utf-8'))
    rows = {(r['protocol'], r['n']): r for r in original['records']}
    for protocol, n, _, _ in PLAN:
        rows[protocol, n] = json.loads((OUT / ('digits_%s_n%d.json' % (protocol, n))).read_text(encoding='utf-8'))
    ordered = [rows[p, n] for p in ('G', 'L', 'O') for n in (8, 16, 32, 64)]
    lines = []
    for r in ordered:
        rate = '---' if r['basic_conditional_rate'] is None else '%.2f\\%%' % (100 * r['basic_conditional_rate'])
        change = '---' if r['changed_pair_fraction_mean'] is None else '%.2f\\%%' % (100 * r['changed_pair_fraction_mean'])
        lines.append('%s&%d&%s&%s&%s&%s&%s\\\\' %
                     (r['protocol'], r['n'], format(r['budget'], ','),
                      format(r['singletons'], ','), format(r['basic_reversals'], ','), rate, change))
    (OUT / 'digit_table_rows.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    save(OUT / 'digit_scale_summary.json', dict(
        sizes=[8, 16, 32, 64], budgets=[20000, 20000, 20000, 20000],
        objective_tolerance=1e-8, spectral_tolerance=1e-10,
        source_hashes={p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in (Path(__file__).resolve(), ROOT / 'code/circle_two_means.py',
                                 ROOT / 'code/run_general_reversal.py', ROOT / 'code/search_larger_tasks.py',
                                 ROOT / 'results/digits_audit_arrays.npz', OUT / 'digit_summary.json')},
        records=[{k: v for k, v in r.items() if k != 'cases'} for r in ordered]))


def verify(data):
    from verify_general_reversal import compare, independent_readout
    original = json.loads((OUT / 'digit_summary.json').read_text(encoding='utf-8'))
    original_g = next(r for r in original['records'] if r['protocol'] == 'G')
    states, exhaustive_states, checked_rejections = 0, 0, 0
    for protocol, n, budget, seed in PLAN:
        row = json.loads((OUT / ('digits_%s_n%d.json' % (protocol, n))).read_text(encoding='utf-8'))
        saved = np.load(OUT / ('digits_%s_n%d_samples.npz' % (protocol, n)))
        rng = np.random.default_rng(seed)
        regenerated = np.asarray([np.sort(rng.choice(300, n, replace=False)) for _ in range(budget)])
        assert np.array_equal(saved['indices'], regenerated)
        assert row['indices_sha256'] == hashlib.sha256(regenerated.astype('<i8').tobytes()).hexdigest()
        assert row['singletons'] == np.count_nonzero(saved['flags'] & 1) == len(row['cases'])
        assert row['basic_reversals'] == np.count_nonzero(saved['flags'] & 2)
        assert not row['grand_boundary']
        if protocol == 'G' and n == 8:
            prefix = [c for c in row['cases'] if c['trial'] < original_g['budget']]
            assert len(prefix) == original_g['singletons']
            assert sum(c['changed'] for c in prefix) == original_g['basic_reversals']
            assert [c['indices'] for c in prefix] == [c['indices'] for c in original_g['cases']]
        for c in row['cases']:
            indices = np.asarray(c['indices'])
            assert np.array_equal(indices, saved['indices'][c['trial']])
            pairs, count, brute = compare(operators(data, protocol, indices),
                                          np.asarray(c['A']), np.asarray(c['B']),
                                          exhaustive=c['changed'] and n <= 16)
            assert pairs == c['changed_pairs']
            assert abs(2 * pairs / (n * (n - 1)) - c['pair_fraction']) < 1e-14
            states += count
            exhaustive_states += brute
        rejected = np.flatnonzero(saved['flags'] == 0)
        for trial in rejected[np.linspace(0, len(rejected) - 1, min(24, len(rejected)), dtype=int)]:
            singles = [independent_readout(s) for s in operators(data, protocol, saved['indices'][trial])]
            assert any(not np.array_equal(singles[0]['labels'], s['labels']) for s in singles[1:])
            checked_rejections += 1
        print('VERIFIED', protocol, n, row['singletons'], row['basic_reversals'], flush=True)
    result = dict(status='PASS', batches=len(PLAN), independent_eigensolver='numpy.linalg.eigh, full spectrum',
                  consensus_readouts=states, exhaustive_binary_readouts=exhaustive_states,
                  independently_checked_rejected_tasks=checked_rejections,
                  fixed_sample_indices_verified=True, original_G8_prefix_verified=True,
                  interval_certification=False)
    save(OUT / 'digit_scale_checks.json', result)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    with np.load(ROOT / 'results/digits_audit_arrays.npz') as archive:
        data = {name: archive[name] for name in ('images', 'operator_1', 'operator_2', 'operator_3')}
    with threadpool_limits(limits=1):
        if not args.verify_only:
            for config in PLAN:
                batch(data, *config)
        aggregate()
        verify(data)


if __name__ == '__main__':
    main()
