"""Replay fixed native-view tasks and screen every proper coalition.

The sampling, source operators and numerical tolerances agree with the
general-reversal experiment. The complete budget is executed on both datasets.
"""
from pathlib import Path
import argparse
import itertools
import json
import time

import numpy as np
from threadpoolctl import threadpool_limits

from circle_two_means import solve_operator
from run_general_reversal import DATASETS, SEED, REPEATS, sources, stable, sha, save_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/native_strict'


def screen(ss):
    outputs = []
    for s in ss:
        o = solve_operator(s)
        if not stable(o):
            return 0, None
        if outputs and not np.array_equal(outputs[0]['labels'], o['labels']):
            return 0, None
        outputs.append(o)
    a = outputs[0]['labels']
    full = solve_operator(ss.mean(axis=0))
    changed = stable(full) and not np.array_equal(a, full['labels'])
    proper = True
    readouts = [dict(coalition=[i + 1], labels=o['labels'].tolist(),
                     arc_gap=o['arc_gap'], eigengap=o['eigengap'])
                for i, o in enumerate(outputs)]
    for size in range(2, len(ss)):
        for ids in itertools.combinations(range(len(ss)), size):
            o = solve_operator(ss[list(ids)].mean(axis=0))
            proper &= stable(o) and np.array_equal(a, o['labels'])
            readouts.append(dict(coalition=[i + 1 for i in ids],
                                 labels=o['labels'].tolist(), arc_gap=o['arc_gap'],
                                 eigengap=o['eigengap']))
    flags = 1 + 2 * int(proper) + 4 * int(changed) + 8 * int(proper and changed)
    if not (proper and changed):
        return flags, None
    b = full['labels']
    k = int(np.count_nonzero(a != b))
    readouts.append(dict(coalition=list(range(1, len(ss) + 1)), labels=b.tolist(),
                         arc_gap=full['arc_gap'], eigengap=full['eigengap']))
    return flags, dict(A=a.tolist(), B=b.tolist(), changed_pairs=k * (len(a) - k),
                       pair_fraction=2 * k * (len(a) - k) / (len(a) * (len(a) - 1)),
                       readouts=readouts)


def run(data_dir, repeats):
    OUT.mkdir(parents=True, exist_ok=True)
    source_path = ROOT / 'results/general_reversal/native_source_grams.npz'
    provenance = json.loads((source_path.parent / 'native_inputs.json').read_text(encoding='utf-8'))
    protocol = dict(seed=SEED, size=8, samples_per_class_pair=repeats,
                    all_native_views=True, all_class_pairs=True, stop_on_witness=False,
                    operator='Task-centered, trace-one native linear Gram operators; equal weights.',
                    objective_tolerance=1e-8, spectral_tolerance=1e-10,
                    task_sampling='SeedSequence([seed, dataset_index, 8, class1, class2]); balanced; no replacement within a task.',
                    source_grams_sha256=sha(source_path), original_inputs=provenance,
                    sources_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in
                        (Path(__file__).resolve(), ROOT / 'code/run_general_reversal.py', ROOT / 'code/circle_two_means.py')})
    save_json(OUT / 'protocol.json', protocol)
    z = np.load(str(source_path))
    batches, witnesses, arrays, features = [], [], {}, {}
    for di, (name, filename) in enumerate(DATASETS):
        started = time.perf_counter()
        grams, y = z['grams%d' % di], z['y%d' % di]
        rows, sample_bank, flag_bank = [], [], []
        for ca, cb in itertools.combinations(map(int, np.unique(y)), 2):
            ia, ib = np.flatnonzero(y == ca), np.flatnonzero(y == cb)
            rng = np.random.default_rng(np.random.SeedSequence([SEED, di, 8, ca, cb]))
            samples = np.asarray([np.sort(np.r_[rng.choice(ia, 4, replace=False),
                                                rng.choice(ib, 4, replace=False)])
                                  for _ in range(repeats)])
            flags = np.zeros(repeats, dtype=np.uint8)
            for trial, idx in enumerate(samples):
                flags[trial], candidate = screen(np.asarray(sources(grams, idx)))
                if candidate is not None:
                    candidate.update(id='%s_%d_%d_%d' % (name, ca, cb, trial),
                                     dataset=name, dataset_index=di, views=len(grams), n=8,
                                     classes=[ca, cb], trial=trial, indices=idx.tolist())
                    witnesses.append(candidate)
            row = dict(classes=[ca, cb], tasks=repeats,
                       singleton_consensus=int(np.count_nonzero(flags & 1)),
                       all_proper_consensus=int(np.count_nonzero(flags & 2)),
                       general_reversals=int(np.count_nonzero(flags & 4)),
                       strict_reversals=int(np.count_nonzero(flags & 8)))
            rows.append(row)
            sample_bank.append(samples)
            flag_bank.append(flags)
        batch = dict(dataset=name, views=len(grams), n=8, pair_rows=rows,
                     **{k: sum(r[k] for r in rows) for k in
                        ('tasks', 'singleton_consensus', 'all_proper_consensus',
                         'general_reversals', 'strict_reversals')})
        samples = np.concatenate(sample_bank)
        batch.update(unique_tasks=len(set(map(tuple, samples.tolist()))),
                     seconds=time.perf_counter() - started)
        batch['strict_conditional_rate'] = (batch['strict_reversals'] / batch['all_proper_consensus']
                                            if batch['all_proper_consensus'] else None)
        batches.append(batch)
        arrays['indices%d' % di] = samples
        arrays['flags%d' % di] = np.concatenate(flag_bank)
        print(json.dumps(batch, ensure_ascii=False), flush=True)

        # Preserve the actual native feature rows for log-free interval checks.
        import h5py
        path = data_dir / filename
        if sha(path) != provenance[di]['input_sha256']:
            raise ValueError('Original native input hash mismatch: ' + str(path))
        with h5py.File(str(path), 'r') as f:
            xs = [np.asarray(f[ref], dtype=np.float64).T for ref in np.asarray(f['Xs']).ravel()]
        for witness in (w for w in witnesses if w['dataset_index'] == di):
            for view, x in enumerate(xs):
                features['%s_view%d' % (witness['id'], view)] = x[witness['indices']]
    np.savez_compressed(str(OUT / 'task_audit.npz'), **arrays)
    np.savez_compressed(str(OUT / 'witness_features.npz'), **features)
    result = dict(protocol=protocol, batches=batches, witnesses=witnesses,
                  task_audit_sha256=sha(OUT / 'task_audit.npz'),
                  witness_features_sha256=sha(OUT / 'witness_features.npz'))
    save_json(OUT / 'search.json', result)
    print('Strict candidates:', len(witnesses), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-dir', type=Path, default=ROOT / 'datasets')
    p.add_argument('--repeats', type=int, default=REPEATS)
    args = p.parse_args()
    with threadpool_limits(limits=1):
        run(args.dataset_dir, args.repeats)


if __name__ == '__main__':
    main()
