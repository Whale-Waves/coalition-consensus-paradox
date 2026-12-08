"""Frozen confirmation of competing factors in rendered real digit images.

No manuscript modules are imported. Labels stratify the intervention and
evaluate its outcome; no labels are appended to the feature vectors.
"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import time
import numpy as np
from scipy.linalg import eigh
from sklearn.datasets import load_digits

ROOT = Path(__file__).resolve().parents[1]/"results/two_factor_intervention"
ROOT.mkdir(parents=True, exist_ok=True)
DATA = load_digits()
COALITIONS = [c for size in (1, 2, 3)
              for c in itertools.combinations(range(3), size)]
PROTOCOLS = [
    dict(name='factorial_centered', classes=[0, 1], mode='factorial',
         low=.5, beta_ratio=113/120, rank_scale=2, centered=True),
    dict(name='unique_centered', classes=[4, 5], mode='unique',
         low=.25, beta_ratio=.84, rank_scale=2, centered=True),
    dict(name='paired_raw', classes=[0, 1], mode='paired',
         low=.25, beta_ratio=.84, rank_scale=1, centered=False),
]


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def hamming(a, b):
    h = int(np.count_nonzero(a != b))
    return min(h, len(a)-h)


def pair_distance(a, b):
    n = len(a)
    h = hamming(a, b)
    return 2*h*(n-h)/(n*(n-1))


def solve(s):
    n = len(s)
    eigenvalues, u = eigh(s, subset_by_index=(n-3, n-1), check_finite=False)
    x = u[:, -2:]
    norms = np.linalg.norm(x, axis=1)
    if norms.min() <= 1e-12:
        raise ArithmeticError('Undefined row normalization')
    x /= norms[:, None]
    order = np.argsort(np.arctan2(x[:, 1], x[:, 0]), kind='stable')
    xx = x[order]
    pref = np.vstack((np.zeros(2), xx.cumsum(0)))
    first, last = np.triu_indices(n, 1)
    size = last-first
    sums = pref[last]-pref[first]
    scores = (sums*sums).sum(1)/size + ((pref[-1]-sums)**2).sum(1)/(n-size)
    coincident = np.all(xx == np.roll(xx, 1, axis=0), axis=1)
    scores[coincident[first] | coincident[last]] = -np.inf
    winner = int(scores.argmax())
    labels = np.zeros(n, dtype=np.int8)
    labels[order[first[winner]:last[winner]]] = 1
    labels ^= labels[0]
    runner = scores.copy()
    runner[winner] = -np.inf
    return dict(labels=labels, embedding=x,
                eigenvalues=eigenvalues,
                spectral_gap=float(eigenvalues[1]-eigenvalues[0]),
                arc_gap=float(scores[winner]-runner.max()),
                row_min=float(norms.min()))


def make_images(protocol, seed, n=128, ablation='none'):
    rng = np.random.default_rng(seed)
    mode = protocol['mode']
    low = protocol['low']
    patterns = np.asarray(list(itertools.product((low, 1.), repeat=3)))
    indices = []
    if mode == 'factorial':
        assert n % 32 == 0
        count = n//32
        for digit in protocol['classes']:
            pool = np.flatnonzero(DATA.target == digit)[64:]
            indices.extend(np.repeat(rng.choice(pool, count, False), 16))
        theta = np.tile(np.repeat(patterns, 2, axis=0), (n//16, 1)).T
        b = np.tile([-1, 1], n//2)
    else:
        assert n == 128
        for digit in protocol['classes']:
            pool = np.flatnonzero(DATA.target == digit)[64:]
            selected = rng.choice(pool, 64 if mode == 'unique' else 32, False)
            indices.extend(selected if mode == 'unique' else np.repeat(selected, 2))
        b = np.tile(np.repeat([-1, 1], 32), 2) if mode == 'unique' else np.tile([-1, 1], 64)
        theta = np.empty((3, n))
        for label in (0, 1):
            if mode == 'unique':
                for sign in (-1, 1):
                    pos = np.flatnonzero((np.arange(n)//64 == label) & (b == sign))
                    profiles = np.tile(patterns, (4, 1))
                    rng.shuffle(profiles)
                    theta[:, pos] = profiles.T
            else:
                pos = np.arange(label*64, (label+1)*64, 2)
                profiles = np.tile(patterns, (4, 1))
                rng.shuffle(profiles)
                theta[:, pos] = profiles.T
                theta[:, pos+1] = profiles.T
    indices = np.asarray(indices)
    labels_a = (DATA.target[indices] == protocol['classes'][1]).astype(np.int8)
    z = DATA.data[indices].astype(float)/16.
    z -= z.mean(0)
    z -= z.mean(1)[:, None]
    signal = theta[:, :, None]*z[None, :, :]
    for i, v in enumerate(signal):
        eig = eigh(v.T@v, eigvals_only=True)
        signal[i] /= np.sqrt(eig[-protocol['rank_scale']])
    if ablation == 'shared_contrast':
        signal[:] = signal[0]
    scale = .4/np.max(np.abs(signal))
    images = np.full((3, n, 16, 16), .5)
    images[:, :, 4:12, 4:12] += scale*signal.reshape(3, n, 8, 8)
    pattern = np.ones((16, 16))
    pattern[:, 8:] = -1
    pattern[4:12, 4:12] = 0
    pattern /= np.linalg.norm(pattern)
    beta = 0. if ablation == 'no_background' else protocol['beta_ratio']
    bviews = np.tile(b, (3, 1))
    if ablation == 'independent_background':
        for i in (1, 2):
            bviews[i] = rng.permutation(b)
    images += scale*np.sqrt(beta/n)*bviews[:, :, None, None]*pattern[None, None, :, :]
    assert images.min() >= 0 and images.max() <= 1
    features = images.reshape(3, n, -1)
    if protocol['centered']:
        features = features-features.mean(1, keepdims=True)
    if ablation == 'pixel_zscore':
        sd = features.std(1, keepdims=True)
        features = features/np.where(sd > 1e-12, sd, 1.)
    operators = features@features.transpose(0, 2, 1)
    operators /= np.trace(operators, axis1=1, axis2=2)[:, None, None]
    metadata = dict(indices=indices.tolist(), distinct_originals=int(len(np.unique(indices))),
                    pixel_min=float(images.min()), pixel_max=float(images.max()),
                    shared_background_digit_correlation=float(np.dot(2*labels_a-1, b)/n),
                    image_scale=float(scale))
    return images, operators, labels_a, (b > 0).astype(np.int8), metadata


def evaluate(operators, labels_a, labels_b):
    outputs = [solve(operators[list(c)].mean(0)) for c in COALITIONS]
    ref = outputs[0]['labels']
    full = outputs[-1]['labels']
    radii = [pair_distance(ref, out['labels']) for out in outputs[:6]]
    local_radius = max(radii[:3])
    proper_radius = max(radii)
    changed = hamming(ref, full)
    gap = min(out['spectral_gap'] for out in outputs)
    objective_gap = min(out['arc_gap'] for out in outputs)
    stable = gap > 1e-10 and objective_gap > 1e-8
    macro = pair_distance(ref, full) >= .30
    record = dict(stable=stable, local_consensus=local_radius == 0,
                  proper_consensus=proper_radius == 0,
                  single_exact_macro=stable and local_radius == 0 and macro,
                  strict_macro=stable and proper_radius == 0 and macro,
                  approximate_macro=stable and local_radius <= .10 and macro,
                  local_radius=float(local_radius), proper_radius=float(proper_radius),
                  changed_objects=changed, changed_pairs_fraction=pair_distance(ref, full),
                  proper_to_digit=[hamming(o['labels'], labels_a) for o in outputs[:6]],
                  full_to_digit=hamming(full, labels_a), full_to_background=hamming(full, labels_b),
                  min_spectral_gap=gap, min_arc_gap=objective_gap,
                  labels=[out['labels'].tolist() for out in outputs])
    return record, outputs


def summarize(records):
    keys = ('stable', 'local_consensus', 'proper_consensus', 'single_exact_macro',
            'strict_macro', 'approximate_macro')
    strict = [r for r in records if r['strict_macro']]
    return dict(trials=len(records), **{key: sum(r[key] for r in records) for key in keys},
                strict_digit_to_background=sum(max(r['proper_to_digit']) == 0 and
                                                r['full_to_background'] == 0 for r in strict),
                strict_changed_range=[min(r['changed_objects'] for r in strict),
                                      max(r['changed_objects'] for r in strict)] if strict else None,
                minimum_spectral_gap=min(r['min_spectral_gap'] for r in records),
                minimum_arc_gap=min(r['min_arc_gap'] for r in records))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--trials', type=int, default=100)
    args = parser.parse_args()
    start = time.perf_counter()
    manifest = dict(confirmation_seed=2026111700, trials=args.trials,
                    development_pool='First 64 original images of each digit',
                    confirmation_pool='All remaining originals of each digit; no overlap with development',
                    protocols=PROTOCOLS,
                    parameter_selection='Unique 4/5 selection used the development originals; confirmation generation rules were frozen before their repeated-task runs',
                    exploration_provenance='Initial 0/1 mechanism probes sampled the full 0/1 pool. Those confirmation batches are fixed-parameter repeated-task checks. The unique 4/5 protocol used only first-64 development originals before confirmation; other 4/5 originals were untouched at selection. Transfer pairs 2/3, 6/7, 8/9 use originals unused during initial mechanism exploration.',
                    features='Rendered 16x16 real digit contrasts plus a signed border brightness factor',
                    source_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    data_hash=hashlib.sha256(DATA.data.tobytes()+DATA.target.tobytes()).hexdigest())
    save(ROOT/'confirmation_protocol.json', manifest)
    result = dict(protocol=manifest, batches=[])
    for pi, protocol in enumerate(PROTOCOLS):
        records = []
        saved_strict_witness = False
        for trial in range(args.trials):
            images, ss, a, b, meta = make_images(protocol, 2026111700+trial)
            rec, outputs = evaluate(ss, a, b)
            rec.update(trial=trial, metadata=meta)
            records.append(rec)
            if trial == 0 or (rec['strict_macro'] and not saved_strict_witness):
                suffix = '_witness.npz' if rec['strict_macro'] else '_first_task.npz'
                np.savez_compressed(ROOT/(protocol['name']+suffix),
                                    images=images, operators=ss, digit_labels=a,
                                    background_labels=b,
                                    source_indices=np.asarray(meta['indices']), trial=trial,
                                    partitions=np.array([o['labels'] for o in outputs]),
                                    embeddings=np.array([o['embedding'] for o in outputs]))
                saved_strict_witness |= rec['strict_macro']
        row = dict(name=protocol['name'], summary=summarize(records), records=records)
        result['batches'].append(row)
        save(ROOT/'confirmation_results.json', result)
        print(json.dumps(dict(name=protocol['name'], **row['summary'])), flush=True)
    # Matched ablations of the main controlled protocol.
    ablations = []
    for ablation in ('shared_contrast', 'no_background', 'independent_background', 'pixel_zscore'):
        records = []
        for trial in range(args.trials):
            _, ss, a, b, _ = make_images(PROTOCOLS[0], 2026111700+trial, ablation=ablation)
            rec, _ = evaluate(ss, a, b)
            records.append(rec)
        row = dict(ablation=ablation, summary=summarize(records))
        ablations.append(row)
        save(ROOT/'ablation_results.json', ablations)
        print(json.dumps(row), flush=True)
    result['seconds'] = time.perf_counter()-start
    save(ROOT/'confirmation_results.json', result)


if __name__ == '__main__':
    main()
