"""Independent readout, tensor-spectrum and path checks for pixel interventions.

The image generator is shared with the experiment. Spectral decomposition,
circle scoring, event counting and path extension are recomputed here.
Path bounds use binary64 arithmetic, not outward-rounded interval arithmetic.
"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from run_two_factor_intervention import DATA, PROTOCOLS, make_images

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT/'results/two_factor_intervention'
COALITIONS = [c for k in (1, 2, 3) for c in itertools.combinations(range(3), k)]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def distance(a, b):
    h = int(np.count_nonzero(np.asarray(a) != b))
    return min(h, len(a)-h)


def readout(s):
    values, vectors = np.linalg.eigh(s)
    u = vectors[:, -2:]
    rows = np.linalg.norm(u, axis=1)
    assert rows.min() > 1e-12
    x = u/rows[:, None]
    n = len(x)
    order = np.argsort(np.arctan2(x[:, 1], x[:, 0]), kind='stable')
    prefix = np.vstack((np.zeros(2), np.cumsum(x[order], axis=0)))
    left, right = np.triu_indices(n, 1)
    sizes = right-left
    sums = prefix[right]-prefix[left]
    scores = np.einsum('ij,ij->i', sums, sums)/sizes
    rest = prefix[-1]-sums
    scores += np.einsum('ij,ij->i', rest, rest)/(n-sizes)
    best = int(np.argmax(scores))
    labels = np.zeros(n, dtype=np.int8)
    labels[order[left[best]:right[best]]] = 1
    labels ^= labels[0]
    # A different eigensolver may rotate the basis; labels and objective persist.
    return dict(labels=labels, eigengap=float(values[-2]-values[-3]),
                row_min=float(rows.min()), vectors=u,
                objective=float(scores[best]))


def evaluate(ss, archived=None):
    solved = [readout(ss[list(c)].mean(0)) for c in COALITIONS]
    labels = [r['labels'] for r in solved]
    if archived is not None:
        assert all(distance(a, np.asarray(b)) == 0
                   for a, b in zip(labels, archived['labels']))
    n = len(ss[0])
    h = distance(labels[0], labels[-1])
    local = max(2*distance(labels[0], a)*(n-distance(labels[0], a))/(n*(n-1))
                for a in labels[:3])
    proper = all(distance(labels[0], a) == 0 for a in labels[:6])
    macro = 2*h*(n-h)/(n*(n-1)) >= .30
    record = dict(local_consensus=local == 0, proper_consensus=proper,
                  single_exact_macro=local == 0 and macro,
                  strict_macro=proper and macro,
                  approximate_qualified=local <= .10,
                  approximate_macro=local <= .10 and macro,
                  changed_objects=h)
    if archived is not None:
        for key in ('local_consensus', 'proper_consensus', 'single_exact_macro',
                    'strict_macro', 'approximate_macro', 'changed_objects'):
            assert record[key] == archived[key], (key, record[key], archived[key])
    return record


def counts(records):
    keys = ('local_consensus', 'proper_consensus', 'single_exact_macro',
            'strict_macro', 'approximate_qualified', 'approximate_macro')
    return dict(trials=len(records), **{key: sum(r[key] for r in records) for key in keys})


def inspect_tensor(ss, indices):
    z = DATA.data[np.asarray(indices)[::16]].astype(float)/16
    z -= z.mean(0)
    z -= z.mean(1)[:, None]
    shape = z@z.T
    ev = np.linalg.eigvalsh(shape)
    ratio = float(ev[-1]/ev[-2])
    shape /= ev[-2]
    patterns = np.repeat(np.asarray(list(itertools.product((.5, 1.), repeat=3))), 2, axis=0)
    profiles = patterns.T/np.linalg.norm(patterns.T, axis=1)[:, None]
    gram = profiles@profiles.T
    assert np.max(np.abs(gram-(.1*np.eye(3)+.9*np.ones((3, 3))))) < 1e-14
    n = len(ss[0])
    background = np.tile([-1., 1.], n//2)/np.sqrt(n)
    error = 0.
    for i in range(3):
        model = np.kron(shape, np.outer(profiles[i], profiles[i]))
        model += (113/120)*np.outer(background, background)
        model /= np.trace(model)
        error = max(error, float(np.max(np.abs(model-ss[i]))))
    assert 1 < ratio < 19
    assert error < 1e-13
    return ratio, error


def inspect_path(s0, s1):
    d = s1-s0
    norm = float(np.max(np.abs(np.linalg.eigvalsh(d))))
    endpoint_norm = max(float(np.linalg.eigvalsh(s0)[-1]),
                        float(np.linalg.eigvalsh(s1)[-1]))
    nodes = {}
    def node(t):
        if t not in nodes:
            val, vec = np.linalg.eigh(s0+t*d)
            u = vec[:, -2:]
            nodes[t] = (float(val[-2]-val[-3]),
                        float(np.linalg.norm(u, axis=1).min()), u)
        return nodes[t]
    pending = [(j/128, (j+1)/128) for j in range(128)]
    accepted = []
    while pending:
        a, b = pending.pop()
        ga, ra, _ = node(a)
        gb, rb, _ = node(b)
        near = norm*(b-a)/2
        gap = min(ga, gb)-2*near
        # A nearest endpoint is at most half an interval away. The same
        # Davis--Kahan bound controls every row norm of a spectral factor.
        projection_error = 2*near/(min(ga, gb)-near) if near < min(ga, gb)/2 else np.inf
        row = min(ra, rb)-projection_error
        if gap > 0 and row > 0:
            accepted.append((gap, row))
        else:
            assert b-a > 2**-24, 'Path needs stronger numerical bounds'
            middle = (a+b)/2
            pending.extend(((a, middle), (middle, b)))
    _, _, u0 = node(0.)
    _, _, u1 = node(1.)
    rotation = np.sqrt(max(0., 1-np.linalg.svd(u0.T@u1, compute_uv=False)[-1]**2))
    lower = min(x[0] for x in accepted)
    return dict(gap_lower=lower, relative_gap_lower=lower/endpoint_norm,
                row_lower=min(x[1] for x in accepted), endpoint_rotation=float(rotation),
                evaluated_nodes=len(nodes), accepted_intervals=len(accepted), D_norm=norm)


def main():
    frozen = json.loads((OUT/'confirmation_results.json').read_text(encoding='utf-8'))
    reports = []
    shape_ratios, model_errors = [], []
    original_count = states = 0
    for protocol in PROTOCOLS[:2]:
        batch = next(b for b in frozen['batches'] if b['name'] == protocol['name'])
        records = []
        for archived in batch['records']:
            _, ss, _, _, meta = make_images(protocol, 2026111700+archived['trial'])
            assert meta['indices'] == archived['metadata']['indices']
            if protocol['name'] == 'unique_centered':
                assert meta['distinct_originals'] == 128
                for digit in protocol['classes']:
                    assert not set(meta['indices']) & set(np.flatnonzero(DATA.target == digit)[:64])
                original_count += 1
            else:
                ratio, error = inspect_tensor(ss, meta['indices'])
                shape_ratios.append(ratio)
                model_errors.append(error)
            records.append(evaluate(ss, archived))
            states += 7
        reports.append(dict(name=protocol['name'], counts=counts(records)))
        print(json.dumps(reports[-1]), flush=True)
    ablations = []
    for name in ('shared_contrast', 'no_background', 'independent_background', 'pixel_zscore'):
        records = []
        for trial in range(100):
            _, ss, _, _, _ = make_images(PROTOCOLS[0], 2026111700+trial, ablation=name)
            records.append(evaluate(ss))
            states += 7
        ablations.append(dict(name=name, counts=counts(records)))
        print(json.dumps(ablations[-1]), flush=True)
    scales = []
    for n, trials in ((512, 30), (1024, 10)):
        records = []
        for trial in range(trials):
            _, ss, _, _, _ = make_images(PROTOCOLS[0], 2026111800+trial, n=n)
            records.append(evaluate(ss))
            states += 7
        scales.append(dict(n=n, source_images=n//16, counts=counts(records)))
        print(json.dumps(scales[-1]), flush=True)
    unique = next(b for b in frozen['batches'] if b['name'] == 'unique_centered')
    paths = []
    for archived in unique['records']:
        if not archived['strict_macro']:
            continue
        _, ss, _, _, _ = make_images(PROTOCOLS[1], 2026111700+archived['trial'])
        face_paths = [dict(face=list(c), **inspect_path(ss[list(c)].mean(0), ss.mean(0)))
                      for c in itertools.combinations(range(3), 2)]
        paths.append(dict(trial=archived['trial'], changed_objects=archived['changed_objects'],
                          max_rotation=max(p['endpoint_rotation'] for p in face_paths),
                          paths=face_paths))
        print('Positive-gap paths checked: trial', archived['trial'], flush=True)
    _, ss, _, _, _ = make_images(PROTOCOLS[0], 2026111700)
    gram = .1*np.eye(3)+.9*np.ones((3, 3))
    def support(t):
        w = np.array([.5-t/6, .5-t/6, t/3])
        return np.linalg.eigvalsh(np.sqrt(w)[:, None]*gram*np.sqrt(w)[None, :])[-1]
    root = brentq(lambda t: support(t)-113/120, 0, 1, xtol=1e-14)
    at_root = np.linalg.eigvalsh((1-root)*ss[:2].mean(0)+root*ss.mean(0))
    background = np.tile([-1., 1.], 64)/np.sqrt(128)
    coupling = max(np.linalg.norm(s@background-(background@s@background)*background) for s in ss)
    proof = dict(shape_ratio_min=min(shape_ratios), shape_ratio_max=max(shape_ratios),
                 maximum_tensor_entry_error=max(model_errors), crossing_parameter=root,
                 crossing_gap=float(at_root[-2]-at_root[-3]), cross_block_response=float(coupling))
    hashes = {f.relative_to(PROJECT).as_posix(): digest(f) for f in [
        Path(__file__).resolve(), PROJECT/'code/run_two_factor_intervention.py',
        OUT/'confirmation_results.json', OUT/'ablation_results.json',
        OUT/'scale_results.json', OUT/'confirmation_protocol.json']}
    result = dict(status='PASS', independent_states=states,
                  distinct_image_disjoint_tasks=original_count, batches=reports,
                  ablations=ablations, scales=scales, tensor_checks=proof,
                  positive_gap_witnesses=paths, numerical_scope='binary64 Weyl and projector bounds',
                  source_hashes=hashes)
    (OUT/'verification.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(dict(status='PASS', independent_states=states, tensor_checks=proof)), flush=True)


if __name__ == '__main__':
    main()
