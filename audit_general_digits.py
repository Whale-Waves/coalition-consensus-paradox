from pathlib import Path
import base64
import hashlib
import json
import sys
import zlib
import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
from circle_two_means import solve_operator
from search_larger_tasks import features, sources

OUT = ROOT / 'results/general_reversal'
OUT.mkdir(parents=True, exist_ok=True)
archive = json.loads((ROOT / 'results/SEARCH_AUDIT_COMPACT.json').read_text(encoding='utf-8'))
image_data = np.load(str(ROOT / 'results/digits_audit_arrays.npz'))
images = image_data['images']
cache = np.load(str(ROOT / 'results/data/common_target_sources.npz'))
records = []
names = ['results/exact_digits_search.json',
         'results/exact_digits_search_local.json',
         'results/v12/circle_search_n16.json',
         'results/v12/circle_search_n32.json',
         'results/v12/circle_search_n64.json',
         'results/v12/circle_search_overlap_n16.json',
         'results/v12/circle_search_overlap_n32.json',
         'results/v12/circle_search_overlap_n64.json']

with threadpool_limits(limits=1):
    for name in names:
        run = archive['runs'][name]
        n, budget = run['n'], run['budget']
        protocol = 'G' if name == 'results/exact_digits_search.json' else ('O' if 'overlap' in name else 'L')
        flags = np.frombuffer(zlib.decompress(base64.b64decode(run['flags_zlib_base64'])), dtype=np.uint8)
        rng = np.random.default_rng(run['seed'])
        samples = np.array([np.sort(rng.choice(300, n, replace=False)) for _ in range(budget)])
        selected = np.flatnonzero(flags & 1)
        if n == 8 and protocol == 'L':
            assert np.array_equal(selected, cache['trials'])
            assert np.array_equal(samples[selected], cache['indices'])
        fs = features(images) if protocol == 'L' else [images[:, :, j:j+6].reshape(len(images), -1) for j in (0, 1, 2)]
        cases = []
        for trial in selected:
            idx = samples[trial]
            if protocol == 'G':
                ss = np.asarray([image_data['operator_%d' % i][np.ix_(idx, idx)].copy() for i in (1, 2, 3)])
                ss /= np.trace(ss, axis1=1, axis2=2)[:, None, None]
            else:
                ss = sources(fs, idx)
            single = [solve_operator(s) for s in ss]
            local = single[0]['labels']
            assert all(np.array_equal(x['labels'], local) for x in single)
            full = solve_operator(ss.mean(axis=0))
            boundary = full['arc_gap'] < 1e-8 or full['eigengap'] < 1e-10
            changed = not np.array_equal(local, full['labels'])
            mismatch = int(np.count_nonzero(local != full['labels']))
            pair_difference = mismatch * (n - mismatch)
            X = full['embedding']
            local_score = sum(float(np.sum(X[local == c].sum(axis=0)**2)) / np.count_nonzero(local == c) for c in (0, 1))
            loss = full['score'] - local_score
            if flags[trial] & 4:
                assert changed and not boundary
            cases.append({'trial': int(trial), 'indices': idx.tolist(),
                          'all_proper_consensus': bool(flags[trial] & 2),
                          'strict_event': bool(flags[trial] & 4),
                          'changed': changed, 'grand_boundary': boundary,
                          'changed_pairs': pair_difference,
                          'pair_fraction': pair_difference / (n * (n - 1) / 2),
                          'normalized_objective_difference': float(loss) / n,
                          'full_gap': full['arc_gap'], 'full_eigengap': full['eigengap']})
        altered = [c for c in cases if c['changed'] and not c['grand_boundary']]
        assert sum(c['strict_event'] for c in cases) == run['counts']['reversed']
        proper = [c for c in cases if c['all_proper_consensus']]
        assert sum(c['changed'] and not c['grand_boundary'] for c in proper) == run['counts']['reversed']
        summary = {'name': name, 'protocol': protocol, 'n': n, 'budget': budget,
                   'singletons': len(cases), 'proper': len(proper),
                   'strict_reversals': sum(c['strict_event'] for c in cases),
                   'basic_reversals': len(altered),
                   'grand_boundary': sum(c['grand_boundary'] for c in cases),
                   'basic_conditional_rate': len(altered) / len(cases) if cases else None,
                   'strict_conditional_rate': run['counts']['reversed'] / len(proper) if proper else None,
                   'changed_pair_fraction_mean': float(np.mean([c['pair_fraction'] for c in altered])) if altered else None,
                   'changed_pair_fraction_range': [min(c['pair_fraction'] for c in altered), max(c['pair_fraction'] for c in altered)] if altered else None,
                   'strict_pair_fractions': [c['pair_fraction'] for c in cases if c['strict_event']],
                   'cases': cases}
        records.append(summary)
        print(json.dumps({k: v for k, v in summary.items() if k != 'cases'}, ensure_ascii=False), flush=True)

output = {'purpose': 'Recompute fixed original singleton-consensus tasks, measuring the effect of the all-proper-face requirement.',
          'new_search': False, 'interval_certification_rerun': False,
          'records': records,
          'source_hashes': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in (ROOT / 'code/search_larger_tasks.py', ROOT / 'code/circle_two_means.py',
                                      ROOT / 'results/SEARCH_AUDIT_COMPACT.json')}}
(OUT / 'digit_summary.json').write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding='utf-8')
