"""Check coupled reversals and directional margins on the archived real paths.

The Taylor estimates use a numerically active global competitor. Root and curvature diagnostics
are floating-point calculations; the existing interval certificates remain the
certificates for the three fixed strict image events.
"""
import os
for _key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_key] = '1'
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq, minimize_scalar
from circle_two_means import solve_operator

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/positive_gap'


def save(name, value):
    OUT.mkdir(exist_ok=True)
    (OUT/name).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def projector(labels):
    a = np.asarray(labels, dtype=float)
    return np.outer(a, a)/a.sum()+np.outer(1-a, 1-a)/(len(a)-a.sum())


def state(s, d=None, second=False):
    values, u = eigh(s, check_finite=False)
    n = len(s); r = n-2
    p = u[:, r:]@u[:, r:].T
    diag = np.diag(p)
    scale = np.sqrt(diag)
    k = p/scale[:, None]/scale[None, :]
    out = dict(kernel=k, gap=float(values[r]-values[r-1]), rho=float(scale.min()), p=p)
    if d is None:
        return out
    du = u.T@d@u
    z = du[:r, r:]/(values[r:][None, :]-values[:r, None])
    h = np.zeros((n, n)); h[:r, r:] = z; h[r:, :r] = z.T
    dp = u@h@u.T
    a = np.diag(dp)/diag
    rates = a[:, None]+a[None, :]
    out['dk'] = (dp-.5*rates*p)/scale[:, None]/scale[None, :]
    if second:
        comm = du@h-h@du
        hh = np.zeros((n, n))
        hh[:r, :r] = 2*z@z.T
        hh[r:, r:] = -2*z.T@z
        hh[:r, r:] = 2*comm[:r, r:]/(values[r:][None, :]-values[:r, None])
        hh[r:, :r] = hh[:r, r:].T
        ddp = u@hh@u.T
        b = np.diag(ddp)/diag
        factors = .25*rates**2-.5*(b[:, None]+b[None, :])+ .5*(a[:, None]**2+a[None, :]**2)
        out['ddk'] = (ddp-rates*dp+factors*p)/scale[:, None]/scale[None, :]
        out['dp_fro'] = float(np.linalg.norm(dp, 'fro'))
        out['ddp_fro'] = float(np.linalg.norm(ddp, 'fro'))
    return out


def reference(n):
    f = np.tile([1., -1.], n//2)/np.sqrt(n)
    x = np.repeat(np.tile([1., 1., -1., -1.], n//8), 2)
    y = np.repeat(np.tile([1., -1., 1., -1.], n//8), 2)
    v1, v2 = f*x, f*y
    hs = [v1, -.5*v1+np.sqrt(3)/2*v2, -.5*v1-np.sqrt(3)/2*v2]
    aa = np.stack([np.sqrt(.9)*f+np.sqrt(.1)*h for h in hs])
    z = np.r_[np.ones(n//4), -np.ones(n//4)]
    g = np.repeat(z, 2)/np.sqrt(n)
    base = np.ones((n, n))/n+.05*(np.eye(n)-np.ones((n, n))/n)
    ss = np.stack([base+.25*np.outer(a, a)+.22825*np.outer(g, g) for a in aa])
    return ss, f, g, np.column_stack([f, v1, v2, g])


def same(a, b):
    return bool(np.array_equal(a, b) or np.array_equal(a, 1-np.asarray(b)))


def math_checks():
    rng = np.random.default_rng(2026111481)
    first_error = second_error = 0.
    for _ in range(60):
        n = 8; x = rng.normal(size=(n, n)); s = x@x.T+np.diag(np.arange(n))
        d = rng.normal(size=(n, n)); d = (d+d.T)/10
        st = state(s, d, True); step = 1e-4
        left, right = state(s-step*d, d), state(s+step*d, d)
        first_error = max(first_error, float(np.linalg.norm((right['kernel']-left['kernel'])/(2*step)-st['dk'])/max(1, np.linalg.norm(st['dk']))))
        second_error = max(second_error, float(np.linalg.norm((right['dk']-left['dk'])/(2*step)-st['ddk'])/max(1, np.linalg.norm(st['ddk']))))
        norm = np.linalg.norm(d, 2); gap = st['gap']
        assert st['dp_fro'] <= 2*norm/gap+1e-10
        assert st['ddp_fro'] <= 16*norm**2/gap**2+1e-10
    assert first_error < 1e-6 and second_error < 1e-6
    rows = []
    for n, gamma in itertools.product((8, 32, 64), (1e-7, 1e-6, 2e-6)):
        ss, f, g, basis = reference(n)
        coupled = ss+gamma*(np.outer(f, g)+np.outer(g, f))
        target_a, target_c = (f>0).astype(int), (g>0).astype(int)
        weights = []
        for pair in itertools.combinations(range(3), 2):
            for t in np.linspace(0, 1, 101):
                w = np.zeros(3); w[list(pair)] = [t, 1-t]; weights.append(w)
        for w in weights:
            assert same(solve_operator(np.einsum('i,ijk->jk', w, coupled))['labels'], target_a)
        full = solve_operator(coupled.mean(0))
        assert same(full['labels'], target_c)
        if n == 8:
            # Independent enumeration of every unlabelled bipartition.
            labs = np.column_stack([np.zeros(127, dtype=int), (np.arange(1,128)[:,None]>>np.arange(7))&1])
            qs = np.stack([projector(a) for a in labs])
            for w in weights+[np.ones(3)/3]:
                matrix = np.einsum('i,ijk->jk', w, coupled)
                scores = np.einsum('cij,ij->c', qs, state(matrix)['kernel'])
                win = np.argsort(scores)[-2:]
                assert scores[win[-1]]-scores[win[-2]] > 1e-7
                assert same(labs[win[-1]], target_c if min(w)>0 else target_a)
        gaps = []
        for pair in itertools.combinations(range(3), 2):
            start = coupled[list(pair)].mean(0); end = coupled.mean(0)
            left = basis.T@start@basis; delta = basis.T@(end-start)@basis
            def gap(t):
                ev = np.linalg.eigvalsh(left+t*delta)
                return float(ev[-1]-ev[-2])
            opt = minimize_scalar(gap, bounds=(0,1), method='bounded', options={'xatol':1e-14})
            gaps.append(min(gap(0), gap(1), opt.fun))
        changed = int(min(np.count_nonzero(target_a!=full['labels']),np.count_nonzero(target_a==full['labels'])))
        pair_distance = 2*changed*(n-changed)/(n*(n-1))
        assert changed == n//2 and abs(pair_distance-n/(2*(n-1)))<1e-12
        assert min(gaps)>0 and coupled.min()>0
        row = dict(n=n, gamma=gamma, proper_readouts=len(weights), exhaustive_readouts=len(weights)+1 if n==8 else 0,
                   minimum_path_gap_numerical=float(min(gaps)), changed_objects=changed, pair_distance=pair_distance)
        rows.append(row); print('coupled', row, flush=True)
    save('math_checks.json', dict(derivative_cases=60, first_relative_error=first_error,
         second_relative_error=second_error, coupled=rows, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))


def _image_sources(images):
    n_img = len(images)
    gy, gx = np.gradient(images.astype(float), axis=(1, 2))
    feats = (images[:, :, :4].reshape(n_img, -1),
             images[:, :, 4:].reshape(n_img, -1),
             np.hypot(gx, gy).reshape(n_img, -1))
    ops = []
    for f in feats:
        sd = f.std(axis=0)
        sd[sd == 0] = 1
        z = (f - f.mean(axis=0)) / sd
        op = z @ z.T
        ops.append(op / np.trace(op))
    return ops


def _get_inputs(spec):
    from sklearn.datasets import load_digits
    from search_larger_tasks import sources as crop_sources, features as digit_features
    from run_general_reversal import sources as native_sources
    if spec['source'] == 'digits':
        pixels = load_digits().images.astype(float)
        if spec['name'] == 'development':
            return lambda idx: np.asarray(_image_sources(pixels[idx]))
        fs = digit_features(pixels) if spec['protocol'] == 'L' else [
            pixels[:, :, j:j+6].reshape(len(pixels), -1) for j in (0, 1, 2)]
        return lambda idx: np.asarray(crop_sources(fs, idx))
    data = np.load(ROOT/'results/general_reversal/native_source_grams.npz')
    grams = data['grams%d' % (0 if spec['source'] == '3Sources' else 1)]
    return lambda idx: np.asarray(native_sources(grams, idx))


def inputs():
    from verify_class_pair_scale import make_operators
    from sklearn.datasets import load_digits
    manifest = json.loads((ROOT/'results/fusion_margin/cohort_manifest.json').read_text(encoding='utf-8'))
    archived = json.loads((ROOT/'results/detection_analysis/mechanisms.json').read_text(encoding='utf-8'))
    images = load_digits().images.astype(float)
    features = [images[:, :, j:j+6].reshape(len(images), -1) for j in (0,1,2)]
    scales = json.loads((ROOT/'results/scale_analysis/independent_scale_results.json').read_text(encoding='utf-8'))
    for batch in archived['batches']:
        name, n = batch['name'], batch['n']
        if name == 'class_pair_O':
            source = next(b for b in scales['batches'] if b['n']==n)['events']
            records = {str(r['task']):r for r in source}
            make = lambda idx: make_operators(features, idx)
        else:
            spec = next(s for s in manifest['cohorts'] if s['name']==name)
            source = json.loads((ROOT/'results/fusion_margin'/(name+'.json')).read_text(encoding='utf-8'))['records']
            records = {str(r['identity']):r for r in source}
            make = _get_inputs(spec)
        for case in batch['cases']:
            rec = records[str(case['task'])]
            ops = np.array(make(np.array(rec['indices'])))
            # Use the first archived eligible face, without selecting by accuracy.
            face = case['paths'][0]['start_views']
            yield name, n, str(case['task']), ops[face].mean(0), ops.mean(0), np.array(rec['A'])


def path_checks():
    rows = []; example = None
    for name,n,task,start,end,a in inputs():
        d = end-start
        left = 0.
        for right in np.linspace(0,1,33)[1:]:
            b = solve_operator(start+right*d)['labels']
            if not same(a,b):break
            left = float(right)
        else:raise AssertionError('no sampled change')
        diff = projector(a)-projector(b)
        def margin(t, derivatives=False):
            st = state(start+t*d, d if derivatives else None, derivatives)
            out = dict(t=float(t), margin=float(np.sum(st['kernel']*diff)), gap=st['gap'], rho=st['rho'])
            if derivatives:
                out.update(slope=float(np.sum(st['dk']*diff)), curvature=float(np.sum(st['ddk']*diff)))
            return out
        for refinement in range(n+10):
            root = brentq(lambda t:margin(t)['margin'], left, right, xtol=1e-13)
            root_state = state(start+root*d)
            best = solve_operator(start+root*d)
            root_global_excess = best['score']-float(np.sum(root_state['kernel']*projector(a)))
            if root_global_excess<1e-7:break
            b = best['labels']; diff = projector(a)-projector(b); right=root
        else:raise AssertionError('global competitor refinement failed')
        at_root = margin(root,True)
        assert at_root['gap']>0
        root_state = state(start+root*d)
        best = solve_operator(start+root*d)
        root_global_excess = best['score']-float(np.sum(root_state['kernel']*projector(a)))
        width = min(.01,root/4,(1-root)/4)
        base = margin(root-width,True)
        if base['slope'] >= 0 or base['margin'] <= 0:
            width /= 100; base = margin(root-width,True)
        predicted = base['t']-base['margin']/base['slope']
        step = min(1e-5,width/100)
        derivative_fd = (-margin(root+2*step)['margin']+8*margin(root+step)['margin']-8*margin(root-step)['margin']+margin(root-2*step)['margin'])/(12*step)
        side_step = min(1e-7, width/1000)
        before = solve_operator(start+(root-side_step)*d)
        after = solve_operator(start+(root+side_step)*d)
        local_switch = same(before['labels'], a) and same(after['labels'], b)
        samples = [margin(t,True) for t in np.linspace(base['t'],root+width,17)]
        # This is an observed curvature envelope, not an interval upper bound.
        observed_curvature = max(abs(s['curvature']) for s in samples)
        offset = root-base['t']
        remainder = abs(at_root['margin']-base['margin']-offset*base['slope'])
        row = dict(batch=name,n=n,task=task,root=root,root_gap=at_root['gap'],slope=at_root['slope'],
            root_global_excess=root_global_excess,globally_active=bool(root_global_excess<1e-7),
            local_global_switch=bool(local_switch),side_step=side_step,
            before_arc_gap=float(before['arc_gap']),after_arc_gap=float(after['arc_gap']),
            derivative_fd_error=abs(derivative_fd-at_root['slope']),base=base,
            predicted_root=predicted,absolute_root_error=abs(predicted-root),
            relative_local_error=abs(predicted-root)/width,observed_curvature=observed_curvature,
            observed_taylor_remainder=remainder,observed_curvature_envelope=.5*observed_curvature*offset**2,
            locally_changed_objects=int(min(np.count_nonzero(a!=b),np.count_nonzero(a==b))),
            competitor_refinements=refinement)
        rows.append(row)
        if example is None and root>.05:
            example=dict(batch=name,n=n,task=task,root=root,base=base,states=[margin(t,True) for t in np.linspace(max(0,root-3*width),min(1,root+3*width),201)])
        if len(rows)%20==0:print('real paths',len(rows),flush=True)
    assert len(rows)==323
    groups=[]
    for label,subset in [('固定批次',[r for r in rows if r['n']<=16]),('类别对32--128',[r for r in rows if r['n']>=32])]:
        group=dict(name=label,count=len(subset),negative_slopes=sum(r['slope']<0 for r in subset),
            globally_active=sum(r['globally_active'] for r in subset),
            local_global_switches=sum(r['local_global_switch'] for r in subset),
            median_local_root_error=float(np.median([r['relative_local_error'] for r in subset])),
            max_fd_error=max(r['derivative_fd_error'] for r in subset),
            median_remainder=float(np.median([r['observed_taylor_remainder'] for r in subset])))
        groups.append(group);print(group,flush=True)
    assert all(r['globally_active'] for r in rows)
    assert all(r['local_global_switch'] for r in rows)
    save('real_paths.json',dict(selection='first archived eligible face; first sampled loss of A on a 33-point grid; refine competitors until their tied score attains the global numerical optimum',
        curvature_status='sampled analytic second derivatives, numerical diagnostics',groups=groups,records=rows,example=example,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))


def figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from paper_figure_style import apply_style, PALETTE
    apply_style()
    report=json.loads((OUT/'real_paths.json').read_text(encoding='utf-8'))
    fig,axes=plt.subplots(1,2,figsize=(7.4,2.45),constrained_layout=True)
    ss,f,g,basis=reference(8); start=ss[:2].mean(0); end=ss.mean(0)
    def gap(t,gamma):
        mat=basis.T@((1-t)*start+t*end+gamma*(np.outer(f,g)+np.outer(g,f)))@basis
        ev=np.linalg.eigvalsh(mat);return ev[-1]-ev[-2]
    zero=minimize_scalar(lambda t:gap(t,0),bounds=(0,1),method='bounded',options={'xatol':1e-14}).x
    ts=np.linspace(zero-.001,zero+.001,801)
    for gamma,color in [(0,PALETTE['gray']),(1e-6,PALETTE['blue']),(2e-6,PALETTE['vermilion'])]:
        axes[0].plot((ts-zero)*1e3,[gap(t,gamma)*1e6 for t in ts],color=color,label=r'$\gamma='+('0' if gamma==0 else r'%d\times10^{-6}'%round(gamma*1e6))+'$')
    axes[0].axvline(0,color=PALETTE['gray'],ls='--',lw=.8)
    axes[0].set(xlabel=r'$(t-t_\times)\times10^3$',ylabel=r'$(\lambda_2-\lambda_3)\times10^6$',title='(a) Coupling opens the spectral gap')
    axes[0].legend(fontsize=8.5)
    ex=report['example']; points=ex['states']; base=ex['base'];t=np.array([p['t'] for p in points])
    truth=np.array([p['margin'] for p in points]);linear=base['margin']+(t-base['t'])*base['slope']
    axes[1].plot(t,truth,color=PALETTE['blue'],label='Objective difference')
    axes[1].plot(t,linear,color=PALETTE['vermilion'],ls='--',label='Local linear prediction')
    axes[1].axhline(0,color=PALETTE['gray'],ls=':',lw=.9)
    axes[1].axvline(ex['root'],color=PALETTE['gray'],ls='--',lw=.9,label='Located crossing')
    axes[1].set(xlabel='Path parameter $t$',ylabel=r'$\mu_{AB}(t)$',title='(b) A real reversal under a positive gap')
    axes[1].legend(fontsize=8.5)
    for ax in axes:ax.grid()
    for suffix in ('pdf','png'):fig.savefig(ROOT/'figures'/('positive_gap_bridge.'+suffix),dpi=300,bbox_inches='tight')
    plt.close(fig)
    table=['\\begin{table}[htbp]\\centering\\small',
      '\\caption{正谱间隔路径的方向性检验。每个任务采用第一条存档合格真面路径，细化初始划分的活动全局竞争者。误差为局部线性零点预测误差除以起点至数值零点的距离；导数误差由五点中心差分计算。}\\label{tab:directional-path-check}',
      '\\begin{tabular}{lrrrr}\\toprule','批次 & 路径数 & 负斜率零点 & 相对预测误差中位数 & 最大导数误差\\\\\\midrule']
    for row in report['groups']:
        mantissa, exponent = ('%.1e'%row['max_fd_error']).split('e')
        derivative_error = mantissa+r'\times10^{'+str(int(exponent))+'}'
        table.append('%s & %d & %d & %.2f\\%% & $%s$\\\\'%(row['name'],row['count'],row['negative_slopes'],100*row['median_local_root_error'],derivative_error))
    table+=['\\bottomrule\\end{tabular}\\end{table}']
    (OUT/'directional_table.tex').write_text('\n'.join(table)+'\n',encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['math','paths','figures','all'],default='all');args=p.parse_args()
    if args.mode in ('math','all'):math_checks()
    if args.mode in ('paths','all'):path_checks()
    if args.mode in ('figures','all'):figures()
