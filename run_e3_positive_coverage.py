import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
import json
import gzip
import struct
import pathlib
from itertools import combinations
from time import perf_counter
import numpy as np
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.datasets import load_digits

CODE_DIR = pathlib.Path(__file__).resolve().parent
PROJECT = CODE_DIR.parent
_DEFAULT_ARCHIVE = CODE_DIR / 'data' / 'operator_pools'
ARCHIVE_DIR = pathlib.Path(os.environ.get(
    'COALITION_ARCHIVE_DIR',
    str(_DEFAULT_ARCHIVE if _DEFAULT_ARCHIVE.exists() else PROJECT.parent / 'baseline_audit_20261107'),
))
_DEFAULT_MNIST = CODE_DIR / 'data' / 'mnist'
MNIST_DIR = pathlib.Path(os.environ.get(
    'COALITION_MNIST_DIR',
    str(_DEFAULT_MNIST if _DEFAULT_MNIST.exists() else PROJECT.parent / 'large_multiview_benchmark' / 'data'),
))
OUT_PATH = PROJECT / 'results' / 'v26_identifiability' / 'e3_positive_coverage_audit.json'
REAL_MC_OUT_PATH = PROJECT / 'results' / 'v26_identifiability' / 'e3_real_multicluster_audit.json'


def robust_sepdnn_exact(X, labels, rho0=0.0):
    """Exact O(n(r^2 + kr) + n log n) Robust-SepDNN upper bound U_A^DNN (Theorem 5.9)."""
    n, _ = X.shape
    k = int(labels.max()) + 1
    sizes = np.array([(labels == g).sum() for g in range(k)], dtype=float)
    if np.any(sizes == 0):
        return float('inf')
    mus = np.array([X[labels == g].mean(axis=0) for g in range(k)])
    R = X - mus[labels]
    lam_res = float(np.linalg.eigvalsh(R.T @ R)[-1])
    D2 = cdist(X, mus, metric='sqeuclidean')
    own = D2[np.arange(n), labels]
    M_mu = cdist(mus, mus, metric='sqeuclidean')
    c_i = np.full(n, -1e18)
    for g in range(k):
        idx = np.where(labels == g)[0]
        for h in range(k):
            if h == g:
                continue
            c_i[idx] = np.maximum(c_i[idx], 0.25 * M_mu[g, h] - 0.5 * (D2[idx, h] - own[idx]))
    a_i = sizes[labels]
    alpha_max = float(sizes.max())
    delta_A = max(2.0 / n, (n * (n - 1.0) / (2.0 * alpha_max * (n - k + 1.0))) * rho0)
    bps = -2.0 * a_i * c_i
    cands = np.unique(np.concatenate([[lam_res], bps[bps >= lam_res]]))
    best = float('inf')
    for lam in cands:
        val = -(lam - lam_res) * delta_A + 2.0 * float(np.maximum(0.0, lam / (2.0 * a_i) + c_i).sum())
        if val < best:
            best = val
    return best


def peng_wei_separated_sdp_admm(X, labels, rho0=0.0, max_iter=2500, tol=1e-6, rho=1.0):
    """ADMM solver for Peng-Wei DNN SDP with separation constraint tr(Q_A Q) <= k - delta_A."""
    n = len(X)
    k = int(labels.max()) + 1
    K = X @ X.T
    QA = np.zeros((n, n))
    sizes = []
    for g in range(k):
        idx = np.where(labels == g)[0]
        sizes.append(len(idx))
        QA[np.ix_(idx, idx)] = 1.0 / len(idx)
    alpha_max = float(max(sizes))
    delta_A = max(2.0 / n, (n * (n - 1.0) / (2.0 * alpha_max * (n - k + 1.0))) * rho0)
    qa_norm2 = float(np.sum(QA * QA))  # = k
    rhs_sep = k - delta_A
    ones = np.ones(n)

    def proj_affine_sep(M):
        M = 0.5 * (M + M.T)
        # First project onto {X1=1, tr(X)=k}
        r = ones - M @ ones
        t = k - np.trace(M)
        s_r = float(np.sum(r))
        S_b = (s_r - t) / (2.0 * (n - 1))
        a = (t - 2.0 * S_b) / n
        b = (r - (a + S_b) * ones) / n
        P = M + a * np.eye(n) + np.outer(b, ones) + np.outer(ones, b)
        # Enforce halfspace <QA, X> <= rhs_sep while staying in {X1=1, tr(X)=k}:
        # Note D = QA - (k/n) I satisfies D 1 = (1 - k/n) 1; subtract rank-1 const to make D 1 = 0, tr(D) = 0!
        # Let G = QA - a_g I - b_g (1 1^T) with G 1 = 0, tr(G) = 0:
        # QA 1 = 1, tr(QA) = k => (1 - a_g - n b_g) = 0 and (k - n a_g - n b_g) = 0
        # => a_g = (k - 1)/(n - 1), b_g = (n - k)/(n*(n - 1)).
        # Then for any X in affine space, <G, X> = <QA, X> - a_g*k - b_g*n = <QA, X> - const!
        ag = (k - 1.0) / (n - 1.0)
        bg = (n - k) / (n * (n - 1.0))
        G = QA - ag * np.eye(n) - bg * np.ones((n, n))
        g_norm2 = float(np.sum(G * G))
        excess = float(np.sum(QA * P)) - rhs_sep
        if excess > 0.0 and g_norm2 > 1e-15:
            P = P - (excess / g_norm2) * G
        return P

    Q0 = np.eye(n) * (k / n)
    X1, X2, X3 = Q0.copy(), Q0.copy(), Q0.copy()
    Y1, Y2, Y3 = np.zeros_like(Q0), np.zeros_like(Q0), np.zeros_like(Q0)
    Zbar = Q0.copy()
    for it in range(max_iter):
        M1 = 0.5 * ((Zbar - Y1) + (Zbar - Y1).T) + K / (3.0 * rho)
        w, V = eigh(M1)
        X1 = (V * np.maximum(w, 0.0)) @ V.T
        X2 = np.maximum(Zbar - Y2 + K / (3.0 * rho), 0.0)
        X3 = proj_affine_sep(Zbar - Y3 + K / (3.0 * rho))
        Znew = (X1 + X2 + X3) / 3.0
        Y1 += X1 - Znew
        Y2 += X2 - Znew
        Y3 += X3 - Znew
        pres = max(np.linalg.norm(X1 - Znew, 'fro'),
                   np.linalg.norm(X2 - Znew, 'fro'),
                   np.linalg.norm(X3 - Znew, 'fro'))
        dres = np.linalg.norm(Znew - Zbar, 'fro')
        Zbar = Znew
        if pres < tol and dres < tol:
            break
    # Return primal SDP upper bound on max_{C != A} <K, Q_C - Q_A>
    u_sdp = float(np.sum(K * (Zbar - QA)))
    return u_sdp, it + 1, pres


def circle_exact_readout_and_gap(X):
    """Exact O(n^2) global 2-means readout and runner-up gap on S^1 (Lemmas C.1 & C.2)."""
    n = len(X)
    ang = np.arctan2(X[:, 1], X[:, 0])
    order = np.argsort(ang)
    Z = X[order]
    P = np.zeros((n + 1, 2))
    P[1:] = np.cumsum(Z, axis=0)
    tot = P[n]
    seen = {}
    for a in range(n):
        for b in range(a + 1, n):
            sz1 = b - a
            sz2 = n - sz1
            s1 = P[b] - P[a]
            s2 = tot - s1
            sc = float(np.dot(s1, s1) / sz1 + np.dot(s2, s2) / sz2)
            mask = np.zeros(n, dtype=bool)
            mask[order[a:b]] = True
            if mask[0]:
                mask = ~mask
            key = mask.tobytes()
            if key not in seen or sc > seen[key]:
                seen[key] = sc
    items = sorted(seen.items(), key=lambda kv: -kv[1])
    best_key, best_score = items[0]
    best_mask = np.frombuffer(best_key, dtype=bool).copy()
    second_score = items[1][1] if len(items) > 1 else -1.0
    for i in range(n):
        m2 = best_mask.copy()
        m2[i] = ~m2[i]
        sz1 = int(m2.sum())
        if sz1 == 0 or sz1 == n:
            continue
        s1 = X[m2].sum(axis=0)
        s2 = tot - s1
        sc = float(np.dot(s1, s1) / sz1 + np.dot(s2, s2) / (n - sz1))
        if sc > second_score:
            second_score = sc
    return best_mask.astype(int), best_score - second_score


def householder_e_perp(n):
    e = np.ones(n) / np.sqrt(n)
    v = e.copy()
    v[0] += 1.0
    v /= np.linalg.norm(v)
    return (np.eye(n) - 2.0 * np.outer(v, v))[:, 1:]


def eval_single_view_consensus(S_views, r, k_clusters, Q_perp):
    """Return (has_consensus, consensus_labels_or_None) for single views at rank r."""
    m, n, _ = S_views.shape
    labs = []
    for i in range(m):
        vals, vecs = eigh(Q_perp.T @ S_views[i] @ Q_perp)
        if vals[-r] - vals[-r - 1] <= 1e-10:
            return False, None
        Ur = Q_perp @ vecs[:, -r:]
        rn = np.linalg.norm(Ur, axis=1)
        if rn.min() <= 1e-10:
            return False, None
        Xr = Ur / rn[:, None]
        if r == 1 and k_clusters == 2:
            lab = (Xr[:, 0] > 0).astype(int)
            if lab.sum() == 0 or lab.sum() == n:
                return False, None
        elif r == 2 and k_clusters == 2:
            lab, gap = circle_exact_readout_and_gap(Xr)
            if gap <= 1e-8:
                return False, None
        else:
            lab = KMeans(n_clusters=k_clusters, n_init=10, random_state=0).fit(Xr).labels_
        labs.append(lab)
    for i in range(1, m):
        if pair_dist(labs[0], labs[i]) > 1e-12:
            return False, None
    return True, labs[0]


def certify_block_and_dk(S_views, r, depth_s, k_clusters, Q_perp, rho0=0.0):
    """Run BOTH Theorem 5.7 Block Sylvester AND Naive Weyl/Davis-Kahan on the EXACT SAME boundary reports."""
    m, n, _ = S_views.shape
    e = np.ones(n) / np.sqrt(n)
    J_perp = np.eye(n) - np.outer(e, e)
    subsets = list(combinations(range(m), depth_s))
    alpha = 1.0 / len(subsets)

    H_list, Pp_list, lmin_list, lrp1_list, mid_list, del_list = [], [], [], [], [], []
    for I in subsets:
        Se = np.mean(S_views[list(I)], axis=0)
        vals, vecs = eigh(Q_perp.T @ Se @ Q_perp)
        Ur = Q_perp @ vecs[:, -r:]
        Pe = Ur @ Ur.T
        He = (Ur * vals[-r:]) @ Ur.T
        Pp = J_perp - Pe
        lmin, lrp1 = float(vals[0]), float(vals[-r - 1])
        H_list.append(He)
        Pp_list.append(Pp)
        lmin_list.append(lmin)
        lrp1_list.append(lrp1)
        mid_list.append(0.5 * (lmin + lrp1))
        del_list.append(0.5 * (lrp1 - lmin))

    C_obs = sum(alpha * (H + mid * Pp) for H, mid, Pp in zip(H_list, mid_list, Pp_list))
    cvals, cvecs = eigh(Q_perp.T @ C_obs @ Q_perp)
    gamma_obs = float(cvals[-r] - cvals[-r - 1])
    if gamma_obs <= 1e-12:
        return (False, None, 'spec'), False
    U_obs = Q_perp @ cvecs[:, -r:]
    U_perp = Q_perp @ cvecs[:, :-r]
    rho_obs = float(np.min(np.linalg.norm(U_obs, axis=1)))
    if rho_obs <= 1e-12:
        return (False, None, 'row'), False
    X_obs = U_obs / np.linalg.norm(U_obs, axis=1)[:, None]

    # --- Precompute clustering margin on X_obs only if either bound passes row norm ---
    def check_margin_for_EF(E_F):
        if E_F >= rho_obs:
            return False, None, 'row'
        if r == 1 and k_clusters == 2:
            labels = (X_obs[:, 0] > 0).astype(int)
            if labels.sum() == 0 or labels.sum() == n:
                return False, None, 'margin'
            return True, labels, 'pass'
        b_sph = E_F / np.sqrt(rho_obs * (rho_obs - E_F))
        delta_emb = 2.0 * np.sqrt(n) * b_sph
        if r == 2 and k_clusters == 2 and rho0 == 0.0:
            labels, gap_arc = circle_exact_readout_and_gap(X_obs)
            if delta_emb < gap_arc:
                return True, labels, 'pass'
            return False, labels, 'margin'
        labels = KMeans(n_clusters=k_clusters, n_init=10, random_state=0).fit(X_obs).labels_
        u_dnn = robust_sepdnn_exact(X_obs, labels, rho0=rho0)
        if u_dnn + delta_emb < 0.0:
            return True, labels, 'pass'
        return False, labels, 'margin'

    # 1. Theorem 5.6 Block Sylvester
    Low_mat = sum(alpha * (H + lmin * Pp) for H, lmin, Pp in zip(H_list, lmin_list, Pp_list))
    High_mat = sum(alpha * (H + lrp1 * Pp) for H, lrp1, Pp in zip(H_list, lrp1_list, Pp_list))
    a_obs = float(eigh(U_obs.T @ Low_mat @ U_obs, eigvals_only=True)[0])
    b_obs = float(eigh(U_perp.T @ High_mat @ U_perp, eigvals_only=True)[-1])
    if a_obs <= b_obs:
        blk_res = (False, None, 'spec')
    else:
        r_obs = float(sum(alpha * Del * np.linalg.norm(Pp @ U_obs, 'fro') for Del, Pp in zip(del_list, Pp_list)))
        t_obs = r_obs / (a_obs - b_obs)
        if t_obs >= 1.0:
            blk_res = (False, None, 'spec')
        else:
            E_F = float(np.sqrt(2.0) * t_obs / np.sqrt(1.0 + np.sqrt(max(0.0, 1.0 - t_obs * t_obs))))
            blk_res = check_margin_for_EF(E_F)

    # 2. Same-report Naive Weyl / Davis-Kahan baseline (Yu-Wang-Samworth 2015)
    # ||S'(w) - C_obs(w)||_2 <= eps_op = sum_I alpha_I * Delta_I
    # One-sided Weyl gap >= gamma_obs - eps_op, ||(S'-C_obs)U_obs||_F <= sqrt(r) * eps_op
    eps_op = float(sum(alpha * Del for Del in del_list))
    dk_pass = False
    if gamma_obs > eps_op:
        t_dk = (np.sqrt(r) * eps_op) / (gamma_obs - eps_op)
        if t_dk < 1.0:
            E_F_dk = float(np.sqrt(2.0) * t_dk / np.sqrt(1.0 + np.sqrt(max(0.0, 1.0 - t_dk * t_dk))))
            dk_ok, _, _ = check_margin_for_EF(E_F_dk)
            dk_pass = dk_ok

    return blk_res, dk_pass


def pair_dist(a, b):
    n = len(a)
    ca = (a[:, None] == a[None, :])
    cb = (b[:, None] == b[None, :])
    return float(np.sum(np.triu(ca != cb, 1))) / (n * (n - 1) / 2.0)


def eval_archived_pools(r_dim):
    pools = [
        ('Digits O8', 'fresh_O8_operators.npz'),
        ('Digits L8', 'fresh_L8_operators.npz'),
        ('Digits O16', 'fresh_O16_operators.npz'),
        ('3Sources n8', '3Sources_n8_operators.npz'),
        ('MSRC-v1 n8', 'MSRC-v1_n8_operators.npz'),
        ('MSRC-v1 n16', 'MSRC-v1_n16_operators.npz'),
    ]
    summary = []
    for label, fname in pools:
        d = np.load(ARCHIVE_DIR / fname)
        ops = d['operators']
        N_tasks, m, n, _ = ops.shape
        Qp = householder_e_perp(n)
        true_labs = []
        loc_cons = []
        for idx in range(N_tasks):
            Sbar = ops[idx].mean(axis=0)
            _, vecs = eigh(Qp.T @ Sbar @ Qp)
            if r_dim == 1:
                u_tr = Qp @ vecs[:, -1]
                true_labs.append((u_tr > 0).astype(int))
            else:
                U_tr = Qp @ vecs[:, -2:]
                X_tr = U_tr / np.linalg.norm(U_tr, axis=1)[:, None]
                lab, _ = circle_exact_readout_and_gap(X_tr)
                true_labs.append(lab)
            loc_cons.append(eval_single_view_consensus(ops[idx], r_dim, 2, Qp))

        row = dict(pool=label, file=fname, N_tasks=N_tasks, m=m, k=2, r=r_dim, n=n,
                   single_view_consensus_at_r=sum(1 for ok, _ in loc_cons if ok), depths={})
        for s in range(1, m):
            t0 = perf_counter()
            ok = 0; dk_ok = 0; dis = 0
            retain_cons = 0; diff_from_cons = 0; no_cons_pass = 0
            b_spec = 0; b_row = 0; b_margin = 0
            for idx in range(N_tasks):
                (passed, pred, reason), dk_p = certify_block_and_dk(ops[idx], r=r_dim, depth_s=s, k_clusters=2, Q_perp=Qp, rho0=0.0)
                if dk_p:
                    dk_ok += 1
                if passed:
                    ok += 1
                    if pair_dist(pred, true_labs[idx]) > 1e-12:
                        dis += 1
                    has_c, c_lab = loc_cons[idx]
                    if has_c:
                        if pair_dist(pred, c_lab) <= 1e-12:
                            retain_cons += 1
                        else:
                            diff_from_cons += 1
                    else:
                        no_cons_pass += 1
                else:
                    if reason == 'spec':
                        b_spec += 1
                    elif reason == 'row':
                        b_row += 1
                    else:
                        b_margin += 1
            dt_ms = (perf_counter() - t0) * 1000.0 / N_tasks
            row['depths'][str(s)] = dict(
                certified=ok, undecided=N_tasks - ok, pass_rate=ok / N_tasks,
                dk_baseline_pass=dk_ok, dk_baseline_rate=dk_ok / N_tasks,
                disagreements=dis,
                retain_local_consensus=retain_cons,
                diff_from_local_consensus=diff_from_cons,
                pass_without_local_consensus=no_cons_pass,
                bottleneck=dict(spec=b_spec, row=b_row, margin=b_margin),
                avg_ms=round(dt_ms, 3),
            )
            print(f"  {label:12s} (N={N_tasks:4d}, r={r_dim}) s={s}: "
                  f"Blk={ok:4d}/{N_tasks} ({100*ok/N_tasks:5.1f}%) [ret={retain_cons}, diff={diff_from_cons}, noC={no_cons_pass}] | "
                  f"DK={dk_ok:4d} ({100*dk_ok/N_tasks:5.1f}%) | fail(S/R/M)={b_spec}/{b_row}/{b_margin} | dis={dis}", flush=True)
        summary.append(row)
    return summary


def eval_multicluster_pools():
    configs = [
        ('Multi-View RBF k=3', 3, 2, 4, 60, 0.35, 0.35, 100),
        ('Multi-View RBF k=5', 5, 4, 4, 100, 0.25, 0.22, 100),
    ]
    summary = []
    for label, k_c, r_d, m_v, n_tot, sig_base, sig_v, N_tasks in configs:
        e = np.ones(n_tot) / np.sqrt(n_tot)
        J_perp = np.eye(n_tot) - np.outer(e, e)
        Qp = householder_e_perp(n_tot)
        rng = np.random.default_rng(20261205 + 100 * k_c)
        d_feat = k_c + 4
        centers = np.eye(k_c, d_feat) * 3.0
        y_t = np.repeat(np.arange(k_c), n_tot // k_c)
        pool, true_labs, loc_cons = [], [], []
        for _ in range(N_tasks):
            X_base = centers[y_t] + sig_base * rng.normal(size=(n_tot, d_feat))
            Sv = []
            for _iv in range(m_v):
                Xv = X_base + sig_v * rng.normal(size=(n_tot, d_feat))
                D2 = cdist(Xv, Xv, 'sqeuclidean')
                K = np.exp(-D2 / np.median(D2[D2 > 0]))
                Kc = J_perp @ K @ J_perp
                Kc = 0.5 * (Kc + Kc.T)
                Sv.append(Kc / np.trace(Kc))
            Sv = np.array(Sv)
            pool.append(Sv)
            Sbar = Sv.mean(axis=0)
            _, vecs = eigh(Qp.T @ Sbar @ Qp)
            Utr = Qp @ vecs[:, -r_d:]
            Xtr = Utr / np.linalg.norm(Utr, axis=1)[:, None]
            true_labs.append(KMeans(n_clusters=k_c, n_init=10, random_state=0).fit(Xtr).labels_)
            loc_cons.append(eval_single_view_consensus(Sv, r_d, k_c, Qp))

        row = dict(pool=label, N_tasks=N_tasks, m=m_v, k=k_c, r=r_d, n=n_tot, rho0=0.0,
                   single_view_consensus_at_r=sum(1 for ok, _ in loc_cons if ok), depths={})
        for s in range(1, m_v):
            t0 = perf_counter()
            ok = 0; dk_ok = 0; dis = 0
            retain_cons = 0; diff_from_cons = 0; no_cons_pass = 0
            b_spec = 0; b_row = 0; b_margin = 0
            for idx in range(N_tasks):
                (passed, pred, reason), dk_p = certify_block_and_dk(pool[idx], r=r_d, depth_s=s, k_clusters=k_c, Q_perp=Qp, rho0=0.0)
                if dk_p:
                    dk_ok += 1
                if passed:
                    ok += 1
                    if pair_dist(pred, true_labs[idx]) > 1e-12:
                        dis += 1
                    has_c, c_lab = loc_cons[idx]
                    if has_c:
                        if pair_dist(pred, c_lab) <= 1e-12:
                            retain_cons += 1
                        else:
                            diff_from_cons += 1
                    else:
                        no_cons_pass += 1
                else:
                    if reason == 'spec':
                        b_spec += 1
                    elif reason == 'row':
                        b_row += 1
                    else:
                        b_margin += 1
            dt_ms = (perf_counter() - t0) * 1000.0 / N_tasks
            row['depths'][str(s)] = dict(
                certified=ok, undecided=N_tasks - ok, pass_rate=ok / N_tasks,
                dk_baseline_pass=dk_ok, dk_baseline_rate=dk_ok / N_tasks,
                disagreements=dis,
                retain_local_consensus=retain_cons,
                diff_from_local_consensus=diff_from_cons,
                pass_without_local_consensus=no_cons_pass,
                bottleneck=dict(spec=b_spec, row=b_row, margin=b_margin),
                avg_ms=round(dt_ms, 3),
            )
            print(f"  {label:18s} (N={N_tasks:3d}, r={r_d}) s={s}: "
                  f"Blk={ok:3d}/{N_tasks} ({100*ok/N_tasks:5.1f}%) [ret={retain_cons}, diff={diff_from_cons}, noC={no_cons_pass}] | "
                  f"DK={dk_ok:3d} ({100*dk_ok/N_tasks:5.1f}%) | fail(S/R/M)={b_spec}/{b_row}/{b_margin} | dis={dis}", flush=True)
        summary.append(row)
    return summary


def eval_sdp_vs_sepdnn_small():
    """Compare solver-free Robust-SepDNN vs Separated Peng-Wei DNN SDP on 50 small (n=30, k=3, r=2) tasks."""
    n_tot, k_c, r_d, m_v, N_tasks = 30, 3, 2, 4, 50
    e = np.ones(n_tot) / np.sqrt(n_tot)
    J_perp = np.eye(n_tot) - np.outer(e, e)
    Qp = householder_e_perp(n_tot)
    rng = np.random.default_rng(20261205 + 3030)
    d_feat = 7
    centers = np.eye(k_c, d_feat) * 3.0
    y_t = np.repeat(np.arange(k_c), n_tot // k_c)

    # Compare at s=2 and s=3 across 50 tasks
    res_out = {}
    tasks = []
    for _ in range(N_tasks):
        X_base = centers[y_t] + 0.45 * rng.normal(size=(n_tot, d_feat))
        Sv = []
        for _iv in range(m_v):
            Xv = X_base + 0.40 * rng.normal(size=(n_tot, d_feat))
            D2 = cdist(Xv, Xv, 'sqeuclidean')
            K = np.exp(-D2 / np.median(D2[D2 > 0]))
            Kc = J_perp @ K @ J_perp
            Kc = 0.5 * (Kc + Kc.T)
            Sv.append(Kc / np.trace(Kc))
        tasks.append(np.array(Sv))

    for s in (2, 3):
        subsets = list(combinations(range(m_v), s))
        alpha = 1.0 / len(subsets)
        n_elig = 0; pass_dnn = 0; pass_sdp = 0; exact_sdp_zero = 0
        t_dnn = 0.0; t_sdp = 0.0
        ratios = []
        for Sv in tasks:
            H_l, Pp_l, lm_l, lr_l, mid_l, del_l = [], [], [], [], [], []
            for I in subsets:
                Se = Sv[list(I)].mean(axis=0)
                vals, vecs = eigh(Qp.T @ Se @ Qp)
                Ur = Qp @ vecs[:, -r_d:]
                Pe = Ur @ Ur.T; He = (Ur * vals[-r_d:]) @ Ur.T; Pp = J_perp - Pe
                lmin, lrp1 = float(vals[0]), float(vals[-r_d - 1])
                H_l.append(He); Pp_l.append(Pp); lm_l.append(lmin); lr_l.append(lrp1)
                mid_l.append(0.5 * (lmin + lrp1)); del_l.append(0.5 * (lrp1 - lmin))
            C_obs = sum(alpha * (H + mid * Pp) for H, mid, Pp in zip(H_l, mid_l, Pp_l))
            cvals, cvecs = eigh(Qp.T @ C_obs @ Qp)
            U_obs = Qp @ cvecs[:, -r_d:]; U_perp = Qp @ cvecs[:, :-r_d]
            rho_obs = float(np.min(np.linalg.norm(U_obs, axis=1)))
            Low_m = sum(alpha * (H + lm * Pp) for H, lm, Pp in zip(H_l, lm_l, Pp_l))
            High_m = sum(alpha * (H + lr * Pp) for H, lr, Pp in zip(H_l, lr_l, Pp_l))
            a_obs = float(eigh(U_obs.T @ Low_m @ U_obs, eigvals_only=True)[0])
            b_obs = float(eigh(U_perp.T @ High_m @ U_perp, eigvals_only=True)[-1])
            if a_obs <= b_obs:
                continue
            r_obs = float(sum(alpha * Del * np.linalg.norm(Pp @ U_obs, 'fro') for Del, Pp in zip(del_l, Pp_l)))
            t_obs = r_obs / (a_obs - b_obs)
            if t_obs >= 1.0:
                continue
            E_F = float(np.sqrt(2.0) * t_obs / np.sqrt(1.0 + np.sqrt(max(0.0, 1.0 - t_obs * t_obs))))
            if E_F >= rho_obs:
                continue
            n_elig += 1
            b_sph = E_F / np.sqrt(rho_obs * (rho_obs - E_F))
            delta_emb = 2.0 * np.sqrt(n_tot) * b_sph
            X_obs = U_obs / np.linalg.norm(U_obs, axis=1)[:, None]
            labs = KMeans(n_clusters=k_c, n_init=10, random_state=0).fit(X_obs).labels_

            t0 = perf_counter()
            u_dnn = robust_sepdnn_exact(X_obs, labs, rho0=0.0)
            t_dnn += (perf_counter() - t0) * 1000.0
            if u_dnn + delta_emb < 0.0:
                pass_dnn += 1

            t0 = perf_counter()
            u_sdp, _, _ = peng_wei_separated_sdp_admm(X_obs, labs, rho0=0.0)
            t_sdp += (perf_counter() - t0) * 1000.0
            if u_sdp < -1e-4:
                exact_sdp_zero += 1
            if u_sdp + delta_emb < 0.0:
                pass_sdp += 1
            if u_sdp < -1e-6 and u_dnn < 0.0:
                ratios.append(u_dnn / u_sdp)

        res_out[str(s)] = dict(
            N_tasks=N_tasks, eligible_after_subspace=n_elig,
            sepdnn_pass=pass_dnn, peng_wei_sep_sdp_pass=pass_sdp,
            peng_wei_unperturbed_negative=exact_sdp_zero,
            sepdnn_avg_ms=round(t_dnn / max(1, n_elig), 3),
            sdp_avg_ms=round(t_sdp / max(1, n_elig), 2),
            speedup=round((t_sdp / max(1, n_elig)) / max(1e-6, t_dnn / max(1, n_elig)), 1),
            median_tightness_ratio=round(float(np.median(ratios)), 4) if ratios else None,
        )
        print(f"  Small SDP vs SepDNN (n=30, k=3, N=50) s={s}: elig={n_elig}, "
              f"SepDNN={pass_dnn} ({res_out[str(s)]['sepdnn_avg_ms']} ms) vs "
              f"Peng-Wei SepSDP={pass_sdp} ({res_out[str(s)]['sdp_avg_ms']} ms), "
              f"speedup={res_out[str(s)]['speedup']}x, ratio={res_out[str(s)]['median_tightness_ratio']}", flush=True)
    return res_out


def _read_mnist_train():
    img_path = MNIST_DIR / 'train-images-idx3-ubyte.gz'
    lbl_path = MNIST_DIR / 'train-labels-idx1-ubyte.gz'
    with gzip.open(img_path, 'rb') as f:
        magic, n, h, w = struct.unpack('>4I', f.read(16))
        assert (magic, h, w) == (2051, 28, 28)
        images = np.frombuffer(f.read(), dtype=np.uint8).reshape(n, h, w)
    with gzip.open(lbl_path, 'rb') as f:
        assert struct.unpack('>2I', f.read(8)) == (2049, n)
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    return images, labels


def _rbf_centered_ops(X_views):
    n = X_views[0].shape[0]
    e = np.ones(n) / np.sqrt(n)
    J = np.eye(n) - np.outer(e, e)
    out = []
    for X in X_views:
        D2 = cdist(X, X, 'sqeuclidean')
        K = np.exp(-D2 / np.median(D2[D2 > 0]))
        Kc = 0.5 * (J @ K @ J + (J @ K @ J).T)
        out.append(Kc / np.trace(Kc))
    return np.array(out)


def _lazy_knn_graph_ops(X_views, k_nn=3):
    n = X_views[0].shape[0]
    e = np.ones(n) / np.sqrt(n)
    J = np.eye(n) - np.outer(e, e)
    out = []
    for X in X_views:
        D2 = cdist(X, X, 'sqeuclidean')
        idx = np.argsort(D2, axis=1)[:, 1:min(k_nn + 1, n)]
        rows = np.repeat(np.arange(n), idx.shape[1])
        cols = idx.ravel()
        vals = D2[rows, cols]
        sig2 = float(np.median(vals[vals > 0]))
        A = np.zeros((n, n), dtype=float)
        A[rows, cols] = np.exp(-vals / (2.0 * sig2))
        A = np.maximum(A, A.T)
        d = np.sqrt(np.maximum(A.sum(axis=1), 1e-12))
        An = (A / d[:, None]) / d[None, :]
        S = np.eye(n) + An
        Sc = 0.5 * (J @ S @ J + (J @ S @ J).T)
        out.append(Sc / np.trace(Sc))
    return np.array(out)


def eval_real_multicluster_pools():
    """Evaluate Theorem 11 + Theorem 12 on real multi-view k=3 consensus suites (Digits O4 RBF & MNIST 4v 3NN-Graph)."""
    rng = np.random.default_rng(20261207)
    combos3 = list(combinations(range(10), 3))
    dig = load_digits()
    yd = dig.target
    Xd4 = [dig.images[:, :, st:st + 5].reshape(len(yd), -1).astype(float) for st in (0, 1, 2, 3)]
    ops_d_rbf = []
    for _ in range(10):
        for comb in combos3:
            idx = np.concatenate([rng.choice(np.flatnonzero(yd == c), 4, replace=False) for c in comb])
            Xv = []
            for V in Xd4:
                X = V[idx].copy()
                X -= X.mean(axis=0)
                sc = np.sqrt(np.mean(X * X, axis=0))
                X /= np.where(sc > 0, sc, 1.0)
                Xv.append(X)
            ops_d_rbf.append(_rbf_centered_ops(Xv))

    im_tr, y_tr = _read_mnist_train()
    ops_mnist = []
    for _ in range(5):
        for comb in combos3:
            idx = np.concatenate([rng.choice(np.flatnonzero(y_tr == c), 4, replace=False) for c in comb])
            imgs = im_tr[idx].astype(float)
            Xv = [imgs[:, :, st:st + 22].reshape(len(idx), -1) for st in (0, 2, 4, 6)]
            ops_mnist.append(_lazy_knn_graph_ops(Xv, k_nn=3))

    suites = [
        ('Digits O4 RBF k=3', ops_d_rbf, 3, 2, 4, 12, '120 class triples x 10 draws (median-bandwidth RBF Gram)'),
        ('MNIST 4v Graph k=3', ops_mnist, 3, 2, 4, 12, '120 class triples x 5 draws (lazy 3-NN normalized RBF graph)'),
    ]
    summary = []
    for label, ops_all, k_c, r_d, m_v, n_tot, desc in suites:
        Qp = householder_e_perp(n_tot)
        cons_ops, cons_labs, true_labs = [], [], []
        for Sv in ops_all:
            ok_c, cl = eval_single_view_consensus(Sv, r_d, k_c, Qp)
            if not ok_c:
                continue
            cons_ops.append(Sv)
            cons_labs.append(cl)
            Sbar = Sv.mean(axis=0)
            _, vecs = eigh(Qp.T @ Sbar @ Qp)
            Utr = Qp @ vecs[:, -r_d:]
            Xtr = Utr / np.linalg.norm(Utr, axis=1)[:, None]
            true_labs.append(KMeans(n_clusters=k_c, n_init=10, random_state=0).fit(Xtr).labels_)

        N_tasks = len(cons_ops)
        row = dict(pool=label, description=desc, N_drawn=len(ops_all), N_tasks=N_tasks,
                   m=m_v, k=k_c, r=r_d, n=n_tot, rho0=0.0,
                   single_view_consensus_at_r=N_tasks, depths={})
        for s in range(1, m_v):
            t0 = perf_counter()
            ok = dk_ok = dis = ret = diff_c = no_c = b_spec = b_row = b_margin = 0
            for idx in range(N_tasks):
                (passed, pred, reason), dk_p = certify_block_and_dk(
                    cons_ops[idx], r=r_d, depth_s=s, k_clusters=k_c, Q_perp=Qp, rho0=0.0
                )
                if dk_p:
                    dk_ok += 1
                if passed:
                    ok += 1
                    if pair_dist(pred, true_labs[idx]) > 1e-12:
                        dis += 1
                    if pair_dist(pred, cons_labs[idx]) <= 1e-12:
                        ret += 1
                    else:
                        diff_c += 1
                else:
                    if reason == 'spec':
                        b_spec += 1
                    elif reason == 'row':
                        b_row += 1
                    else:
                        b_margin += 1
            dt_ms = (perf_counter() - t0) * 1000.0 / max(1, N_tasks)
            row['depths'][str(s)] = dict(
                certified=ok, undecided=N_tasks - ok, pass_rate=ok / max(1, N_tasks),
                dk_baseline_pass=dk_ok, dk_baseline_rate=dk_ok / max(1, N_tasks),
                disagreements=dis,
                retain_local_consensus=ret,
                diff_from_local_consensus=diff_c,
                pass_without_local_consensus=no_c,
                bottleneck=dict(spec=b_spec, row=b_row, margin=b_margin),
                avg_ms=round(dt_ms, 3),
            )
            print(f"  {label:20s} (N={N_tasks:3d}/{len(ops_all)}, r={r_d}) s={s}: "
                  f"Blk={ok:3d}/{N_tasks} ({100*ok/N_tasks:5.1f}%) [ret={ret}] | "
                  f"DK={dk_ok:3d} ({100*dk_ok/N_tasks:5.1f}%) | fail(S/R/M)={b_spec}/{b_row}/{b_margin} | dis={dis} | ms={dt_ms:.2f}",
                  flush=True)
        summary.append(row)
    return summary


if __name__ == '__main__':
    print('=== 1A. Real Archived Pools at r=1 (Natural Centered-Gram Rank r=k-1=1, Block Sylvester vs Naive Weyl/DK) ===')
    real_r1 = eval_archived_pools(r_dim=1)
    print('\n=== 1B. Real Archived Pools at r=2 (E1-Aligned S^1, Block Sylvester vs Naive Weyl/DK) ===')
    real_r2 = eval_archived_pools(r_dim=2)
    print('\n=== 2A. Real Multi-Cluster Pools (k=3, r=2, Block Sylvester + SepDNN vs Naive Weyl/DK) ===')
    real_mc = eval_real_multicluster_pools()
    print('\n=== 2B. Synthetic Multi-Cluster Pools (r=k-1, Block Sylvester + SepDNN vs Naive Weyl/DK) ===')
    mc_res = eval_multicluster_pools()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(dict(
        real_pools_r1=real_r1,
        real_pools_r2=real_r2,
        real_multicluster_pools=real_mc,
        multicluster_pools=mc_res,
    ), indent=2), encoding='utf-8')
    REAL_MC_OUT_PATH.write_text(json.dumps(dict(real_multicluster_pools=real_mc), indent=2), encoding='utf-8')
    print('\nSaved to', OUT_PATH, 'and', REAL_MC_OUT_PATH)
