import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '1'
import json, pathlib, sys, time
import numpy as np
from itertools import combinations
from scipy.linalg import eigh, null_space
from scipy.optimize import minimize_scalar
import mpmath as mp

PROJECT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / 'code'))
import run_v26_identifiability_suite as v26


def two_zone_binary_cert(X0, A_bool, b_emb):
    """Exact O(n) Two-Zone Hamming-Stratified Global Retention Certification for k=2."""
    n = len(X0)
    a1 = int(A_bool.sum()); a2 = n - a1
    n_min = min(a1, a2)
    mu1 = X0[A_bool].mean(axis=0)
    mu2 = X0[~A_bool].mean(axis=0)
    d1 = np.sum((X0 - mu1) ** 2, axis=1)
    d2 = np.sum((X0 - mu2) ** 2, axis=1)
    m = np.where(A_bool, d2 - d1, d1 - d2)
    m_sorted = np.sort(m)
    zA = np.where(A_bool, np.sqrt(a2 / (n * a1)), -np.sqrt(a1 / (n * a2)))
    Xc = X0 - X0.mean(axis=0, keepdims=True)
    Q_sub, _ = np.linalg.qr(np.column_stack([Xc, zA]), mode='reduced')
    B_small = (Q_sub.T @ Xc) @ (Xc.T @ Q_sub)
    a_small = Q_sub.T @ zA
    A_small = np.outer(a_small, a_small)
    tr_AB = float(a_small @ B_small @ a_small)
    unif_pen = 2.0 * np.sqrt(n) * b_emb

    # Exact O(n) single-point flip check for k = 1 (zero slack on k=1!)
    s_all = X0.sum(axis=0)
    s1 = X0[A_bool].sum(axis=0)
    ta = (s1 - (a1 / n) * s_all) * np.sqrt(n / (a1 * a2))
    own_ta = float(ta @ ta)
    k1_min_margin = float('inf')
    for j in range(n):
        sgn = -1 if A_bool[j] else 1
        c1 = a1 + sgn
        if 0 < c1 < n:
            sc = s1 + sgn * X0[j]
            tc = (sc - (c1 / n) * s_all) * np.sqrt(n / (c1 * (n - c1)))
            gap1 = own_ta - float(tc @ tc)
            h = a1 - 1 if A_bool[j] else a1
            cos = (n * h - a1 * c1) / np.sqrt(float(a1) * c1 * a2 * (n - c1))
            f_val = np.sqrt(max(0.0, float(tc @ tc) + own_ta - 2.0 * cos * float(tc @ ta)))
            rad1 = min(unif_pen, 2.0 * b_emb * f_val + b_emb * b_emb * np.sqrt(max(0.0, 1.0 - cos * cos)))
            k1_min_margin = min(k1_min_margin, gap1 - rad1)

    best_cert = dict(certified=False, k1_min_margin=k1_min_margin)
    if k1_min_margin <= 1e-12:
        return best_cert
    for k0 in range(1, min(n_min, 15)):
        near_ok = True
        near_min_margin = k1_min_margin
        for k in range(2, k0):
            qloss = 4.0 * k * k * (1.0 / (n_min - k) + 1.0 / (n - n_min + k))
            gap_k = float(np.sum(m_sorted[:k])) - qloss
            rad_k = min(unif_pen, 2.0 * b_emb * np.sqrt(4.0 * k + qloss) + b_emb * b_emb)
            net_k = gap_k - rad_k
            near_min_margin = min(near_min_margin, net_k)
            if net_k <= 1e-12:
                near_ok = False
                break
        if not near_ok:
            continue
        delta_k0 = (n * k0) / (max(a1, a2) * (min(a1, a2) + k0))

        def far_obj(gamma):
            ev = np.linalg.eigvalsh(B_small - gamma * A_small)
            lam_max = max(0.0, float(ev[-1]))
            return lam_max + gamma * (1.0 - delta_k0) - tr_AB

        res = minimize_scalar(far_obj, bounds=(0.0, 20.0 * n), method='bounded')
        far_upper = float(res.fun) + unif_pen
        if far_upper < -1e-12:
            best_cert = dict(
                certified=True, k0=k0, near_min_margin=near_min_margin,
                far_spec_upper=float(res.fun), far_total_upper=far_upper,
                gamma_opt=float(res.x),
            )
            break
    return best_cert


def eval_centered_gram_e3():
    print('=== 1. Centered Unit-Trace Gram 3-Way Control under Unified H_2 Interface ===', flush=True)
    n = 48; b = n // 2
    V = v26.basis_v23(n, 0)
    A_true = V[:, 0] > 0
    v0_pairs = np.ones(b) / np.sqrt(11.0 * n)
    v0_pairs[0] = -np.sqrt(11.0 / n); v0_pairs[1] = -np.sqrt(11.0 / n)
    v0 = np.repeat(v0_pairs, 2)
    e_vec = np.ones(n) / np.sqrt(n)
    J = np.outer(e_vec, e_vec); P0 = np.outer(v0, v0); I_n = np.eye(n)
    c_M, delta0, lam0 = 0.05, 0.15, 0.30

    def mk_gram(M_red):
        M_s = M_red + c_M * np.eye(9)[None, :, :]
        raw = [lam0 * P0 + (delta0 / (n - 2)) * (I_n - J - P0) + v26.ZETA_V23 * (V @ M_s[i] @ V.T) for i in range(3)]
        T0 = float(np.trace(raw[0]))
        return np.array([m / T0 for m in raw]), T0

    def make_common(M):
        Mc = M.copy(); Mc[:, :6, :] = 0.0; Mc[:, :, :6] = 0.0; Mc[:, 0, 0] = 1.0
        return Mc

    def make_noncommon_pos(sign, beta_safe=0.05, nu_safe=0.05):
        M = np.zeros((3, 9, 9))
        f, h1, h2, h3, p, q, g, r, s = range(9)
        for i in range(3):
            a = np.zeros(9); a[f] = np.sqrt(v26.C_V23); a[1 + i] = np.sqrt(1.0 - v26.C_V23)
            M[i] = np.outer(a, a)
            M[i, 4, 4] = M[i, 5, 5] = nu_safe
            M[i, 6:, 6:] = beta_safe * np.eye(3)
        for i, (x, y) in enumerate([(g, r), (r, s), (s, g)]):
            M[i, x, y] = M[i, y, x] = v26.ETA_V23 * (sign if i == 1 else 1)
        for i, (x, y) in enumerate([(f, p), (p, q), (q, g)]):
            M[i, x, y] = M[i, y, x] = v26.GAMMA_V23
        return M

    P_neg, N_neg = v26.mats_v23(1), v26.mats_v23(-1)
    P_nc, N_nc = make_noncommon_pos(1), make_noncommon_pos(-1)
    P_cm, N_cm = make_common(P_neg), make_common(N_neg)

    def unified_gram_cert(G_views, use_edges=True):
        ops = [0.5 * (G_views[i] + G_views[j]) for i, j in ((0, 1), (0, 2), (1, 2))] if use_edges else list(G_views)
        H_list, Pperp_list, lmin_list, l3_list, mid_list, delta_list = [], [], [], [], [], []
        P_views = []
        for s in G_views:
            _, vecs = eigh(s)
            P_views.append(vecs[:, -2:] @ vecs[:, -2:].T)
        for Se in ops:
            vals, vecs = eigh(Se)
            U2 = vecs[:, -2:]
            Pe = U2 @ U2.T
            He = (U2 * vals[-2:]) @ U2.T
            Pperp = I_n - J - Pe
            lmin, l3 = float(vals[1]), float(vals[-3])
            H_list.append(He); Pperp_list.append(Pperp)
            lmin_list.append(lmin); l3_list.append(l3)
            mid_list.append(0.5 * (lmin + l3)); delta_list.append(0.5 * (l3 - lmin))

        C_obs = np.mean([H + m * Pp for H, m, Pp in zip(H_list, mid_list, Pperp_list)], axis=0)
        _, c_vecs = eigh(C_obs)
        U_obs = c_vecs[:, -2:]
        U_perp = null_space(np.column_stack([e_vec, U_obs]).T)
        rho_obs = float(np.min(np.linalg.norm(U_obs, axis=1)))
        X_obs = U_obs / np.linalg.norm(U_obs, axis=1)[:, None]
        A_obs, h_obs = v26.arc_readout_with_gap(X_obs)

        Low_mat = np.mean([H + lmin * Pp for H, lmin, Pp in zip(H_list, lmin_list, Pperp_list)], axis=0)
        High_mat = np.mean([H + l3 * Pp for H, l3, Pp in zip(H_list, l3_list, Pperp_list)], axis=0)
        a_obs = float(eigh(U_obs.T @ Low_mat @ U_obs, eigvals_only=True)[0])
        b_obs = float(eigh(U_perp.T @ High_mat @ U_perp, eigvals_only=True)[-1])
        r_obs = float(np.mean([Delta * np.linalg.norm(Pp @ U_obs, 'fro') for Delta, Pp in zip(delta_list, Pperp_list)]))

        G_star = G_views.mean(axis=0)
        a_true = float(eigh(U_obs.T @ G_star @ U_obs, eigvals_only=True)[0])
        b_true = float(eigh(U_perp.T @ G_star @ U_perp, eigvals_only=True)[-1])
        r_true = float(np.linalg.norm(U_perp.T @ G_star @ U_obs, 'fro'))
        assert a_true >= a_obs - 1e-12 and b_true <= b_obs + 1e-12 and r_true <= r_obs + 1e-12

        if a_obs > b_obs and r_obs < (a_obs - b_obs):
            sin_f = r_obs / (a_obs - b_obs)
            E_F = np.sqrt(2.0) * sin_f / np.sqrt(1.0 + np.sqrt(max(0.0, 1.0 - sin_f * sin_f)))
            E_2 = E_F
            if E_2 < rho_obs:
                b_sph = E_F / np.sqrt(rho_obs * (rho_obs - E_2))
                tz = two_zone_binary_cert(X_obs, A_obs, b_sph)
            else:
                b_sph = float('inf'); tz = dict(certified=False)
        else:
            b_sph = float('inf'); tz = dict(certified=False)
        unif_pen = 2.0 * np.sqrt(n) * b_sph if np.isfinite(b_sph) else float('inf')
        return dict(
            max_proj_view_diff=float(max(np.linalg.norm(p1 - p2, 2) for p1, p2 in combinations(P_views, 2))),
            a_minus_b=a_obs - b_obs, r_obs=r_obs, rho_obs=rho_obs,
            b_sph=b_sph, unif_pen=unif_pen, unif_cert=bool(unif_pen < h_obs),
            h_obs=h_obs, two_zone=tz, A_matches=bool(v26.pair_dist(A_obs, A_true) == 0.0),
        )

    out_gram = {}
    for name, Pm, Nm in [('common_positive', P_cm, N_cm), ('noncommon_positive', P_nc, N_nc), ('signed_cycle_negative', P_neg, N_neg)]:
        Gp, T0 = mk_gram(Pm); Gn, _ = mk_gram(Nm)
        res = unified_gram_cert(Gp, use_edges=True)
        res_v = unified_gram_cert(Gp, use_edges=False)
        res['vertex_unif_pen'] = res_v['unif_pen']
        res['vertex_b_sph'] = res_v['b_sph']
        res['vertex_two_zone_cert'] = res_v['two_zone']['certified']
        lp, Up = eigh(Gp.mean(0)); ln, Un = eigh(Gn.mean(0))
        Xp = Up[:, -2:] / np.linalg.norm(Up[:, -2:], axis=1)[:, None]
        Xn = Un[:, -2:] / np.linalg.norm(Un[:, -2:], axis=1)[:, None]
        lab_p, _ = v26.arc_readout_with_gap(Xp); lab_n, _ = v26.arc_readout_with_gap(Xn)
        res['joint_diff'] = v26.pair_dist(lab_p, lab_n)
        res['gc_gap'] = float(min(lp[-2] - lp[-3], ln[-2] - ln[-3]))
        res['T0'] = T0
        out_gram[name] = res
        print(f"  {name:22s}: proj_v={res['max_proj_view_diff']:.4f}, a-b={res['a_minus_b']:+.5f}, r_obs={res['r_obs']:.5f}, "
              f"b_sph={res['b_sph']:.4f} (v:{res['vertex_b_sph']:.4f}), unif_pen={res['unif_pen']:.4f}/h={res['h_obs']:.4f}, "
              f"tz={res['two_zone']['certified']} (v:{res['vertex_two_zone_cert']}), joint={res['joint_diff']*100:.2f}%", flush=True)
    return out_gram


def eval_full_spectrum_jacobian():
    print('\n=== 2. Full-Spectrum + Diagonal Jacobian Rank Audit (E3) ===', flush=True)
    V = v26.basis_v23(48, 0)
    P, N = v26.mats_v23(1), v26.mats_v23(-1)
    W = np.array([np.eye(3)[i] * t + np.eye(3)[j] * (1.0 - t)
                  for i, j in combinations(range(3), 2) for t in np.linspace(0.0, 1.0, 41)])
    B_basis = []
    for i in range(9):
        for j in range(i, 9):
            b = np.zeros((9, 9))
            b[i, j] = b[j, i] = 1.0 if i == j else 1.0 / np.sqrt(2.0)
            B_basis.append(b)
    B_basis = np.array(B_basis)  # (45, 9, 9)

    def ranks_for(M_red):
        lp, Up = np.linalg.eigh(np.einsum('ti,ijk->tjk', W, M_red))
        up = Up[:, :, -1]
        # (a) Principal eigenpair linear constraint matrix G_lead: (sum_i w_i dM_i) u(w) = 0
        BU = np.einsum('bij,tj->tib', B_basis, up)
        G_lead = np.einsum('ta,tib->tiab', W, BU).reshape(-1, 135) / np.sqrt(len(W))
        sv_lead = np.linalg.svd(G_lead, compute_uv=False)
        r_lead = int(np.sum(sv_lead > 1e-10 * sv_lead[0]))

        # (b) Full-spectrum Hellmann-Feynman (all 9 eigenvalues on boundary) + single-view diagonals:
        # For every w in W and every eigenvector u_m(w): u_m(w)^T (sum_i w_i dM_i) u_m(w) = 0
        # For every view i and every vertex j=0..47: (V_j)^T dM_i V_j = 0
        rows_hf = []
        for t in range(len(W)):
            for m in range(9):
                um = Up[t, :, m]
                # tr(B_b (um um^T))
                c_b = np.einsum('i,bij,j->b', um, B_basis, um)
                row = np.kron(W[t], c_b)
                rows_hf.append(row)
        rows_diag = []
        for i in range(3):
            for j in range(len(V)):
                vj = V[j]
                c_b = np.einsum('p,bpq,q->b', vj, B_basis, vj)
                row = np.zeros(135)
                row[i*45:(i+1)*45] = c_b
                rows_diag.append(row)
        G_full = np.vstack([G_lead, np.array(rows_hf) / np.sqrt(len(W)), np.array(rows_diag) / np.sqrt(len(V))])
        sv_full = np.linalg.svd(G_full, compute_uv=False)
        r_full = int(np.sum(sv_full > 1e-10 * sv_full[0]))
        return dict(r_lead=r_lead, r_full=r_full, sv_lead_min=float(sv_lead[-1]), sv_full_min=float(sv_full[-1]))

    r_unpert = ranks_for(P)
    rg = np.random.default_rng(900)
    E = rg.normal(size=(3, 9, 9)); E = 0.5 * (E + E.transpose(0, 2, 1))
    E /= np.linalg.norm(E, ord=2, axis=(1, 2))[:, None, None]
    r_pert = ranks_for(P + 1e-5 * E)
    print(f"  Unperturbed signed cycle: rank(G_lead)={r_unpert['r_lead']}/135, rank(G_full+diag)={r_unpert['r_full']}/135", flush=True)
    print(f"  Perturbed (eps=1e-5):     rank(G_lead)={r_pert['r_lead']}/135, rank(G_full+diag)={r_pert['r_full']}/135, sv_min={r_pert['sv_full_min']:.3e}", flush=True)
    return dict(unperturbed=r_unpert, perturbed_1e5=r_pert)


def certify_negative_cycle_2d_simplex_mpmath():
    """100% pure 50-digit outward-rounded mpmath.iv continuous 2D simplex proof from exact rationals.
    Every constant, matrix entry, dyadic-rational centroid, orthogonality defect, norm bound, Gershgorin disk,
    triangle Weyl radius, and final full-operator gap lower bound is computed strictly in 50-digit mp.iv.
    """
    print('\n=== 3. Continuous 2D Simplex 50-Digit Pure Interval Proof for Negative Cycle chi=-1 (gamma=0.03) ===', flush=True)
    t0 = time.perf_counter()
    mp.mp.dps = 50
    mp.iv.dps = 50

    def iv_rat(p, q=1):
        return mp.iv.mpf(p) / mp.iv.mpf(q)

    def iv_abs_ub_iv(x):
        return mp.iv.mpf(max(abs(mp.mpf(x.a)), abs(mp.mpf(x.b))))

    c_iv = iv_rat(85, 100)
    eta_iv = iv_rat(27, 1000)
    nu_iv = iv_rat(87, 100)
    gam_iv = iv_rat(3, 100)
    zeta_iv = iv_rat(8, 100)
    one_iv = mp.iv.mpf(1)
    a_star_iv = c_iv + (one_iv - c_iv) / mp.iv.mpf(3)
    beta_iv = a_star_iv - eta_iv / mp.iv.mpf(2)

    def build_M_iv(sign):
        Ms = []
        sqrt_c = mp.iv.sqrt(c_iv)
        sqrt_1mc = mp.iv.sqrt(one_iv - c_iv)
        for i in range(3):
            M = mp.iv.matrix(9, 9)
            a = [mp.iv.mpf(0)] * 9
            a[0] = sqrt_c
            a[1 + i] = sqrt_1mc
            for r in range(9):
                for col in range(9):
                    M[r, col] = a[r] * a[col]
            M[4, 4] = nu_iv; M[5, 5] = nu_iv
            M[6, 6] = beta_iv; M[7, 7] = beta_iv; M[8, 8] = beta_iv
            x, y = [(6, 7), (7, 8), (8, 6)][i]
            val_h = eta_iv * mp.iv.mpf(sign if i == 1 else 1)
            M[x, y] = val_h; M[y, x] = val_h
            x, y = [(0, 4), (4, 5), (5, 6)][i]
            M[x, y] = gam_iv; M[y, x] = gam_iv
            Ms.append(M)
        return Ms

    Ms_iv = build_M_iv(-1)
    Ms_np = v26.mats_v23(-1)

    def rigorous_eigs_iv(M_iv, M_np):
        """Pure 50-digit mpmath.iv Gershgorin + congruence orthogonality enclosure for all 9 eigenvalues."""
        _, Q_np = eigh(M_np)
        Q_iv = mp.iv.matrix([[mp.iv.mpf(float(Q_np[r, col])) for col in range(9)] for r in range(9)])
        QtQ_iv = Q_iv.T * Q_iv
        orth_err_sq = mp.iv.mpf(0)
        for r in range(9):
            d_iv = QtQ_iv[r, r] - one_iv
            m_iv = iv_abs_ub_iv(d_iv)
            orth_err_sq += m_iv * m_iv
            for col in range(r + 1, 9):
                m_iv = iv_abs_ub_iv(QtQ_iv[r, col])
                orth_err_sq += mp.iv.mpf(2) * m_iv * m_iv
        eps_q = mp.iv.sqrt(orth_err_sq)
        assert float(eps_q.b) < 0.1, f"Orthogonality defect too large: {eps_q}"

        normM_sq = mp.iv.mpf(0)
        for r in range(9):
            m_iv = iv_abs_ub_iv(M_iv[r, r])
            normM_sq += m_iv * m_iv
            for col in range(r + 1, 9):
                m_iv = iv_abs_ub_iv(M_iv[r, col])
                normM_sq += mp.iv.mpf(2) * m_iv * m_iv
        normM = mp.iv.sqrt(normM_sq)
        orth_shift = (mp.iv.mpf(2) * eps_q + eps_q * eps_q) * normM
        B_iv = Q_iv.T * M_iv * Q_iv
        lows, highs = [], []
        for r in range(9):
            rad = mp.iv.mpf(0)
            for col in range(9):
                if col != r:
                    rad += iv_abs_ub_iv(B_iv[r, col])
            lo_iv = B_iv[r, r] - rad - orth_shift
            hi_iv = B_iv[r, r] + rad + orth_shift
            lows.append(lo_iv)
            highs.append(hi_iv)
        return lows, highs

    Mbar_iv = (Ms_iv[0] + Ms_iv[1] + Ms_iv[2]) / mp.iv.mpf(3)
    Mbar_np = Ms_np.mean(axis=0)
    R_tri_hi = mp.mpf(0)
    for k in range(3):
        Dk_iv = Ms_iv[k] - Mbar_iv
        Dk_np = Ms_np[k] - Mbar_np
        lo_list, hi_list = rigorous_eigs_iv(Dk_iv, Dk_np)
        spec_ub = max(
            max(max(abs(mp.mpf(x.a)), abs(mp.mpf(x.b))) for x in lo_list),
            max(max(abs(mp.mpf(x.a)), abs(mp.mpf(x.b))) for x in hi_list),
        )
        if spec_ub > R_tri_hi:
            R_tri_hi = spec_ub
    R_tri_iv = mp.iv.mpf(R_tri_hi)
    print(f"  Rigorous 50-digit spectral radius bound R_tri = max_k ||M_k - M_bar||_2 <= {mp.nstr(R_tri_hi, 10)}", flush=True)

    # Exact dyadic integer vertex representation: vertex (n1, n2) at depth d represents (n1 / 2^d, n2 / 2^d)
    stack = [(0, (0, 0), (1, 0), (0, 1))]
    leaves = []
    R_tri_f = float(R_tri_hi)
    while stack:
        d, v0, v1, v2 = stack.pop()
        den = 3 << d
        num1 = v0[0] + v1[0] + v2[0]
        num2 = v0[1] + v1[1] + v2[1]
        num3 = den - num1 - num2
        w_np = np.array([num1 / den, num2 / den, num3 / den], dtype=np.float64)
        ev_np = np.linalg.eigvalsh(w_np[0] * Ms_np[0] + w_np[1] * Ms_np[1] + w_np[2] * Ms_np[2])
        approx_lb = (ev_np[-1] - ev_np[-2]) - 2.0 * (R_tri_f / float(1 << d))
        if approx_lb > 2e-4:
            leaves.append((d, num1, num2, num3, den, w_np))
            continue
        # Subdivide at depth d+1: double integer numerators, midpoints are exact integer sums!
        u0 = (2 * v0[0], 2 * v0[1])
        u1 = (2 * v1[0], 2 * v1[1])
        u2 = (2 * v2[0], 2 * v2[1])
        m01 = ((u0[0] + u1[0]) // 2, (u0[1] + u1[1]) // 2)
        m12 = ((u1[0] + u2[0]) // 2, (u1[1] + u2[1]) // 2)
        m20 = ((u2[0] + u0[0]) // 2, (u2[1] + u0[1]) // 2)
        stack.extend([
            (d + 1, u0, m01, m20),
            (d + 1, m01, u1, m12),
            (d + 1, m20, m12, u2),
            (d + 1, m01, m12, m20),
        ])
    print(f"  Exact dyadic adaptive cover built: {len(leaves)} leaf triangles (max depth={max(x[0] for x in leaves)}) in {time.perf_counter()-t0:.2f}s. Running 50-digit mpmath.iv verification...", flush=True)

    certified_tris = 0
    max_depth = 0
    min_gap_red_lo = mp.mpf('inf')
    for idx, (d, num1, num2, num3, den, w_np) in enumerate(leaves):
        w1_iv = iv_rat(num1, den)
        w2_iv = iv_rat(num2, den)
        w3_iv = iv_rat(num3, den)
        rad_tri_iv = R_tri_iv / mp.iv.mpf(1 << d)
        Mw_iv = w1_iv * Ms_iv[0] + w2_iv * Ms_iv[1] + w3_iv * Ms_iv[2]
        Mw_np = w_np[0] * Ms_np[0] + w_np[1] * Ms_np[1] + w_np[2] * Ms_np[2]
        lows_iv, highs_iv = rigorous_eigs_iv(Mw_iv, Mw_np)
        max_other_hi = max(mp.mpf(h.b) for h in highs_iv[:8])
        lb_iv = mp.iv.mpf(lows_iv[8].a) - mp.iv.mpf(max_other_hi) - mp.iv.mpf(2) * rad_tri_iv
        lb_lo = mp.mpf(lb_iv.a)
        assert lb_lo > 0, f"Leaf {idx} failed 50-digit interval check: lb_iv={lb_iv}"
        certified_tris += 1
        if d > max_depth:
            max_depth = d
        if lb_lo < min_gap_red_lo:
            min_gap_red_lo = lb_lo
        if (idx + 1) % 1000 == 0:
            print(f"    verified {idx+1}/{len(leaves)} triangles ({time.perf_counter()-t0:.1f}s)...", flush=True)

    min_gap_full_iv = zeta_iv * mp.iv.mpf(min_gap_red_lo)
    min_gap_full_lo = mp.mpf(min_gap_full_iv.a)
    elapsed = time.perf_counter() - t0
    print(
        f"  2D Simplex 50-Digit Pure Interval Certified! triangles={certified_tris}, max_depth={max_depth}, "
        f"min_gap(M^-) >= {mp.nstr(min_gap_red_lo, 8)}, min_gap(S^-) >= {mp.nstr(min_gap_full_lo, 8)} ({elapsed:.2f}s)",
        flush=True,
    )
    return dict(
        dps=50, pure_iv=True,
        triangles=certified_tris, max_depth=max_depth,
        R_tri=float(R_tri_hi), min_gap_reduced=float(min_gap_red_lo),
        min_gap_full=float(min_gap_full_lo), elapsed_sec=round(elapsed, 2),
    )


if __name__ == '__main__':
    res_gram = eval_centered_gram_e3()
    res_jac = eval_full_spectrum_jacobian()
    res_2d = certify_negative_cycle_2d_simplex_mpmath()
    out_p = PROJECT / 'results' / 'v26_identifiability' / 'e3_dual_class_and_2d_cert.json'
    out_p.write_text(json.dumps(dict(
        centered_gram_3way=res_gram,
        jacobian_audit=res_jac,
        neg_cycle_2d_cert=res_2d,
    ), indent=2), encoding='utf-8')
    print('Saved:', out_p, flush=True)
