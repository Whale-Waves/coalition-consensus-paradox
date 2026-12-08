import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
import json
import pathlib
import sys
from itertools import combinations
from math import comb
import numpy as np
from scipy.linalg import eigh, null_space

PROJECT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / 'code'))
import run_v26_identifiability_suite as v26


def r1_readout_with_gap(X1):
    """Exact global 2-means readout and runner-up gap on S^0 = {-1, +1} (r=1)."""
    x = X1[:, 0]
    A = x > 0
    n = len(x)
    n1, n2 = int(A.sum()), int((~A).sum())
    assert n1 > 0 and n2 > 0
    best_other = -1.0
    for k1 in range(n1 + 1):
        for k2 in range(n2 + 1):
            if (k1 == 0 and k2 == 0) or (k1 == n1 and k2 == n2):
                continue
            s1 = n1 - k1 + k2
            s2 = n - s1
            if s1 == 0 or s2 == 0:
                continue
            u1 = (n1 - k1) - k2
            u2 = k1 - (n2 - k2)
            val = (u1 * u1) / s1 + (u2 * u2) / s2
            if val > best_other:
                best_other = val
    h_obs = float(n - best_other)
    return A, h_obs


def run_centered_gram_r1(n=48, c_nc=0.85, beta_safe=0.05, nu_safe=0.05):
    """Unified r = k - 1 = 1 Centered Unit-Trace PSD Gram 3-way control (no v0 anchor)."""
    V = v26.basis_v23(n, 0)
    A_true = V[:, 0] > 0
    e_vec = np.ones(n) / np.sqrt(n)
    J = np.outer(e_vec, e_vec)
    I_n = np.eye(n)
    c_M, delta0 = 0.05, 0.15

    def mk_gram(M_red):
        M_s = M_red + c_M * np.eye(9)[None, :, :]
        raw = [
            (delta0 / (n - 1)) * (I_n - J) + v26.ZETA_V23 * (V @ M_s[i] @ V.T)
            for i in range(3)
        ]
        T0 = float(np.trace(raw[0]))
        return np.array([m / T0 for m in raw]), T0

    def make_common(M):
        Mc = M.copy()
        Mc[:, :6, :] = 0.0
        Mc[:, :, :6] = 0.0
        Mc[:, 0, 0] = 1.0
        return Mc

    def make_noncommon_pos(sign, c_val=c_nc):
        M = np.zeros((3, 9, 9))
        f, h1, h2, h3, p, q, g, r, s = range(9)
        for i in range(3):
            a = np.zeros(9)
            a[f] = np.sqrt(c_val)
            a[1 + i] = np.sqrt(1.0 - c_val)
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

    def unified_r1_cert(G_views, w_target=np.array([1 / 3, 1 / 3, 1 / 3]), depth_s=2):
        m = 3
        subsets = list(combinations(range(m), depth_s))
        ops, alphas = [], []
        for I in subsets:
            WI = float(sum(w_target[j] for j in I))
            if WI > 0:
                wI = np.zeros(m)
                for j in I:
                    wI[j] = w_target[j] / WI
                ops.append(sum(wI[j] * G_views[j] for j in range(m)))
                alphas.append(WI / comb(m - 1, depth_s - 1))
        alphas = np.array(alphas)
        P_views = []
        for s_mat in G_views:
            _, vecs = eigh(s_mat)
            u1 = vecs[:, -1:]
            P_views.append(u1 @ u1.T)
        H_list, Pperp_list, lmin_list, l2_list, mid_list, delta_list = [], [], [], [], [], []
        for Se in ops:
            vals, vecs = eigh(Se)
            assert abs(vals[0]) < 1e-13
            u1 = vecs[:, -1:]
            Pe = u1 @ u1.T
            He = vals[-1] * Pe
            Pperp = I_n - J - Pe
            lmin, l2 = float(vals[1]), float(vals[-2])
            H_list.append(He)
            Pperp_list.append(Pperp)
            lmin_list.append(lmin)
            l2_list.append(l2)
            mid_list.append(0.5 * (lmin + l2))
            delta_list.append(0.5 * (l2 - lmin))

        C_obs = sum(a * (H + mid * Pp) for a, H, mid, Pp in zip(alphas, H_list, mid_list, Pperp_list))
        _, c_vecs = eigh(C_obs)
        U_obs = c_vecs[:, -1:]
        U_perp = null_space(np.column_stack([e_vec, U_obs]).T)
        rho_obs = float(np.min(np.abs(U_obs)))
        X_obs = np.sign(U_obs)
        A_obs, h_obs = r1_readout_with_gap(X_obs)

        Low_mat = sum(a * (H + lmin * Pp) for a, H, lmin, Pp in zip(alphas, H_list, lmin_list, Pperp_list))
        High_mat = sum(a * (H + l2 * Pp) for a, H, l2, Pp in zip(alphas, H_list, l2_list, Pperp_list))
        a_obs = float((U_obs.T @ Low_mat @ U_obs)[0, 0])
        b_obs = float(eigh(U_perp.T @ High_mat @ U_perp, eigvals_only=True)[-1])
        r_obs = float(sum(a * Delta * np.linalg.norm(Pp @ U_obs, 'fro') for a, Delta, Pp in zip(alphas, delta_list, Pperp_list)))

        G_star = sum(w_target[j] * G_views[j] for j in range(3))
        a_true = float((U_obs.T @ G_star @ U_obs)[0, 0])
        b_true = float(eigh(U_perp.T @ G_star @ U_perp, eigvals_only=True)[-1])
        r_true = float(np.linalg.norm(U_perp.T @ G_star @ U_obs, 'fro'))
        assert a_true >= a_obs - 1e-12 and b_true <= b_obs + 1e-12 and r_true <= r_obs + 1e-12

        if a_obs > b_obs and r_obs < (a_obs - b_obs):
            sin_f = r_obs / (a_obs - b_obs)
            E_F = float(np.sqrt(2.0) * sin_f / np.sqrt(1.0 + np.sqrt(max(0.0, 1.0 - sin_f * sin_f))))
            if E_F < rho_obs:
                b_sph = float(E_F / np.sqrt(rho_obs * (rho_obs - E_F)))
                sign_exact = True
            else:
                b_sph = float('inf')
                sign_exact = False
        else:
            E_F = float('inf')
            b_sph = float('inf')
            sign_exact = False
        unif_pen = float(2.0 * np.sqrt(n) * b_sph) if np.isfinite(b_sph) else float('inf')
        return dict(
            max_proj_view_diff=float(max(np.linalg.norm(p1 - p2, 2) for p1, p2 in combinations(P_views, 2))),
            a_minus_b=a_obs - b_obs,
            r_obs=r_obs,
            rho_obs=rho_obs,
            E_F=E_F,
            b_sph=b_sph,
            unif_pen=unif_pen,
            unif_cert=bool(unif_pen < h_obs),
            sign_exact=sign_exact,
            h_obs=h_obs,
            A_matches=bool(v26.pair_dist(A_obs, A_true) == 0.0),
        )

    W_bd = [
        np.eye(3)[i] * t + np.eye(3)[j] * (1.0 - t)
        for i, j in combinations(range(3), 2)
        for t in np.linspace(0.0, 1.0, 21)
    ]
    out = {}
    for name, Pm, Nm in [
        ('common_positive', P_cm, N_cm),
        ('noncommon_positive', P_nc, N_nc),
        ('signed_cycle_negative', P_neg, N_neg),
    ]:
        Gp, T0 = mk_gram(Pm)
        Gn, _ = mk_gram(Nm)
        for G in (Gp, Gn):
            for i in range(3):
                ev = eigh(G[i], eigvals_only=True)
                assert ev[0] > -1e-14 and abs(np.trace(G[i]) - 1.0) < 1e-13 and np.linalg.norm(G[i] @ e_vec) < 1e-13
        bd_spec_diff = max(
            np.max(
                np.abs(
                    eigh(sum(w[i] * Gp[i] for i in range(3)), eigvals_only=True)
                    - eigh(sum(w[i] * Gn[i] for i in range(3)), eigvals_only=True)
                )
            )
            for w in W_bd
        )
        res = unified_r1_cert(Gp, depth_s=2)
        res_v = unified_r1_cert(Gp, depth_s=1)
        res['vertex_unif_pen'] = res_v['unif_pen']
        res['vertex_E_F'] = res_v['E_F']
        res['vertex_rho_obs'] = res_v['rho_obs']
        res['vertex_sign_exact'] = res_v['sign_exact']
        res['vertex_unif_cert'] = res_v['unif_cert']
        res['bd_spec_diff'] = float(bd_spec_diff)
        lp, Up = eigh(Gp.mean(0))
        ln, Un = eigh(Gn.mean(0))
        lab_p, _ = r1_readout_with_gap(np.sign(Up[:, -1:]))
        lab_n, _ = r1_readout_with_gap(np.sign(Un[:, -1:]))
        res['joint_diff'] = float(v26.pair_dist(lab_p, lab_n))
        res['gc_gap'] = float(min(lp[-1] - lp[-2], ln[-1] - ln[-2]))
        res['T0'] = T0
        if 'positive' in name:
            nu_ws = [
                np.array([0.50, 0.25, 0.25]),
                np.array([0.40, 0.35, 0.25]),
                np.array([0.60, 0.30, 0.10]),
            ]
            res['nonuniform_pass'] = [
                dict(
                    w=w.tolist(),
                    unif_pen=unified_r1_cert(Gp, w_target=w, depth_s=2)['unif_pen'],
                    h_obs=unified_r1_cert(Gp, w_target=w, depth_s=2)['h_obs'],
                    unif_cert=unified_r1_cert(Gp, w_target=w, depth_s=2)['unif_cert'],
                    sign_exact=unified_r1_cert(Gp, w_target=w, depth_s=2)['sign_exact'],
                )
                for w in nu_ws
            ]
        out[name] = res
        print(
            f"  {name:22s} | proj_d={res['max_proj_view_diff']:.4f} | bd_spec={bd_spec_diff:.2e} "
            f"| gc_gap={res['gc_gap']:.4e} | a-b={res['a_minus_b']:+.5f} "
            f"| E_F={res['E_F']:.4f}/rho={res['rho_obs']:.4f} "
            f"| pen={res['unif_pen']:.4f}/h={res['h_obs']:.4f} "
            f"(v_pen={res['vertex_unif_pen']:.4f}, v_EF={res['vertex_E_F']:.4f}) "
            f"| joint={res['joint_diff']*100:.2f}%"
        )
        if 'nonuniform_pass' in res:
            print('    nonuniform:', [(x['w'], round(x['unif_pen'], 4), x['unif_cert']) for x in res['nonuniform_pass']])

    scales = {}
    for ns in [96, 192, 768]:
        Vs = v26.basis_v23(ns, 0)
        es = np.ones(ns) / np.sqrt(ns)
        Js = np.outer(es, es)
        Is = np.eye(ns)

        def mk_s(M_red):
            Ms = M_red + c_M * np.eye(9)[None, :, :]
            raw = [(delta0 / (ns - 1)) * (Is - Js) + v26.ZETA_V23 * (Vs @ Ms[i] @ Vs.T) for i in range(3)]
            T0s = float(np.trace(raw[0]))
            return np.array([m / T0s for m in raw])

        Gps, Gns = mk_s(P_neg), mk_s(N_neg)
        _, Ups = eigh(Gps.mean(0))
        _, Uns = eigh(Gns.mean(0))
        dp = v26.pair_dist(Ups[:, -1] > 0, Uns[:, -1] > 0)
        scales[str(ns)] = float(dp)
    out['scales_joint_diff'] = scales
    print('  Scales joint_diff:', scales)
    return out


if __name__ == '__main__':
    print('=== Centered Unit-Trace PSD Gram r = k - 1 = 1 (c_nc = 0.85, exact match with Row-Stochastic) ===')
    res_85 = run_centered_gram_r1(n=48, c_nc=0.85)
    out_p = PROJECT / 'results' / 'v26_identifiability' / 'e3_centered_gram_r1_audit.json'
    out_p.write_text(json.dumps(res_85, indent=2), encoding='utf-8')
    print('Saved to', out_p)
