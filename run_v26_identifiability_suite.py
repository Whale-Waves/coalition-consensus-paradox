"""V26 Identifiability & Certification Experiment Suite.

Reproducible verification and publication figure generation for:
  1. Tuned V23 Signed-Cycle + Coalition-Gated Coupling Audit (n=48, 192, 768)
  2. E2 Exact Phase Diagram (3,535 grid points, spectral window vs global arc readout)
  3. E3 Positive-vs-Negative Identifiability & 8-Direction Perturbation Transition
  4. E4 Prediction vs Uniform vs Candidate-Aware Certification (1,850 independent Digits n=8 tasks)
  5. Two-Factor Dual-Label Value-Neutrality Check (digit vs background ACC)
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, hadamard, null_space
from scipy.optimize import minimize_scalar
from sklearn.datasets import load_digits

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
from paper_figure_style import PALETTE, apply_style

BASE = Path(__file__).resolve().parent.parent
RES_DIR = BASE / "results" / "v26_identifiability"
FIG_DIR = BASE / "figures"
RES_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

apply_style()
BLUE = PALETTE["blue"]
VERMILION = PALETTE["vermilion"]
TEAL = PALETTE["teal"]

# Tuned V23 parameters (560x larger interior positive spectral gap than initial pilot)
C_V23 = 0.85
ETA_V23 = 0.027
A0_V23 = C_V23 + (1.0 - C_V23) / 3.0
BETA_V23 = A0_V23 - ETA_V23 / 2.0
NU_V23 = 0.87
GAMMA_V23 = 0.03
ZETA_V23 = 0.08
DELTA_V23 = 0.15


def basis_v23(n: int, seed: int = 0) -> np.ndarray:
    b = n // 2
    rng = np.random.default_rng(seed)
    W = np.tile(hadamard(8)[:6], (1, b // 8))
    V = np.repeat(W, 2, axis=1) * np.tile([1.0, -1.0], b) / np.sqrt(n)
    H = []
    for i in range(3):
        s = np.zeros(b)
        vals = np.tile([1.0, -1.0], b // 6)
        if i > 0:
            rng.shuffle(vals)
        s[i * b // 3 : (i + 1) * b // 3] = vals
        H.append(np.repeat(s, 2) * np.sqrt(3.0 / n))
    return np.vstack([V, H]).T


def mats_v23(sign: int) -> np.ndarray:
    M = np.zeros((3, 9, 9))
    f, h1, h2, h3, p, q, g, r, s = range(9)
    for i in range(3):
        a = np.zeros(9)
        a[f] = np.sqrt(C_V23)
        a[1 + i] = np.sqrt(1.0 - C_V23)
        M[i] = np.outer(a, a)
        M[i, 4, 4] = M[i, 5, 5] = NU_V23
        M[i, 6:, 6:] = BETA_V23 * np.eye(3)
    for i, (x, y) in enumerate([(g, r), (r, s), (s, g)]):
        M[i, x, y] = M[i, y, x] = ETA_V23 * (sign if i == 1 else 1)
    for i, (x, y) in enumerate([(f, p), (p, q), (q, g)]):
        M[i, x, y] = M[i, y, x] = GAMMA_V23
    return M


def pair_dist(a: np.ndarray, b: np.ndarray) -> float:
    n = len(a)
    k = min(int(np.sum(a != b)), int(np.sum(a == b)))
    return 2.0 * k * (n - k) / (n * (n - 1))


def acc_score(a: np.ndarray, b: np.ndarray) -> float:
    return max(float(np.mean(a == b)), float(np.mean(a != b)))


def arc_readout_with_gap(X: np.ndarray):
    n = len(X)
    order = np.argsort(np.arctan2(X[:, 1], X[:, 0]))
    Z = X[order]
    pref = np.vstack([np.zeros(2), np.cumsum(Z, axis=0)])
    i, j = np.triu_indices(n + 1, 1)
    mask = (j - i) < n
    i, j = i[mask], j[mask]
    d = j - i
    sums = pref[j] - pref[i]
    vals = (sums * sums).sum(1) / d + ((pref[-1] - sums) ** 2).sum(1) / (n - d)
    k = int(np.argmax(vals))
    lab = np.zeros(n, dtype=bool)
    lab[order[i[k] : j[k]]] = True
    keep = np.ones(len(vals), dtype=bool)
    keep[k] = False
    a_idx, b_idx = i[k], j[k]
    if a_idx == 0:
        keep &= ~((i == b_idx) & (j == n))
    if b_idx == n:
        keep &= ~((i == 0) & (j == a_idx))
    gap = float(vals[k] - np.max(vals[keep]))
    # By Lemma lem:suboptimal-arc-or-flip, the global suboptimal two-partition is either
    # a circular arc or a legal single-point flip from the optimal partition.
    a_cnt = int(lab.sum())
    s_all = X.sum(axis=0)
    sa = X[lab].sum(axis=0)
    own = float((sa @ sa) / a_cnt + ((s_all - sa) @ (s_all - sa)) / (n - a_cnt))
    best_flip = -np.inf
    for j in range(n):
        if lab[j] and a_cnt > 1:
            s1 = sa - X[j]; c_sz = a_cnt - 1
            best_flip = max(best_flip, float((s1 @ s1) / c_sz + ((s_all - s1) @ (s_all - s1)) / (n - c_sz)))
        elif (not lab[j]) and a_cnt < n - 1:
            s1 = sa + X[j]; c_sz = a_cnt + 1
            best_flip = max(best_flip, float((s1 @ s1) / c_sz + ((s_all - s1) @ (s_all - s1)) / (n - c_sz)))
    gap = min(gap, own - best_flip)
    return lab, gap


def reduced_readout(V: np.ndarray, u: np.ndarray):
    n = len(V)
    X = np.column_stack([np.ones(n) / np.sqrt(n), V @ u])
    X /= np.linalg.norm(X, axis=1)[:, None]
    return arc_readout_with_gap(X)


def audit_v23():
    print("=== 1. Auditing Tuned V23 Signed-Cycle Construction ===")
    P = mats_v23(1)
    N = mats_v23(-1)
    V = basis_v23(48, 0)
    V2 = basis_v23(48, 1)
    A = V[:, 0] > 0

    max_spec = 0.0
    max_proj = 0.0
    bnd_min_gap = 1.0
    bnd_min_obj = float("inf")
    bnd_fails = 0
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        for t in np.linspace(0.0, 1.0, 101):
            w = np.zeros(3)
            w[i] = t
            w[j] = 1.0 - t
            lp, Up = eigh(np.einsum("k,kij->ij", w, P))
            ln, Un = eigh(np.einsum("k,kij->ij", w, N))
            max_spec = max(max_spec, float(np.max(np.abs(lp - ln))))
            up, un = Up[:, -1], Un[:, -1]
            v1, v2 = V @ up, V2 @ un
            max_proj = max(max_proj, float(np.max(np.abs(np.outer(v1, v1) - np.outer(v2, v2)))))
            bnd_min_gap = min(bnd_min_gap, float(lp[-1] - lp[-2]), float(ln[-1] - ln[-2]))
            for Wmat, vec in [(V, up), (V2, un)]:
                lab, h = reduced_readout(Wmat, vec)
                if pair_dist(lab, A) > 0:
                    bnd_fails += 1
                bnd_min_obj = min(bnd_min_obj, h)

    # Full 201x201 simplex grid + exact path optimization
    grid_gaps = {}
    path_gaps = {}
    for label, M in [("minus", N), ("plus", P)]:
        gmin = 1.0
        for ii in range(201):
            for jj in range(201 - ii):
                w = np.array([ii, jj, 200 - ii - jj], dtype=float) / 200.0
                l = eigh(np.einsum("k,kij->ij", w, M), eigvals_only=True)
                gmin = min(gmin, float(l[-1] - l[-2]))
        grid_gaps[label] = gmin * ZETA_V23
        pg = []
        for idx in range(3):
            wb = (np.ones(3) - np.eye(3)[idx]) / 2.0
            def fg(t):
                w = wb * (1.0 - t) + np.ones(3) * t / 3.0
                l = eigh(np.einsum("k,kij->ij", w, M), eigvals_only=True)
                return float(l[-1] - l[-2])
            ts = np.linspace(0.0, 1.0, 1001)
            gs = np.array([fg(t) for t in ts])
            k0 = int(np.argmin(gs))
            sol = minimize_scalar(fg, bounds=(ts[max(0, k0 - 1)], ts[min(1000, k0 + 1)]),
                                  method="bounded", options={"xatol": 1e-15})
            pg.append(float(sol.fun) * ZETA_V23)
        path_gaps[label] = min(pg)

    # Legality, diagonals, 3rd-order moment & multi-n check
    J48 = np.ones((48, 48)) / 48.0
    SP = np.array([J48 + DELTA_V23 * (np.eye(48) - J48) + ZETA_V23 * V @ x @ V.T for x in P])
    SN = np.array([J48 + DELTA_V23 * (np.eye(48) - J48) + ZETA_V23 * V @ x @ V.T for x in N])
    SP2 = np.array([J48 + DELTA_V23 * (np.eye(48) - J48) + ZETA_V23 * V2 @ x @ V2.T for x in P])
    diag_diff_PN = float(np.max(np.abs(np.diagonal(SP, axis1=1, axis2=2) - np.diagonal(SN, axis1=1, axis2=2))))
    diag_diff_PP2 = float(np.max(np.abs(np.diagonal(SP, axis1=1, axis2=2) - np.diagonal(SP2, axis1=1, axis2=2))))
    nmin = float(48.0 * min(SP.min(), SN.min()))
    row_err = float(max(np.max(np.abs(SP.sum(2) - 1.0)), np.max(np.abs(SN.sum(2) - 1.0))))
    mineig = float(min(min(eigh(x, eigvals_only=True)[0] for x in SP),
                       min(eigh(x, eigvals_only=True)[0] for x in SN)))

    Sp_bar, Sn_bar = SP.mean(0), SN.mean(0)
    t2_diff = float(np.trace(Sp_bar @ Sp_bar) - np.trace(Sn_bar @ Sn_bar))
    t3_diff = float(np.trace(Sp_bar @ Sp_bar @ Sp_bar) - np.trace(Sn_bar @ Sn_bar @ Sn_bar))
    t3_theory = float(12.0 * (ZETA_V23 ** 3) * (ETA_V23 ** 3) / 27.0)

    scales = []
    for n in [48, 192, 768]:
        Vn = basis_v23(n, 0)
        An = Vn[:, 0] > 0
        Bn = Vn[:, 6:].sum(1) > 0
        ln0, Un0 = eigh(N.mean(0))
        lp0, Up0 = eigh(P.mean(0))
        lab_n, hn = reduced_readout(Vn, Un0[:, -1])
        lab_p, hp = reduced_readout(Vn, Up0[:, -1])
        scales.append({
            "n": n,
            "minus_gap": float((ln0[-1] - ln0[-2]) * ZETA_V23),
            "plus_gap": float((lp0[-1] - lp0[-2]) * ZETA_V23),
            "minus_obj_gap": hn,
            "plus_obj_gap": hp,
            "minus_err_to_A": int(min(np.sum(lab_n != An), np.sum(lab_n == An))),
            "plus_err_to_B": int(min(np.sum(lab_p != Bn), np.sum(lab_p == Bn))),
            "pair_change_pct": round(100.0 * pair_dist(lab_n, lab_p), 2),
            "flipped_objects": int(min(np.sum(lab_n != lab_p), np.sum(lab_n == lab_p))),
        })

    out = {
        "params": dict(c=C_V23, eta=ETA_V23, beta=BETA_V23, nu=NU_V23, gamma=GAMMA_V23, zeta=ZETA_V23, delta=DELTA_V23),
        "boundary_points": 303,
        "boundary_fails": bnd_fails,
        "boundary_max_full_spec_diff": max_spec * ZETA_V23,
        "boundary_max_proj_diff": max_proj,
        "boundary_min_eigengap": bnd_min_gap * ZETA_V23,
        "boundary_min_obj_gap": bnd_min_obj,
        "diag_diff_PN": diag_diff_PN,
        "diag_diff_PP2": diag_diff_PP2,
        "legal_nmin": nmin,
        "legal_row_err": row_err,
        "legal_mineig": mineig,
        "simplex_grid_min_gap": grid_gaps,
        "path_min_gap": path_gaps,
        "moment_t2_diff": t2_diff,
        "moment_t3_diff": t3_diff,
        "moment_t3_theory": t3_theory,
        "scales": scales,
    }
    print(json.dumps(out, indent=2))
    return out


def run_e2_phase():
    print("=== 2. Running E2 Exact Phase Diagram (3,535 grid points) ===")
    V = basis_v23(48, 0)
    A = V[:, 0] > 0
    g = V[:, 6:].sum(1) / np.sqrt(3.0)
    Z = np.column_stack([V[:, :6], g])
    W = np.array([np.eye(3)[i] * t + np.eye(3)[j] * (1.0 - t)
                  for i, j in combinations(range(3), 2) for t in np.linspace(0.0, 1.0, 9)]
                 + [np.ones(3) / 3.0])

    cs = np.linspace(0.65, 0.99, 35)
    bs = np.linspace(0.75, 0.999, 101)
    grid_actual = np.zeros((len(bs), len(cs)), dtype=int)
    grid_theory = np.zeros((len(bs), len(cs)), dtype=int)

    for ic, c1 in enumerate(cs):
        for ib, b in enumerate(bs):
            M = np.zeros((3, 7, 7))
            for i in range(3):
                a = np.zeros(7)
                a[0] = np.sqrt(c1)
                a[i + 1] = np.sqrt(1.0 - c1)
                M[i] = np.outer(a, a)
                M[i, 6, 6] = b
            _, u = np.linalg.eigh(np.einsum("ti,ijk->tjk", W, M))
            top = u[:, :, -1]
            labs = [reduced_readout(Z, v)[0] for v in top]
            theory = ((1.0 + 2.0 * c1) / 3.0 < b) and (b < (1.0 + c1) / 2.0)
            actual = all(pair_dist(v, A) == 0.0 for v in labs[:-1]) and (pair_dist(labs[-1], A) > 0.0)
            grid_theory[ib, ic] = int(theory)
            grid_actual[ib, ic] = int(actual)

    tp = int(np.sum((grid_theory == 1) & (grid_actual == 1)))
    tn = int(np.sum((grid_theory == 0) & (grid_actual == 0)))
    fp = int(np.sum((grid_theory == 1) & (grid_actual == 0)))
    fn = int(np.sum((grid_theory == 0) & (grid_actual == 1)))
    print(f"E2 match: TP={tp}, TN={tn}, FP={fp}, FN={fn}, total={tp+tn+fp+fn}")

    plot_e2_from_grid(cs, bs, grid_actual)
    return {"total": tp + tn + fp + fn, "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def run_e3_identifiability():
    print("=== 3. Running E3 Positive-vs-Negative Identifiability & Transition ===")
    V = basis_v23(48, 0)
    A = V[:, 0] > 0
    P, N = mats_v23(1), mats_v23(-1)
    W = np.array([np.eye(3)[i] * t + np.eye(3)[j] * (1.0 - t)
                  for i, j in combinations(range(3), 2) for t in np.linspace(0.0, 1.0, 41)])
    B_basis = []
    for i in range(9):
        for j in range(i, 9):
            b = np.zeros((9, 9))
            b[i, j] = b[j, i] = 1.0 if i == j else 1.0 / np.sqrt(2.0)
            B_basis.append(b)
    B_basis = np.array(B_basis)

    n = len(V)
    e_vec = np.ones(n) / np.sqrt(n)
    J = np.outer(e_vec, e_vec)
    I_n = np.eye(n)

    def has_common_grid_report(Pmat, Nmat, tau):
        lp, Up = np.linalg.eigh(np.einsum("ti,ijk->tjk", W, Pmat))
        ln, Un = np.linalg.eigh(np.einsum("ti,ijk->tjk", W, Nmat))
        sp_p = DELTA_V23 + ZETA_V23 * lp
        sp_n = DELTA_V23 + ZETA_V23 * ln
        def ok_grid(x, y, step):
            lo = np.ceil(np.maximum(x, y) / step - 1.0 - 1e-12)
            hi = np.floor(np.minimum(x, y) / step + 1.0 + 1e-12)
            return bool(np.all(lo <= hi))
        if not ok_grid(sp_p, sp_n, tau):
            return False
        dp = (1.0 / n) + DELTA_V23 * (1.0 - 1.0 / n) + ZETA_V23 * np.einsum("ni,kij,nj->kn", V, Pmat, V)
        dn = (1.0 / n) + DELTA_V23 * (1.0 - 1.0 / n) + ZETA_V23 * np.einsum("ni,kij,nj->kn", V, Nmat, V)
        if not ok_grid(dp, dn, tau / n):
            return False
        Vp = Up[:, :, -1] @ V.T
        Vn = Un[:, :, -1] @ V.T
        Pp = (1.0 / n) + Vp[:, :, None] * Vp[:, None, :]
        Pn = (1.0 / n) + Vn[:, :, None] * Vn[:, None, :]
        Hp = (1.0 / n) + sp_p[:, -1, None, None] * (Vp[:, :, None] * Vp[:, None, :])
        Hn = (1.0 / n) + sp_n[:, -1, None, None] * (Vn[:, :, None] * Vn[:, None, :])
        return ok_grid(Pp, Pn, tau / n) and ok_grid(Hp, Hn, tau / n)

    def eval_pair(Pmat, Nmat, eps, seed, group):
        lp, Up = np.linalg.eigh(np.einsum("ti,ijk->tjk", W, Pmat))
        ln, Un = np.linalg.eigh(np.einsum("ti,ijk->tjk", W, Nmat))
        sp_p = DELTA_V23 + ZETA_V23 * lp
        sp_n = DELTA_V23 + ZETA_V23 * ln
        up, un = Up[:, :, -1], Un[:, :, -1]
        Vp = up @ V.T
        Vn = un @ V.T
        # Exact formal O_full^tau scaled metrics (eq:bounded-precision-interface):
        # eigenvalues unscaled; projector, truncated spectral head H_2, and single-view diagonals scaled by n.
        proj_diff = float(n * np.max(np.abs(Vp[:, :, None] * Vp[:, None, :] - Vn[:, :, None] * Vn[:, None, :])))
        Hp = (1.0 / n) + sp_p[:, -1, None, None] * (Vp[:, :, None] * Vp[:, None, :])
        Hn = (1.0 / n) + sp_n[:, -1, None, None] * (Vn[:, :, None] * Vn[:, None, :])
        head_diff = float(n * np.max(np.abs(Hp - Hn)))
        spec_diff = float(ZETA_V23 * np.abs(lp - ln).max())
        diag_diff = float(n * ZETA_V23 * np.abs(np.einsum("ni,kij,nj->kn", V, Pmat - Nmat, V)).max())
        obs = max(proj_diff, head_diff, spec_diff, diag_diff)

        l0p, U0p = eigh(Pmat.mean(0))
        l0n, U0n = eigh(Nmat.mean(0))
        lab_p, _ = reduced_readout(V, U0p[:, -1])
        lab_n, _ = reduced_readout(V, U0n[:, -1])
        fail = sum(1 for v in np.vstack([up, un]) if pair_dist(reduced_readout(V, v)[0], A) > 0.0)
        BU = np.einsum("bij,tj->tib", B_basis, up)
        G = np.einsum("ta,tib->tiab", W, BU).reshape(-1, 135) / np.sqrt(len(W))
        sv = np.linalg.svd(G, compute_uv=False)
        return {
            "group": group,
            "eps": float(eps),
            "seed": int(seed),
            "obs": obs,
            "proj": proj_diff,
            "head": head_diff,
            "spectrum": spec_diff,
            "diag": diag_diff,
            "grid_1e3": has_common_grid_report(Pmat, Nmat, 1e-3),
            "joint": pair_dist(lab_p, lab_n),
            "plus_A": pair_dist(lab_p, A),
            "minus_A": pair_dist(lab_n, A),
            "fail": int(fail),
            "edgegap": float(ZETA_V23 * min((lp[:, -1] - lp[:, -2]).min(), (ln[:, -1] - ln[:, -2]).min())),
            "centergap": float(ZETA_V23 * min(l0p[-1] - l0p[-2], l0n[-1] - l0n[-2])),
            "sigma_min": float(sv[-1]),
            "rank": int(np.sum(sv > 1e-12 * sv[0])),
        }

    def observable_full_cert(M_red):
        S_views = np.array([J + DELTA_V23 * (I_n - J) + ZETA_V23 * (V @ M_red[i] @ V.T) for i in range(3)])

        def run_from_coalitions(ops_list):
            H_list, Pperp_list, lmin_list, l3_list, mid_list, delta_list, P_list = [], [], [], [], [], [], []
            for Op in ops_list:
                vals, vecs = eigh(Op)
                u2 = vecs[:, -2]
                Pe = J + np.outer(u2, u2)
                P_list.append(Pe)
                Pperp = I_n - Pe
                He = J + vals[-2] * np.outer(u2, u2)
                lmin, l3 = float(vals[0]), float(vals[-3])
                H_list.append(He); Pperp_list.append(Pperp)
                lmin_list.append(lmin); l3_list.append(l3)
                mid_list.append(0.5 * (lmin + l3)); delta_list.append(0.5 * (l3 - lmin))
            C_obs = np.mean([H + m * Pp for H, m, Pp in zip(H_list, mid_list, Pperp_list)], axis=0)
            _, c_vecs = eigh(C_obs)
            u_obs = c_vecs[:, -2]
            if u_obs @ V[:, 0] < 0:
                u_obs = -u_obs
            U_obs = np.column_stack([e_vec, u_obs])
            U_perp = null_space(U_obs.T)
            X_obs = U_obs / np.linalg.norm(U_obs, axis=1)[:, None]
            A_obs, h_obs = arc_readout_with_gap(X_obs)
            Low_mat = np.mean([H + lmin * Pp for H, lmin, Pp in zip(H_list, lmin_list, Pperp_list)], axis=0)
            High_mat = np.mean([H + l3 * Pp for H, l3, Pp in zip(H_list, l3_list, Pperp_list)], axis=0)
            a_obs = float(u_obs @ Low_mat @ u_obs)
            b_obs = float(eigh(U_perp.T @ High_mat @ U_perp, eigvals_only=True)[-1])
            r_obs = float(np.mean([Delta * np.linalg.norm(Pp @ u_obs) for Delta, Pp in zip(delta_list, Pperp_list)]))
            if a_obs > b_obs and r_obs < (a_obs - b_obs):
                t = r_obs / (a_obs - b_obs)
                b_emb = float(np.sqrt(n) * np.sqrt(2.0) * t / np.sqrt(1.0 + np.sqrt(1.0 - t * t)))
                unif_pen = float(2.0 * np.sqrt(n) * b_emb)
                certified = unif_pen < h_obs
            else:
                b_emb = float("inf"); unif_pen = float("inf"); certified = False
            max_pdiff = float(max(np.linalg.norm(p1 - p2, 2) for p1, p2 in combinations(P_list, 2)))
            return dict(a_minus_b=a_obs - b_obs, r_obs=r_obs, b_emb=b_emb, unif_pen=unif_pen,
                        h_obs=h_obs, certified=certified, max_proj_diff=max_pdiff)

        edge_ops = [0.5 * (S_views[i] + S_views[j]) for i, j in ((0, 1), (0, 2), (1, 2))]
        edge_res = run_from_coalitions(edge_ops)
        vert_res = run_from_coalitions(list(S_views))
        return {
            "n_min_entry": float(n * S_views.min()),
            "min_eig": float(min(eigh(s, eigvals_only=True)[0] for s in S_views)),
            "max_proj_view_diff": vert_res["max_proj_diff"],
            "max_proj_edge_diff": edge_res["max_proj_diff"],
            "a_minus_b": edge_res["a_minus_b"],
            "r_obs": edge_res["r_obs"],
            "b_emb": edge_res["b_emb"],
            "unif_pen": edge_res["unif_pen"],
            "h_obs": edge_res["h_obs"],
            "certified": edge_res["certified"],
            "vertex_a_minus_b": vert_res["a_minus_b"],
            "vertex_unif_pen": vert_res["unif_pen"],
            "vertex_h_obs": vert_res["h_obs"],
            "vertex_certified": vert_res["certified"],
        }

    hidden_ctrl = eval_pair(P, N, 0.0, 0, "hidden")

    def make_common(M):
        Mc = M.copy()
        Mc[:, :6, :] = 0.0
        Mc[:, :, :6] = 0.0
        Mc[:, 0, 0] = 1.0
        return Mc

    def make_noncommon_pos(sign, beta_safe=0.10, nu_safe=0.10):
        M = np.zeros((3, 9, 9))
        f, h1, h2, h3, p, q, g, r, s = range(9)
        for i in range(3):
            a = np.zeros(9)
            a[f] = np.sqrt(C_V23)
            a[1 + i] = np.sqrt(1.0 - C_V23)
            M[i] = np.outer(a, a)
            M[i, 4, 4] = M[i, 5, 5] = nu_safe
            M[i, 6:, 6:] = beta_safe * np.eye(3)
        for i, (x, y) in enumerate([(g, r), (r, s), (s, g)]):
            M[i, x, y] = M[i, y, x] = ETA_V23 * (sign if i == 1 else 1)
        for i, (x, y) in enumerate([(f, p), (p, q), (q, g)]):
            M[i, x, y] = M[i, y, x] = GAMMA_V23
        return M

    P_nc, N_nc = make_noncommon_pos(1), make_noncommon_pos(-1)
    common_ctrl = eval_pair(make_common(P), make_common(N), 0.0, 0, "common_projector")
    noncommon_ctrl = eval_pair(P_nc, N_nc, 0.0, 0, "noncommon_positive")
    # 201x201 simplex min gap for noncommon_positive
    grid_gaps_nc = []
    for i in range(201):
        for j in range(201 - i):
            w = np.array([i, j, 200 - i - j], dtype=float) / 200.0
            lp = np.linalg.eigvalsh(np.einsum("k,kij->ij", w, P_nc))
            ln = np.linalg.eigvalsh(np.einsum("k,kij->ij", w, N_nc))
            grid_gaps_nc.append(ZETA_V23 * min(lp[-1] - lp[-2], ln[-1] - ln[-2]))
    noncommon_ctrl["grid201_min_gap"] = float(min(grid_gaps_nc))
    noncommon_ctrl["obs_cert"] = observable_full_cert(P_nc)
    common_ctrl["obs_cert"] = observable_full_cert(make_common(P))
    hidden_ctrl["obs_cert"] = observable_full_cert(P)

    eps_list = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2]
    pert_rows = []
    for seed in range(8):
        rg = np.random.default_rng(900 + seed)
        E = rg.normal(size=(3, 9, 9))
        E = 0.5 * (E + E.transpose(0, 2, 1))
        E /= np.linalg.norm(E, ord=2, axis=(1, 2))[:, None, None]
        for ep in eps_list:
            pert_rows.append(eval_pair(P + ep * E, N + ep * E, ep, seed, "perturbed"))

    summary_pert = []
    for ep in eps_list:
        sub = [r for r in pert_rows if r["eps"] == ep]
        summary_pert.append({
            "eps": ep,
            "obs_med": float(np.median([r["obs"] for r in sub])),
            "obs_q25": float(np.percentile([r["obs"] for r in sub], 25)),
            "obs_q75": float(np.percentile([r["obs"] for r in sub], 75)),
            "grid_1e3_pass": int(sum(r["grid_1e3"] for r in sub)),
            "joint_med": float(np.median([r["joint"] for r in sub])),
            "joint_q25": float(np.percentile([r["joint"] for r in sub], 25)),
            "joint_q75": float(np.percentile([r["joint"] for r in sub], 75)),
            "rank_med": int(np.median([r["rank"] for r in sub])),
            "fail_max": int(max(r["fail"] for r in sub)),
            "sigma_med": float(np.median([r["sigma_min"] for r in sub])),
        })

    print("Common projector:", common_ctrl)
    print("Non-common positive:", noncommon_ctrl)
    print("Hidden cycle:", hidden_ctrl)
    for row in summary_pert:
        print(f"  eps={row['eps']:.0e} scaled_obs={row['obs_med']:.2e} grid(1e-3)={row['grid_1e3_pass']}/8 joint={row['joint_med']*100:.2f}% rank={row['rank_med']} fail_max={row['fail_max']}")

    plot_e3_from_summary(summary_pert)
    return {
        "common_projector": common_ctrl,
        "noncommon_positive": noncommon_ctrl,
        "hidden_cycle": hidden_ctrl,
        "perturbed": summary_pert,
    }


def run_e4_certification():
    print("=== 4. Running E4 Prediction vs Uniform vs Candidate-Aware Certification ===")
    dat = load_digits()
    rg = np.random.default_rng(20261124)
    n = 8
    pa_mat = ((np.arange(1, 2 ** (n - 1), dtype=np.uint32)[:, None] >> np.arange(n, dtype=np.uint32)) & 1).astype(float)
    pa_d = pa_mat.sum(1)

    def views_O(img):
        S = []
        for j in range(3):
            X = img[:, :, j : j + 6].reshape(len(img), -1).astype(float)
            X -= X.mean(0)
            sd = X.std(0)
            X /= np.where(sd > 1e-12, sd, 1.0)
            G = X @ X.T
            S.append(G / np.trace(G))
        return np.array(S)

    def emb(S):
        l, U = eigh(S)
        U2 = U[:, -2:]
        rn = np.linalg.norm(U2, axis=1)
        return U2 / np.maximum(rn[:, None], 1e-300), float(l[-2] - l[-3]), float(rn.min())

    def prep(S):
        l, U = eigh(S)
        U2 = U[:, -2:]
        H = (U2 * l[-2:]) @ U2.T
        V = null_space(np.column_stack([np.ones(n) / np.sqrt(n), U2]).T)
        R = V.T @ S @ V
        R = 0.5 * (R + R.T)
        return H, V, R

    def project_psd_trace(M, tau):
        w, Q = eigh(0.5 * (M + M.T))
        # Exact Euclidean projection onto the simplex {mu >= 0, sum(mu) = tau}
        u = np.sort(w)[::-1]
        cssv = np.cumsum(u) - tau
        ind = np.arange(1, len(u) + 1)
        cond = u - cssv / ind > 0
        rho_idx = int(np.flatnonzero(cond)[-1])
        theta = cssv[rho_idx] / float(rho_idx + 1)
        w_proj = np.maximum(w - theta, 0.0)
        B_hat = (Q * w_proj) @ Q.T
        return 0.5 * (B_hat + B_hat.T)

    def quant(p_tuple, b):
        # Unified Appendix E.4 PSD fixed-trace simplex quantizer:
        # diagonal in [0, tau], off-diagonal in [-tau/2, tau/2], followed by
        # Frobenius projection onto {B >= 0, tr(B) = tau}.
        H, V, R = p_tuple
        d = len(R)
        tau = float(np.trace(R))
        n_fields = d * (d + 1) // 2 - 1
        bits = 8 * int(np.ceil(n_fields * b / 8.0))
        if tau <= 1e-15:
            return H.copy(), 0.0, bits
        levels = float((1 << b) - 1)
        B_tilde = np.zeros_like(R)
        for j in range(d - 1):
            x = np.clip(R[j, j] / tau, 0.0, 1.0)
            q = np.floor(levels * x + 0.5)
            B_tilde[j, j] = tau * (q / levels)
        for j in range(d):
            for k in range(j + 1, d):
                x = np.clip(R[j, k] / tau + 0.5, 0.0, 1.0)
                q = np.floor(levels * x + 0.5)
                val = tau * (q / levels - 0.5)
                B_tilde[j, k] = val
                B_tilde[k, j] = val
        B_tilde[d - 1, d - 1] = tau - float(np.sum(np.diag(B_tilde)[: d - 1]))
        B_hat = project_psd_trace(B_tilde, tau)
        # Exact Frobenius error bound from eq:residual-quantization-error:
        # sqrt(d*(d-1)/2) * tau / L  (= sqrt(10) * tau / L for d = 5).
        er = np.sqrt(0.5 * d * (d - 1)) * tau / levels + 1e-12
        return H + V @ B_hat @ V.T, float(er), bits

    def certify_both(X, A, er, g, rho):
        if er >= g / 2.0 or rho <= np.sqrt(2.0) * er / (g - er):
            return "unknown", "unknown"
        Z = (pa_mat - pa_d[:, None] / n) / np.sqrt(pa_d * (1.0 - pa_d / n))[:, None]
        za = (A - A.mean()) / np.sqrt(A.sum() * (1.0 - A.mean()))
        zaX = za @ X
        zx = Z @ X
        cos = Z @ za
        mask = np.abs(cos) < 1.0 - 1e-10
        diff = (zx * zx).sum(1) - float(zaX @ zaX)
        op = np.sqrt(np.maximum(0.0, 1.0 - cos ** 2))
        F = np.sqrt(np.maximum(0.0, (zx * zx).sum(1) + float(zaX @ zaX) - 2.0 * cos * (zx @ zaX)))
        b = 4.0 * er / ((g - er) * rho)
        B_unif = 2.0 * np.sqrt(n) * b
        rad = np.minimum(B_unif, 2.0 * F * b + op * (b ** 2))
        hi = float(np.max((diff + rad)[mask]))
        lo = float(np.max((diff - rad)[mask]))
        glob = float(np.max(diff[mask]))
        def dec(l_val, h_val):
            return "retention" if h_val < -1e-10 else ("reversal" if l_val > 1e-10 else "unknown")
        return dec(glob - B_unif, glob + B_unif), dec(lo, hi)

    # Sample 20,000 tasks identically to unified 20,000-task protocol (deterministic seed 20261124)
    cons_tasks = []
    for task_id in range(20000):
        a, b_cls = rg.choice(10, 2, replace=False)
        idx = np.r_[
            rg.choice(np.flatnonzero(dat.target == a), n // 2, replace=False),
            rg.choice(np.flatnonzero(dat.target == b_cls), n // 2, replace=False),
        ]
        rg.shuffle(idx)
        S = views_O(dat.images[idx])
        X0, _, _ = emb(S[0])
        A, _ = arc_readout_with_gap(X0)
        if any(pair_dist(A, arc_readout_with_gap(emb(s)[0])[0]) > 0.0 for s in S[1:]):
            continue
        X_true, _, _ = emb(S.mean(0))
        B_true, h_true = arc_readout_with_gap(X_true)
        if h_true <= 1e-10:
            continue
        truth = "reversal" if pair_dist(A, B_true) > 0.0 else "retention"
        cons_tasks.append((task_id, S, A, B_true, truth))

    n_cons = len(cons_tasks)
    n_rev = sum(1 for t in cons_tasks if t[4] == "reversal")
    print(f"E4 sampled {n_cons} consensus tasks ({n_rev} reversals)")

    bit_grid = [4, 6, 8, 10, 12, 14, 16, 20, 24]
    rows = []
    for p_bits in bit_grid:
        unif_ok = cand_ok = rec_ok = unif_rev = cand_rev = unif_wrong = cand_wrong = 0
        total_bits = 0
        for _, S, A, B_true, truth in cons_tasks:
            ps = [prep(s) for s in S]
            qs = [quant(p_t, p_bits) for p_t in ps]
            total_bits = sum(x[2] for x in qs)
            X_hat, g_hat, rho_hat = emb(np.mean([x[0] for x in qs], axis=0))
            er = float(np.mean([x[1] for x in qs]))
            c_unif, c_cand = certify_both(X_hat, A, er, g_hat, rho_hat)
            B_hat, _ = arc_readout_with_gap(X_hat)
            if pair_dist(B_hat, B_true) == 0.0:
                rec_ok += 1
            if c_unif != "unknown":
                unif_ok += 1
                if truth == "reversal":
                    unif_rev += 1
                if c_unif != truth:
                    unif_wrong += 1
            if c_cand != "unknown":
                cand_ok += 1
                if truth == "reversal":
                    cand_rev += 1
                if c_cand != truth:
                    cand_wrong += 1
        assert unif_wrong == 0 and cand_wrong == 0, f"Certified error at p={p_bits}: unif={unif_wrong}, cand={cand_wrong}"
        row = {
            "p_bits": p_bits,
            "total_bits": total_bits,
            "recovery_pct": round(100.0 * rec_ok / n_cons, 2),
            "uniform_cert_pct": round(100.0 * unif_ok / n_cons, 2),
            "candidate_cert_pct": round(100.0 * cand_ok / n_cons, 2),
            "uniform_rev_cert": unif_rev,
            "candidate_rev_cert": cand_rev,
            "uniform_certified_errors": unif_wrong,
            "candidate_certified_errors": cand_wrong,
            "certified_errors": unif_wrong + cand_wrong,
        }
        rows.append(row)
        print(f"  p={p_bits:2d} ({total_bits:4d} bits): rec={row['recovery_pct']:6.2f}% | unif={row['uniform_cert_pct']:6.2f}% ({unif_rev}/{n_rev}, err={unif_wrong}) | cand={row['candidate_cert_pct']:6.2f}% ({cand_rev}/{n_rev}, err={cand_wrong})")

    plot_e4_from_rows(rows, n_cons)

    # Quantitative verification of Theorem 5.7 (non-zero coupling R != 0, zero reconstruction of T)
    # on the exact same 1,850 consensus tasks using distributed responses S_i U + scalar lambda_max(U_perp^T S_i U_perp).
    def iso_comp_e4(s_mat, q_terms):
        lv, Vv = eigh(s_mat)
        k_top = 2 + q_terms
        Uk = Vv[:, -k_top:]
        Hk = (Uk * lv[-k_top:]) @ Uk.T
        rem = 1.0 - float(np.sum(lv[-k_top:]))
        mu = rem / (n - 1 - k_top) if (n - 1 - k_top) > 0 else 0.0
        J_mat = np.ones((n, n)) / n
        return Hk + mu * (np.eye(n) - J_mat - Uk @ Uk.T)

    thm57_stats = {}
    for label_u in ["U0_summary", "U1_1step", "Uq2_2term"]:
        thm57_stats[label_u] = {"unif": 0, "cand": 0, "unif_rev": 0, "cand_rev": 0, "err": 0, "r_nonzero": 0}
    for _, S, A, B_true, truth in cons_tasks:
        S_bar = S.mean(0)
        C0 = np.mean([iso_comp_e4(s, 0) for s in S], axis=0)
        U0 = eigh(C0)[1][:, -2:]
        U1, _ = np.linalg.qr(S_bar @ U0, mode="reduced")
        C2 = np.mean([iso_comp_e4(s, 2) for s in S], axis=0)
        U2 = eigh(C2)[1][:, -2:]
        Z = (pa_mat - pa_d[:, None] / n) / np.sqrt(pa_d * (1.0 - pa_d / n))[:, None]
        za = (A - A.mean()) / np.sqrt(A.sum() * (1.0 - A.mean()))
        cos = Z @ za
        mask = np.abs(cos) < 1.0 - 1e-10
        op = np.sqrt(np.maximum(0.0, 1.0 - cos ** 2))
        for label_u, U_cand in [("U0_summary", U0), ("U1_1step", U1), ("Uq2_2term", U2)]:
            Up = null_space(np.column_stack([np.ones(n) / np.sqrt(n), U_cand]).T)
            B_blk = U_cand.T @ S_bar @ U_cand
            R_blk = Up.T @ S_bar @ U_cand
            a_val = float(eigh(B_blk, eigvals_only=True)[0])
            b_dist = float(np.mean([eigh(Up.T @ s @ Up, eigvals_only=True)[-1] for s in S]))
            R_norm = float(np.linalg.norm(R_blk, "fro"))
            if R_norm > 1e-12:
                thm57_stats[label_u]["r_nonzero"] += 1
            rn = np.linalg.norm(U_cand, axis=1)
            rho_U = float(rn.min())
            X_U = U_cand / rn[:, None]
            if a_val > b_dist and rho_U > np.sqrt(2.0) * R_norm / (a_val - b_dist):
                b_R = 2.0 * np.sqrt(2.0) * R_norm / ((a_val - b_dist) * rho_U)
                zaX = za @ X_U
                zx = Z @ X_U
                diff = (zx * zx).sum(1) - float(zaX @ zaX)
                F = np.sqrt(np.maximum(0.0, (zx * zx).sum(1) + float(zaX @ zaX) - 2.0 * cos * (zx @ zaX)))
                glob = float(np.max(diff[mask]))
                B_unif = 2.0 * np.sqrt(n) * b_R
                rad = 2.0 * F * b_R + op * (b_R ** 2)
                hi = float(np.max((diff + rad)[mask]))
                lo = float(np.max((diff - rad)[mask]))
                cu = "retention" if (glob + B_unif) < -1e-10 else ("reversal" if (glob - B_unif) > 1e-10 else "unknown")
                cc = "retention" if hi < -1e-10 else ("reversal" if lo > 1e-10 else "unknown")
                if cu != "unknown":
                    thm57_stats[label_u]["unif"] += 1
                    if truth == "reversal":
                        thm57_stats[label_u]["unif_rev"] += 1
                    if cu != truth:
                        thm57_stats[label_u]["err"] += 1
                if cc != "unknown":
                    thm57_stats[label_u]["cand"] += 1
                    if truth == "reversal":
                        thm57_stats[label_u]["cand_rev"] += 1
                    if cc != truth:
                        thm57_stats[label_u]["err"] += 1
    thm57_summary = {}
    for label_u, st in thm57_stats.items():
        assert st["err"] == 0, f"Theorem 5.7 certified error in {label_u}!"
        thm57_summary[label_u] = {
            "r_nonzero": st["r_nonzero"],
            "uniform_cert_count": st["unif"],
            "uniform_cert_pct": round(100.0 * st["unif"] / n_cons, 2),
            "uniform_rev_cert": st["unif_rev"],
            "candidate_cert_count": st["cand"],
            "candidate_cert_pct": round(100.0 * st["cand"] / n_cons, 2),
            "candidate_rev_cert": st["cand_rev"],
            "certified_errors": st["err"],
        }
        print(f"  Thm 5.7 (R!=0, no T) {label_u:10s}: unif={thm57_summary[label_u]['uniform_cert_pct']:5.2f}% ({st['unif_rev']}/{n_rev}) | cand={thm57_summary[label_u]['candidate_cert_pct']:5.2f}% ({st['cand_rev']}/{n_rev}) | err={st['err']}")

    return {"n_consensus": n_cons, "n_reversals": n_rev, "quantizer": "appendix_e4_psd_simplex", "rows": rows, "thm57_nonzero_coupling": thm57_summary}


def check_dual_label_neutrality():
    print("=== 5. Checking Dual-Label Value Neutrality on Two-Factor Witnesses ===")
    out = {}
    for name in ["factorial_centered_witness.npz", "unique_centered_witness.npz"]:
        d = np.load(BASE / "results" / "two_factor_intervention" / name, allow_pickle=True)
        parts_arr = d["partitions"]
        A = parts_arr[0].astype(bool)
        B = parts_arr[-1].astype(bool)
        y_dig = d["digit_labels"].astype(bool)
        y_bg = d["background_labels"].astype(bool)
        acc_A_dig = acc_score(A, y_dig)
        acc_B_dig = acc_score(B, y_dig)
        acc_A_bg = acc_score(A, y_bg)
        acc_B_bg = acc_score(B, y_bg)
        out[name] = {
            "n": int(len(A)),
            "pair_change_pct": round(100.0 * pair_dist(A, B), 2),
            "acc_A_digit": round(acc_A_dig, 4),
            "acc_B_digit": round(acc_B_dig, 4),
            "delta_acc_digit": round(acc_B_dig - acc_A_dig, 4),
            "acc_A_bg": round(acc_A_bg, 4),
            "acc_B_bg": round(acc_B_bg, 4),
            "delta_acc_bg": round(acc_B_bg - acc_A_bg, 4),
        }
        print(name, out[name])
    return out


def save_plot(fig, name, output_dir):
    for suffix in ("pdf", "png"):
        fig.savefig(output_dir / f"{name}.{suffix}", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def plot_e2_from_grid(cs, bs, grid_actual, output_dir=FIG_DIR):
    fig, ax = plt.subplots(figsize=(5.5, 3.35), layout="constrained")
    fill = matplotlib.colors.to_rgba(VERMILION, 0.44)
    cmap = matplotlib.colors.ListedColormap(["none", fill])
    ax.pcolormesh(cs, bs, grid_actual, cmap=cmap, vmin=0, vmax=1, shading="nearest")
    c_line = np.linspace(cs[0], cs[-1], 300)
    grand, = ax.plot(c_line, (1.0 + 2.0 * c_line) / 3.0, color=BLUE,
                     label=r"$a_\star=(1+2c)/3$")
    boundary, = ax.plot(c_line, (1.0 + c_line) / 2.0, color=PALETTE["gray"], ls="--",
                        label=r"$a_\partial=(1+c)/2$")
    ax.set(xlabel=r"Cross-view reference coherence $c$", ylabel=r"Hidden strength $\beta$")
    ax.grid(axis="y")
    ax.legend(handles=[Patch(facecolor=fill, label="Strict reversal"), grand, boundary],
              loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3)
    save_plot(fig, "e2_phase_diagram", output_dir)


def plot_e3_from_summary(summary_pert, output_dir=FIG_DIR):
    fig, ax = plt.subplots(figsize=(6.4, 3.35), layout="constrained")
    right = ax.twinx()
    xs = np.array([r["eps"] for r in summary_pert])
    drift = np.array([[r[f"obs_{key}"] for key in ("med", "q25", "q75")] for r in summary_pert]).T
    distance = 100 * np.array(
        [[r[f"joint_{key}"] for key in ("med", "q25", "q75")] for r in summary_pert]).T
    matched = xs[[r["grid_1e3_pass"] == 8 for r in summary_pert]]
    band = ax.axvspan(matched[0], matched[-1], color="#E5E7EB", alpha=0.65, zorder=0,
                      label=r"Shared report, 8/8 ($\tau=10^{-3}$)")
    ax.fill_between(xs, drift[1], drift[2], color=BLUE, alpha=0.14)
    left_line, = ax.loglog(xs, drift[0], "o-", color=BLUE, ms=3.8, lw=1.7,
                           label="Boundary drift (median and IQR)")
    right.fill_between(xs, distance[1], distance[2], color=VERMILION, alpha=0.14)
    right_line, = right.plot(xs, distance[0], "s-", color=VERMILION, ms=3.8, lw=1.7,
                             label="Partition distance (median and IQR)")
    control = right.axhline(0, color=PALETTE["gray"], ls="--", lw=1.05, label="Positive controls")
    ax.set(xlabel=r"Perturbation norm $\varepsilon$")
    ax.set_ylabel(r"Scaled boundary drift $d_{\mathrm{obs}}^{\mathrm{scaled}}$", color=BLUE)
    right.set_ylabel(r"Joint partition distance $d_{\mathrm{pair}}$", color=VERMILION)
    right.set_ylim(-3, 60)
    right.set_yticks(np.arange(0, 61, 10))
    right.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    ax.tick_params(axis="y", colors=BLUE)
    right.tick_params(axis="y", colors=VERMILION)
    ax.spines["left"].set_color(BLUE)
    right.spines["left"].set_visible(False)
    right.spines["bottom"].set_visible(False)
    right.spines["right"].set_visible(True)
    right.spines["right"].set_color(VERMILION)
    ax.grid(axis="x", alpha=0.4)
    right.legend(handles=[left_line, right_line, band, control], loc="lower center",
                 bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False)
    fig.savefig(output_dir / "e3_identifiability_transition.pdf", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def plot_e4_from_rows(rows, output_dir=FIG_DIR):
    fig, ax = plt.subplots(figsize=(5.5, 3.35), layout="constrained")
    bx = [r["total_bits"] for r in rows]
    ax.plot(bx, [r["recovery_pct"] for r in rows], "o-", color=TEAL, ms=4.5,
            label="Exact recovery")
    ax.plot(bx, [r["candidate_cert_pct"] for r in rows], "s-", color=VERMILION, ms=4.5,
            label="Candidate-aware certificate")
    ax.plot(bx, [r["uniform_cert_pct"] for r in rows], "D--", color=BLUE, ms=3.5,
            markerfacecolor="white", label="Uniform certificate")
    ax.set(xlabel="Additional uplink bits (three views)", ylabel="Share of consensus tasks",
           ylim=(-4, 105), xticks=bx)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    ax.grid(axis="y")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3)
    save_plot(fig, "e4_prediction_vs_certification", output_dir)


def audit_v23_interval_mpmath():
    """50-digit outward-rounded mpmath.iv interval-arithmetic audit of tuned signed-cycle operators."""
    import mpmath as mp
    from mpmath import iv
    print("=== 6. Running 50-digit Outward-Rounded Interval Audit (mpmath.iv) ===")
    mp.dps = 50
    iv.dps = 50

    def iv_rat(num, den=1):
        return iv.mpf(int(num)) / iv.mpf(int(den))

    def iv_mm(A, B):
        m, k, n = len(A), len(B), len(B[0])
        BT = [[B[r][c] for r in range(k)] for c in range(n)]
        return [[sum((A[i][p] * BT[j][p] for p in range(k)), iv.mpf(0)) for j in range(n)] for i in range(m)]

    def iv_trans(A):
        return [[A[r][c] for r in range(len(A))] for c in range(len(A[0]))]

    def iv_gs_orthonormal(W_float):
        n = len(W_float)
        cols = []
        for j in range(n):
            v = [iv.mpf(float(W_float[i, j])) for i in range(n)]
            for q in cols:
                dot = sum((q[i] * v[i] for i in range(n)), iv.mpf(0))
                v = [v[i] - dot * q[i] for i in range(n)]
            nrm = mp.iv.sqrt(sum((x * x for x in v), iv.mpf(0)))
            assert nrm.a > iv.mpf(0), "Interval Gram-Schmidt pivot not positive"
            cols.append([x / nrm for x in v])
        return iv_trans(cols)

    def iv_sym_eigh_enclosure(M_iv):
        n = len(M_iv)
        M_mid = np.array([[float(M_iv[i][j].mid) for j in range(n)] for i in range(n)])
        M_mid = 0.5 * (M_mid + M_mid.T)
        _, W = eigh(M_mid)
        Q = iv_gs_orthonormal(W)
        B = iv_mm(iv_trans(Q), iv_mm(M_iv, Q))
        maxrad = iv.mpf(0)
        for i in range(n):
            row_rad = sum((abs(B[i][j]) for j in range(n) if j != i), iv.mpf(0))
            if row_rad.b > maxrad.b:
                maxrad = row_rad.b
        lows = sorted(B[i][i].a for i in range(n))
        highs = sorted(B[i][i].b for i in range(n))
        eigs = [iv.mpf([(lows[i] - maxrad).a, (highs[i] + maxrad).b]) for i in range(n)]
        q_top = [Q[i][n - 1] for i in range(n)]
        # Rayleigh quotient theta = q_top^T M q_top = B_{n-1,n-1}
        mu = B[n - 1][n - 1]
        Mq = [sum((M_iv[i][j] * q_top[j] for j in range(n)), iv.mpf(0)) for i in range(n)]
        res2 = sum(((Mq[i] - mu * q_top[i]) ** 2 for i in range(n)), iv.mpf(0))
        res_hi = mp.iv.sqrt(res2).b
        # Pure interval checks: (1) lambda_9_lo - lambda_8_hi > 0, (2) theta_lo - lambda_8_hi > 0
        gap_lo = (eigs[-1].a - eigs[-2].b).a
        assert gap_lo > iv.mpf(0), f"Spectral gap not certified positive: {gap_lo}"
        rayleigh_sep_lo = (mu.a - eigs[-2].b).a
        assert rayleigh_sep_lo > iv.mpf(0), f"Rayleigh denominator not certified positive: {rayleigh_sep_lo}"
        sin_hi = (res_hi / rayleigh_sep_lo).b
        vec_err_hi = (mp.iv.sqrt(iv.mpf(2)) * sin_hi).b
        return eigs, q_top, gap_lo, vec_err_hi

    c = iv_rat(85, 100)
    eta = iv_rat(27, 1000)
    nu = iv_rat(87, 100)
    gamma = iv_rat(3, 100)
    zeta = iv_rat(8, 100)
    delta = iv_rat(15, 100)
    a_star = c + (iv.mpf(1) - c) / iv.mpf(3)
    beta = a_star - eta / iv.mpf(2)
    sc = mp.iv.sqrt(c)
    s1c = mp.iv.sqrt(iv.mpf(1) - c)

    def build_iv_M(chi):
        Ms = []
        for i in range(3):
            M = [[iv.mpf(0) for _ in range(9)] for _ in range(9)]
            a = [iv.mpf(0)] * 9
            a[0] = sc
            a[1 + i] = s1c
            for r in range(9):
                for col in range(9):
                    M[r][col] = a[r] * a[col]
            M[4][4] += nu
            M[5][5] += nu
            for k in (6, 7, 8):
                M[k][k] += beta
            if i == 0:
                M[6][7] += eta; M[7][6] += eta
                M[0][4] += gamma; M[4][0] += gamma
            elif i == 1:
                M[7][8] += iv.mpf(chi) * eta; M[8][7] += iv.mpf(chi) * eta
                M[4][5] += gamma; M[5][4] += gamma
            else:
                M[8][6] += eta; M[6][8] += eta
                M[5][6] += gamma; M[6][5] += gamma
            Ms.append(M)
        return Ms

    Mp_iv = build_iv_M(+1)
    Mm_iv = build_iv_M(-1)
    V_float = basis_v23(48, 0)
    sig_A = np.where(V_float[:, 0] > 0, 1, -1)
    sig_B = np.where((V_float[:, 6] + V_float[:, 7] + V_float[:, 8]) > 0, 1, -1)
    s48 = mp.iv.sqrt(iv.mpf(48))
    V_iv = []
    for row_idx in range(48):
        row_iv = []
        for col_idx in range(9):
            val = V_float[row_idx, col_idx]
            if abs(val) < 1e-12:
                row_iv.append(iv.mpf(0))
            elif col_idx < 6:
                row_iv.append(iv.mpf(1 if val > 0 else -1) / s48)
            else:
                row_iv.append(iv.mpf(1 if val > 0 else -1) / iv.mpf(4))
        V_iv.append(row_iv)

    min_eig_lo_iv = None
    min_entry_lo_iv = None
    max_rowsum_err_iv = iv.mpf(0)
    for Ms in (Mp_iv, Mm_iv):
        for M in Ms:
            eigs, _, _, _ = iv_sym_eigh_enclosure(M)
            cand_e = delta.a if delta.a < (delta + zeta * eigs[0]).a else (delta + zeta * eigs[0]).a
            if min_eig_lo_iv is None or cand_e < min_eig_lo_iv:
                min_eig_lo_iv = cand_e
            S_full = iv_mm(iv_mm(V_iv, M), iv_trans(V_iv))
            for r in range(48):
                rsum = iv.mpf(0)
                for col in range(48):
                    entry = iv_rat(1, 48) + delta * ((iv.mpf(1) if r == col else iv.mpf(0)) - iv_rat(1, 48)) + zeta * S_full[r][col]
                    rsum += entry
                    en_lo = (iv.mpf(48) * entry).a
                    if min_entry_lo_iv is None or en_lo < min_entry_lo_iv:
                        min_entry_lo_iv = en_lo
                rerr = abs(rsum - iv.mpf(1)).b
                if rerr > max_rowsum_err_iv:
                    max_rowsum_err_iv = rerr

    def certify_partition_iv(q_top, vec_err_hi, target_sig):
        """Pure 50-digit outward-rounded global 2-means certification over all 2^{47}-1 bipartitions.

        1) Constructs an exact snapped/merged point set X_snap on the open right semicircle:
           overlapping 50-digit intervals are explicitly merged to a single shared exact coordinate,
           and consecutive merged clusters are strictly ordered in exact 50-digit arithmetic.
        2) Evaluates all 1,128 contiguous circular arcs of X_snap in pure 50-digit mpmath.iv
           (which by Lemma lem:circle-arcs equals the global optimum over all 2^{47}-1 bipartitions
           of X_snap, including any tie-cluster splits).
        3) Transfers global optimality from X_snap to the true eigenvector embedding X_true over
           ALL 2^{47}-1 bipartitions simultaneously (allowing arbitrary coordinate swaps within
           X_true) via the exact 1-Lipschitz circle map bound ||X_true - X_snap||_F <= b_snap
           and global transfer bound |mu_C(X_true) - mu_C(X_snap)| <= 2*sqrt(n)*b_snap + b_snap^2.
        """
        q_mid = [iv.mpf(q_top[k].mid) for k in range(9)]
        mid_rad2 = sum(((q_top[k] - q_mid[k]) ** 2 for k in range(9)), iv.mpf(0))
        u_err_hi = (vec_err_hi + mp.iv.sqrt(mid_rad2)).b
        y_true_rad = (iv.mpf(3) * u_err_hi).b  # exact from ||V_{r,:}||_2 = 3/sqrt(48)

        # Compute exact interval y_mid_iv for each object and sort by exact 50-digit midpoint
        y_mid_iv = [s48 * sum((V_iv[r][k] * q_mid[k] for k in range(9)), iv.mpf(0)) for r in range(48)]
        order = sorted(range(48), key=lambda idx: y_mid_iv[idx].mid)

        # Explicitly merge overlapping intervals into strictly separated clusters
        # Merge tolerance = exact interval overlap (or within 1e-30); assign every member of a cluster
        # the EXACT same point coordinate y_snap_c = iv.mpf(y_mid_iv[rep].mid).
        clusters = [[order[0]]]
        cluster_hi = y_mid_iv[order[0]].b
        for idx in order[1:]:
            if y_mid_iv[idx].a <= cluster_hi:
                clusters[-1].append(idx)
                if y_mid_iv[idx].b > cluster_hi:
                    cluster_hi = y_mid_iv[idx].b
            else:
                clusters.append([idx])
                cluster_hi = y_mid_iv[idx].b

        y_snap_by_idx = {}
        cluster_reps = []
        for cl in clusters:
            rep_y = iv.mpf(y_mid_iv[cl[0]].mid)
            cluster_reps.append(rep_y)
            for idx in cl:
                y_snap_by_idx[idx] = rep_y
        # Certify strict total order across all merged clusters in exact 50-digit arithmetic
        for c_i in range(len(cluster_reps) - 1):
            assert cluster_reps[c_i] < cluster_reps[c_i + 1], "Merged clusters not strictly ordered"

        # Certify target split is exact [0, 24) vs [24, 48) with no cluster crossing the split
        ord_sig = target_sig[np.array(order)]
        is_target_split = (np.all(ord_sig[:24] == ord_sig[0]) and np.all(ord_sig[24:] == -ord_sig[0]))
        if not is_target_split:
            return False, iv.mpf(0)
        assert y_snap_by_idx[order[23]] < iv.mpf(0) and y_snap_by_idx[order[24]] > iv.mpf(0), "Split cluster crosses zero"

        # Pure 50-digit outward-rounded Frobenius bound ||X_true - X_snap||_F <= b_snap
        # Since phi(y) = (1, y)/sqrt(1+y^2) has ||phi'(y)||_2 = 1/(1+y^2) <= 1 everywhere,
        # ||X_true,r - X_snap,r||_2 <= |y_true,r - y_snap,r| <= (|y_mid,r - y_snap,r| + 3*u_err_hi).b
        snap_err2 = iv.mpf(0)
        for r in range(48):
            delta_r = (abs(y_mid_iv[r] - y_snap_by_idx[r]) + y_true_rad).b
            snap_err2 = snap_err2 + delta_r * delta_r
        b_snap_hi = mp.iv.sqrt(snap_err2).b
        transfer_buf = (iv.mpf(2) * s48 * b_snap_hi + b_snap_hi * b_snap_hi).b

        # Evaluate all 1,128 contiguous arcs of X_snap in pure 50-digit interval arithmetic
        X_ord = []
        for idx in order:
            yi = y_snap_by_idx[idx]
            denom = mp.iv.sqrt(iv.mpf(1) + yi * yi)
            X_ord.append((iv.mpf(1) / denom, yi / denom))

        px = [iv.mpf(0)]
        py = [iv.mpf(0)]
        for x0, x1 in X_ord:
            px.append(px[-1] + x0)
            py.append(py[-1] + x1)
        tot_x, tot_y = px[48], py[48]

        def arc_obj(i, j):
            d = iv.mpf(j - i)
            d2 = iv.mpf(48 - (j - i))
            sx = px[j] - px[i]
            sy = py[j] - py[i]
            rx = tot_x - sx
            ry = tot_y - sy
            return (sx * sx + sy * sy) / d + (rx * rx + ry * ry) / d2

        target_obj = arc_obj(0, 24)
        min_gap_lo_iv = None
        # (a) All 1,126 non-target contiguous circular arcs (covers every Voronoi-consistent competitor)
        for i in range(48):
            for j in range(i + 1, 49):
                d = j - i
                if d == 48 or (i == 0 and j == 24) or (i == 24 and j == 48):
                    continue
                gap_ij_lo = (target_obj - arc_obj(i, j) - transfer_buf).a
                if min_gap_lo_iv is None or gap_ij_lo < min_gap_lo_iv:
                    min_gap_lo_iv = gap_ij_lo
        # (b) All 48 single-point flips from target T (covers any non-Voronoi runner-up:
        #     if the strongest competitor C* != T is not Voronoi-consistent, a strict-descent
        #     single-point move from C* must land on T, so C* is a 1-point flip of T!)
        sx0, sy0 = px[24], py[24]
        sx1, sy1 = tot_x - sx0, tot_y - sy0
        d23, d25 = iv.mpf(23), iv.mpf(25)
        for k_pos in range(48):
            xk, yk = X_ord[k_pos]
            if k_pos < 24:
                c0x, c0y = sx0 - xk, sy0 - yk
                c1x, c1y = sx1 + xk, sy1 + yk
                flip_obj = (c0x * c0x + c0y * c0y) / d23 + (c1x * c1x + c1y * c1y) / d25
            else:
                c0x, c0y = sx0 + xk, sy0 + yk
                c1x, c1y = sx1 - xk, sy1 - yk
                flip_obj = (c0x * c0x + c0y * c0y) / d25 + (c1x * c1x + c1y * c1y) / d23
            gap_k_lo = (target_obj - flip_obj - transfer_buf).a
            if gap_k_lo < min_gap_lo_iv:
                min_gap_lo_iv = gap_k_lo
        assert min_gap_lo_iv is not None and min_gap_lo_iv > iv.mpf(0), f"Arc+1flip cert failed: {min_gap_lo_iv}"
        return True, min_gap_lo_iv

    def iv_mix(Ms, w_rats):
        M = [[iv.mpf(0) for _ in range(9)] for _ in range(9)]
        for wi, Mi in zip(w_rats, Ms):
            if wi == 0:
                continue
            for r in range(9):
                for col in range(9):
                    M[r][col] += wi * Mi[r][col]
        return M

    w_star = [iv_rat(1, 3)] * 3
    bary = {}
    for name, Ms, sig in [("neg_bary_A", Mm_iv, sig_A), ("pos_bary_B", Mp_iv, sig_B)]:
        _, q_top, gap_lo, verr = iv_sym_eigh_enclosure(iv_mix(Ms, w_star))
        ok, hmarg_iv = certify_partition_iv(q_top, verr, sig)
        bary[name] = dict(certified=ok, spectral_gap_lo=float((zeta * gap_lo).a),
                          hard_margin_lo=float(hmarg_iv.a),
                          hard_margin_lo_str=mp.nstr(mp.mpf(hmarg_iv.a), 15))

    grid_pts = [(i, j, 200 - i - j) for i in range(201) for j in range(201 - i)]
    W201 = np.array(grid_pts, dtype=float) / 200.0
    ep = np.linalg.eigvalsh(np.einsum("ti,ijk->tjk", W201, mats_v23(+1)))
    em = np.linalg.eigvalsh(np.einsum("ti,ijk->tjk", W201, mats_v23(-1)))
    ip_min = int(np.argmin(ep[:, -1] - ep[:, -2]))
    im_min = int(np.argmin(em[:, -1] - em[:, -2]))
    tightest = {}
    for tag, Ms, idx in [("pos_tightest", Mp_iv, ip_min), ("neg_tightest", Mm_iv, im_min)]:
        i, j, k = grid_pts[idx]
        _, _, gap_lo, _ = iv_sym_eigh_enclosure(iv_mix(Ms, [iv_rat(i, 200), iv_rat(j, 200), iv_rat(k, 200)]))
        sg_lo_iv = (zeta * gap_lo).a
        tightest[tag] = dict(w_200=[i, j, k], spectral_gap_lo=float(sg_lo_iv.a),
                             spectral_gap_lo_str=mp.nstr(mp.mpf(sg_lo_iv.a), 15))

    bd_cert_ok, bd_total = 0, 0
    bd_min_sgap_iv = None
    bd_min_hmarg_iv = None
    bd_max_spec_diff_iv = iv.mpf(0)
    for face in range(3):
        i1, i2 = [x for x in range(3) if x != face]
        for k in range(101):
            w_rats = [iv.mpf(0)] * 3
            w_rats[i1] = iv_rat(k, 100)
            w_rats[i2] = iv_rat(100 - k, 100)
            ep_iv, qp, gp, vp = iv_sym_eigh_enclosure(iv_mix(Mp_iv, w_rats))
            em_iv, qm, gm, vm = iv_sym_eigh_enclosure(iv_mix(Mm_iv, w_rats))
            for a_e, b_e in zip(ep_iv, em_iv):
                sd_hi = abs(zeta * (a_e - b_e)).b
                if sd_hi > bd_max_spec_diff_iv:
                    bd_max_spec_diff_iv = sd_hi
            for q_t, g_l, v_e in ((qp, gp, vp), (qm, gm, vm)):
                bd_total += 1
                ok, hm_iv = certify_partition_iv(q_t, v_e, sig_A)
                sg_iv = (zeta * g_l).a
                if bd_min_sgap_iv is None or sg_iv < bd_min_sgap_iv:
                    bd_min_sgap_iv = sg_iv
                if bd_min_hmarg_iv is None or hm_iv < bd_min_hmarg_iv:
                    bd_min_hmarg_iv = hm_iv
                bd_cert_ok += int(ok)

    # Universal 384x384 row-type legality check valid for ALL n=48L and ALL M_b' identities (pure 50-digit iv)
    s3_iv = mp.iv.sqrt(iv.mpf(3))
    c1 = [(iv.mpf(-1),), (iv.mpf(1),)]
    c2 = [(iv.mpf(a), iv.mpf(b)) for a in (-1, 1) for b in (-1, 1)]
    c3 = [(iv.mpf(a), iv.mpf(b), iv.mpf(d)) for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)]
    cg = [(s3_iv, iv.mpf(0), iv.mpf(0)), (-s3_iv, iv.mpf(0), iv.mpf(0)),
          (iv.mpf(0), s3_iv, iv.mpf(0)), (iv.mpf(0), -s3_iv, iv.mpf(0)),
          (iv.mpf(0), iv.mpf(0), s3_iv), (iv.mpf(0), iv.mpf(0), -s3_iv)]
    cqg = [(iv.mpf(q),) + g for q in (-1, 1) for g in cg]
    block_specs = [
        [([0, 1, 4], c3), ([5], c1), ([6, 7, 8], cg)],
        [([0, 2], c2), ([4, 5], c2), ([6, 7, 8], cg)],
        [([0, 3], c2), ([4], c1), ([5, 6, 7, 8], cqg)],
    ]
    univ_entry_lo_iv = None
    for Ms in (Mp_iv, Mm_iv):
        for vi in range(3):
            total_bmin = iv.mpf(0)
            for idxs, choices in block_specs[vi]:
                bmin = None
                for rr in choices:
                    for ss in choices:
                        val = iv.mpf(0)
                        for ai, ra in zip(idxs, rr):
                            for bi, sb in zip(idxs, ss):
                                val += ra * Ms[vi][ai][bi] * sb
                        if bmin is None or val.a < bmin.a:
                            bmin = val
                total_bmin += bmin
            nS_min_lo = ((iv.mpf(1) - delta) + zeta * total_bmin).a
            if univ_entry_lo_iv is None or nS_min_lo < univ_entry_lo_iv:
                univ_entry_lo_iv = nS_min_lo
    assert univ_entry_lo_iv > iv.mpf(0), "Universal entry lower bound not positive"

    # Continuous 1D boundary cover: 3 edges x 80 sub-intervals x 2 worlds = 480 segments (PURE 50-digit iv!)
    n_seg = 80
    cont_bd_sgap_lo_iv = None
    for Ms in (Mp_iv, Mm_iv):
        for (i1, i2) in [(0, 1), (1, 2), (2, 0)]:
            D_iv = [[Ms[i1][r][k] - Ms[i2][r][k] for k in range(9)] for r in range(9)]
            D_mid = np.array([[float(D_iv[r][k].mid) for k in range(9)] for r in range(9)])
            _, Wd = eigh(0.5 * (D_mid + D_mid.T))
            Qd = iv_gs_orthonormal(Wd)
            Bd = iv_mm(iv_trans(Qd), iv_mm(D_iv, Qd))
            rad_d = iv.mpf(0)
            for r in range(9):
                rr = sum((abs(Bd[r][k]) for k in range(9) if k != r), iv.mpf(0))
                if rr.b > rad_d.b:
                    rad_d = rr.b
            L_edge_hi = iv.mpf(0)
            for r in range(9):
                cand_L = (abs(Bd[r][r]) + rad_d).b
                if cand_L > L_edge_hi:
                    L_edge_hi = cand_L
            weyl_buf_hi = (iv.mpf(2) * iv_rat(1, 2 * n_seg) * L_edge_hi).b
            for seg in range(n_seg):
                t_mid = iv_rat(2 * seg + 1, 2 * n_seg)
                M_seg = [[t_mid * Ms[i1][r][k] + (iv.mpf(1) - t_mid) * Ms[i2][r][k] for k in range(9)] for r in range(9)]
                _, _, g_lo, _ = iv_sym_eigh_enclosure(M_seg)
                seg_gap_lo = (g_lo - weyl_buf_hi).a
                assert seg_gap_lo > iv.mpf(0), f"Continuous 1D boundary segment failed: {seg_gap_lo}"
                seg_sgap_lo = (zeta * seg_gap_lo).a
                if cont_bd_sgap_lo_iv is None or seg_sgap_lo < cont_bd_sgap_lo_iv:
                    cont_bd_sgap_lo_iv = seg_sgap_lo

    def iv_tr_pow3(M):
        M2 = iv_mm(M, M)
        M3 = iv_mm(M2, M)
        return sum((M3[i][i] for i in range(9)), iv.mpf(0))

    dt3_iv = (zeta ** 3) * (iv_tr_pow3(iv_mix(Mp_iv, w_star)) - iv_tr_pow3(iv_mix(Mm_iv, w_star)))
    dt3_th = iv.mpf(12) * ((zeta * eta) ** 3) / iv.mpf(27)
    dt3_err_hi_iv = abs(dt3_iv - dt3_th).b
    ev_off = eigh(0.18 * mats_v23(+1)[0] + 0.367 * mats_v23(+1)[1] + 0.453 * mats_v23(+1)[2], eigvals_only=True)

    out = dict(
        dps=50,
        legality=dict(
            mineig_lo=float(min_eig_lo_iv.a),
            mineig_lo_str=mp.nstr(mp.mpf(min_eig_lo_iv.a), 15),
            n48_min_entry_lo=float(min_entry_lo_iv.a),
            universal_rowtype_n_min_entry_lo=float(univ_entry_lo_iv.a),
            universal_rowtype_n_min_entry_lo_str=mp.nstr(mp.mpf(univ_entry_lo_iv.a), 15),
            max_rowsum_err_hi=float(max_rowsum_err_iv.b),
        ),
        continuous_1d_boundary_cover=dict(
            segments_per_edge=n_seg,
            total_segments_both_worlds=6 * n_seg,
            certified_min_spectral_gap_lo=float(cont_bd_sgap_lo_iv.a),
            certified_min_spectral_gap_lo_str=mp.nstr(mp.mpf(cont_bd_sgap_lo_iv.a), 15),
        ),
        barycenter=bary,
        tightest_interior_201=tightest,
        offgrid_ref_point_sgap=float(ZETA_V23 * (ev_off[-1] - ev_off[-2])),
        boundary_303x2=dict(
            certified=bd_cert_ok,
            total=bd_total,
            min_spectral_gap_lo=float(bd_min_sgap_iv.a),
            min_hard_margin_lo=float(bd_min_hmarg_iv.a),
            min_hard_margin_lo_str=mp.nstr(mp.mpf(bd_min_hmarg_iv.a), 15),
            max_spec_enclosure_diff_hi=float(bd_max_spec_diff_iv.b),
        ),
        delta_T3_err_hi=float(dt3_err_hi_iv.b),
    )
    print(f"IV Audit DONE (PURE 50-digit iv): mineig_lo={out['legality']['mineig_lo_str']}, univ_n*min_lo={out['legality']['universal_rowtype_n_min_entry_lo_str']}")
    print(f"  1D cont boundary (480 segs): min_S_gap_lo={out['continuous_1d_boundary_cover']['certified_min_spectral_gap_lo_str']}")
    print(f"  bd_606={bd_cert_ok}/{bd_total} (min_hmarg_lo={out['boundary_303x2']['min_hard_margin_lo_str']}), "
          f"pos_bary={bary['pos_bary_B']['hard_margin_lo_str']}, neg_bary={bary['neg_bary_A']['hard_margin_lo_str']}")
    print(f"  tightest_201_pos={tightest['pos_tightest']['spectral_gap_lo_str']}, offgrid={out['offgrid_ref_point_sgap']:.10e}, dt3_err_hi={out['delta_T3_err_hi']:.3e}")
    return out


def audit_centered_gram_signed_cycle(scales=(48, 96, 192)):
    """Verify Corollary cor:centered-gram-signed-cycle in the centered unit-trace PSD Gram class."""
    P_red, N_red = mats_v23(1), mats_v23(-1)
    c_M, delta0, lam0 = 0.05, 0.15, 0.30
    P_s = P_red + c_M * np.eye(9)[None, :, :]
    N_s = N_red + c_M * np.eye(9)[None, :, :]
    rows = []
    for n in scales:
        L = n // 48; b = n // 2
        V = basis_v23(n, 0); V2 = basis_v23(n, 1)
        A = V[:, 0] > 0
        v0_pairs = np.ones(b) / np.sqrt(11.0 * n)
        for l in range(L):
            v0_pairs[8 * l] = -np.sqrt(11.0 / n)
            v0_pairs[8 * l + 1] = -np.sqrt(11.0 / n)
        v0 = np.repeat(v0_pairs, 2)
        e_vec = np.ones(n) / np.sqrt(n)
        J = np.outer(e_vec, e_vec); P0 = np.outer(v0, v0); I_n = np.eye(n)
        def mk(M, Vm):
            raw = [lam0 * P0 + (delta0 / (n - 2)) * (I_n - J - P0) + ZETA_V23 * (Vm @ M[i] @ Vm.T) for i in range(3)]
            T0 = float(np.trace(raw[0]))
            return np.array([m / T0 for m in raw]), T0
        Gp, T0 = mk(P_s, V); Gn, _ = mk(N_s, V); Gp2, _ = mk(P_s, V2)
        max_center = float(max(np.linalg.norm(s @ e_vec) for s in np.r_[Gp, Gn]))
        min_eig_eperp = float(min(eigh(s, eigvals_only=True)[1] for s in np.r_[Gp, Gn]))
        max_dg = float(max(
            np.max(np.abs(np.diagonal(Gp, axis1=1, axis2=2) - np.diagonal(Gn, axis1=1, axis2=2))),
            np.max(np.abs(np.diagonal(Gp, axis1=1, axis2=2) - np.diagonal(Gp2, axis1=1, axis2=2))),
        ))
        max_sp = max_pr = 0.0; bnd_fails = 0; bnd_min_obj = float("inf")
        for i, j in ((0, 1), (0, 2), (1, 2)):
            for t in np.linspace(0.0, 1.0, 11):
                lp, Up = eigh(t * Gp[i] + (1.0 - t) * Gp[j])
                ln, Un = eigh(t * Gn[i] + (1.0 - t) * Gn[j])
                max_sp = max(max_sp, float(np.max(np.abs(lp - ln))))
                max_pr = max(max_pr, float(np.linalg.norm(Up[:, -2:] @ Up[:, -2:].T - Un[:, -2:] @ Un[:, -2:].T, 2)))
                for U_top in (Up[:, -2:], Un[:, -2:]):
                    X = U_top / np.linalg.norm(U_top, axis=1)[:, None]
                    lab, gap = arc_readout_with_gap(X)
                    bnd_min_obj = min(bnd_min_obj, gap)
                    if pair_dist(lab, A) > 0.0:
                        bnd_fails += 1
        lp0, Up0 = eigh(Gp.mean(0)); ln0, Un0 = eigh(Gn.mean(0))
        Xp = Up0[:, -2:] / np.linalg.norm(Up0[:, -2:], axis=1)[:, None]
        Xn = Un0[:, -2:] / np.linalg.norm(Un0[:, -2:], axis=1)[:, None]
        lab_p, g_p = arc_readout_with_gap(Xp); lab_n, g_n = arc_readout_with_gap(Xn)
        t3 = float(np.trace(np.linalg.matrix_power(Gp.mean(0), 3)) - np.trace(np.linalg.matrix_power(Gn.mean(0), 3)))
        rows.append(dict(
            n=n, T0=T0, max_center=max_center, min_eig_eperp=min_eig_eperp,
            max_spec_diff=max_sp, max_proj_diff=max_pr, max_diag_diff=max_dg,
            bnd_fails=bnd_fails, bnd_min_obj=bnd_min_obj,
            gc_gap_plus=float(lp0[-2] - lp0[-3]), gc_gap_minus=float(ln0[-2] - ln0[-3]),
            gc_obj_plus=g_p, gc_obj_minus=g_n, gc_dist_plus=pair_dist(lab_p, A), gc_dist_minus=pair_dist(lab_n, A),
            t3_diff=t3, t3_theory=float(12.0 * (ZETA_V23 * ETA_V23 / T0) ** 3 / 27.0),
        ))
    return rows


if __name__ == "__main__":
    import sys
    out_path = RES_DIR / "v26_identifiability_summary.json"
    if "--plot-only" in sys.argv:
        import argparse
        parser = argparse.ArgumentParser(description="Render phase diagram and perturbation transition figures from archived results.")
        parser.add_argument("--plot-only", action="store_true")
        parser.add_argument("--figure-dir", type=Path, default=FIG_DIR)
        args = parser.parse_args()
        summary = json.loads(out_path.read_text(encoding="utf-8"))
        cs = np.linspace(0.65, 0.99, 35)
        bs = np.linspace(0.75, 0.999, 101)
        g = np.array([[int((1.0 + 2.0 * c1) / 3.0 < b < (1.0 + c1) / 2.0) for c1 in cs] for b in bs])
        phase = summary["e2_phase"]
        if phase["fp"] or phase["fn"] or int(g.sum()) != phase["tp"] or g.size - int(g.sum()) != phase["tn"]:
            raise ValueError("Archived phase-diagram readouts do not match the theoretical phase grid.")
        args.figure_dir.mkdir(parents=True, exist_ok=True)
        plot_e2_from_grid(cs, bs, g, args.figure_dir)
        plot_e3_from_summary(summary["e3_identifiability"]["perturbed"], args.figure_dir)
        print(f"Rendered phase diagram and perturbation transition figures in {args.figure_dir.resolve()}")
    elif "--audit-extra" in sys.argv and out_path.exists():
        summary = json.loads(out_path.read_text(encoding="utf-8"))
        summary["v23_interval_mpmath"] = audit_v23_interval_mpmath()
        summary["centered_gram_audit"] = audit_centered_gram_signed_cycle()
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"Updated {out_path} with interval audit and centered-Gram audit.")
    else:
        summary = {
            "v23_audit": audit_v23(),
            "v23_interval_mpmath": audit_v23_interval_mpmath(),
            "centered_gram_audit": audit_centered_gram_signed_cycle(),
            "e2_phase": run_e2_phase(),
            "e3_identifiability": run_e3_identifiability(),
            "dual_label_neutrality": check_dual_label_neutrality(),
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"Saved full verified summary to {out_path}")
