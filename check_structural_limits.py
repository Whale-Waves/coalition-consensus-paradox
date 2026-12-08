"""Independent finite checks of the all-face structural limits.

The analytic proof covers continuous simplices. These binary64 diagnostics
compare convex QP solutions, spectra, explicit Gram formulas, sparse witnesses,
and the actual row-normalized hard readout. They are not interval proofs.
"""
import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import linprog, minimize, minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261031


def nearest_point(columns):
    gram = columns.T @ columns
    m = gram.shape[0]
    result = minimize(
        lambda q: float(q @ gram @ q), np.full(m, 1 / m),
        jac=lambda q: 2 * gram @ q,
        bounds=[(0, 1)] * m,
        constraints={"type": "eq", "fun": lambda q: q.sum() - 1,
                     "jac": lambda q: np.ones(m)},
        method="SLSQP", options={"ftol": 1e-13, "maxiter": 2000})
    if not result.success:
        raise AssertionError(result.message)
    return float(result.fun), result.x


def largest(matrix):
    return float(np.linalg.eigvalsh(matrix)[-1])


def geometry_checks(rng):
    records = []
    errors = {"hull_spectral": 0.0, "gram_threshold": 0.0,
              "window_bound_violation": 0.0}
    interior_cases = 0
    for m in range(2, 9):
        for trial in range(30):
            columns = .2 * rng.normal(size=(m + 2, m))
            columns[0] = 1
            columns /= np.linalg.norm(columns, axis=0)
            gram = columns.T @ columns
            assert gram.min() > 0
            c, q = nearest_point(columns)
            face = min(nearest_point(np.delete(columns, i, axis=1))[0]
                       for i in range(m))
            error = abs(largest((columns * q) @ columns.T) - c)
            errors["hull_spectral"] = max(errors["hull_spectral"], error)
            bound = (1 - c) / (m - 1) ** 2
            errors["window_bound_violation"] = max(
                errors["window_bound_violation"], face - c - bound)
            assert error < 2e-10 and face - c <= bound + 2e-10
            inverse = np.linalg.inv(gram)
            z = inverse @ np.ones(m)
            weights = z / z.sum()
            if weights.min() > 1e-7:
                exact_c = 1 / z.sum()
                exact_face = exact_c + np.min(
                    weights ** 2 / (np.diag(inverse) - weights ** 2 / exact_c))
                err = max(abs(c - exact_c), abs(face - exact_face))
                assert err < 2e-10
                errors["gram_threshold"] = max(errors["gram_threshold"], err)
                interior_cases += 1
            records.append({"m": m, "trial": trial, "a_star_over_alpha": c,
                            "face_over_alpha": face, "window_upper": bound})
    return {"cases": len(records), "interior_Gram_cases": interior_cases,
            "errors": errors, "records": records}


def sparse_witness_checks(rng):
    records = []
    for r in (2, 3, 4, 5):
        for trial in range(12):
            m = r + 4
            for attempt in range(100):
                heads = .3 * rng.normal(size=(r, m))
                heads[0] = 1
                heads /= np.linalg.norm(heads, axis=0)
                strengths = rng.uniform(.99, 1.01, size=m)
                weights = rng.dirichlet(np.ones(m))
                reference = (heads * (strengths * weights)) @ heads.T
                if (heads.T @ heads).min() > 0 and strengths.min() - largest(reference) > .01:
                    break
            else:
                raise AssertionError("failed to generate a nontrivial reference mixture")
            beta = (largest(reference) + strengths.min()) / 2
            perturbation = .1 * (strengths.min() - beta)
            hidden = .02 * rng.normal(size=(m, 3))
            hidden[:, 0] = 1
            hidden /= np.linalg.norm(hidden, axis=1)[:, None]
            z = rng.normal(size=(m, 3, 3))
            residuals = z @ z.transpose(0, 2, 1)
            residuals /= np.linalg.eigvalsh(residuals)[:, -1, None, None]
            blocks = beta * hidden[:, :, None] * hidden[:, None, :] + perturbation * residuals
            assert all(largest(block) < strength for block, strength in zip(blocks, strengths))
            competitor = np.einsum("i,ijk->jk", weights, blocks)
            assert largest(competitor) > largest(reference)
            g = np.linalg.eigh(competitor)[1][:, -1]
            supports = np.einsum("j,ijk,k->i", g, blocks, g)
            assert supports.min() > 0
            scaled = heads * np.sqrt(strengths / supports)
            c, q = nearest_point(scaled)
            p = scaled @ q
            active = np.flatnonzero(scaled.T @ p - c < 2e-7)
            system = np.vstack((scaled[:, active], np.ones((1, len(active)))))
            solution = linprog(rng.normal(size=len(active)), A_eq=system,
                               b_eq=np.r_[p, 1], bounds=(0, None), method="highs")
            assert solution.success, solution.message
            sparse_q = np.zeros(m)
            sparse_q[active] = solution.x
            sparse_w = sparse_q / supports
            sparse_w /= sparse_w.sum()
            reference = (heads * (strengths * sparse_w)) @ heads.T
            competitor = np.einsum("i,ijk->jk", sparse_w, blocks)
            gap = float(g @ competitor @ g - largest(reference))
            support_size = int(np.count_nonzero(sparse_w > 1e-7))
            assert 2 <= support_size <= r and gap > 1e-7
            records.append({"r": r, "m": m, "trial": trial,
                            "all_singletons_reference_dominant": True,
                            "witness_support": support_size, "gap": gap})
    return {"cases": len(records), "records": records}


def hard_objectives(embedding):
    n = len(embedding)
    labels, values = [], []
    for mask in range(1, 1 << (n - 1)):
        lab = np.array([0] + [(mask >> j) & 1 for j in range(n - 1)])
        sse = sum(float(np.sum((embedding[lab == c] -
                               embedding[lab == c].mean(axis=0)) ** 2))
                  for c in (0, 1))
        labels.append(lab)
        values.append(sse)
    return labels, np.array(values)


def hard_readout_checks(rng):
    records = []
    n, b, m = 8, 4, 4
    e = np.ones(n) / np.sqrt(n)
    g = np.repeat([1, 1, -1, -1], 2) / np.sqrt(n)
    target = np.arange(n) % 2
    lift = np.zeros((n, b))
    for j in range(b):
        lift[2 * j, j], lift[2 * j + 1, j] = 1 / np.sqrt(2), -1 / np.sqrt(2)
    for trial in range(24):
        for attempt in range(100):
            raw = 1 + .01 * rng.normal(size=(b, m))
            raw /= np.linalg.norm(raw, axis=0)
            heads = lift @ raw
            error = np.max(abs(np.sqrt(n) * np.tile([1, -1], b)[:, None] * heads - 1))
            if error <= .05:
                break
        else:
            raise AssertionError("failed to generate the fixed coordinate neighborhood")
        weights = rng.dirichlet(np.ones(m))
        alpha, delta = .25, .05
        a = alpha * largest((heads * weights) @ heads.T)
        for mode, beta in (("reference", .20), ("competitor", (a + alpha) / 2)):
            operators = [np.outer(e, e) + delta * (np.eye(n) - np.outer(e, e)) +
                         alpha * np.outer(u, u) + beta * np.outer(g, g)
                         for u in heads.T]
            assert min(s.min() for s in operators) > 0
            fused = sum(w * s for w, s in zip(weights, operators))
            eigs, vectors = np.linalg.eigh(fused)
            embedding = vectors[:, -2:]
            embedding /= np.linalg.norm(embedding, axis=1, keepdims=True)
            labels, objectives = hard_objectives(embedding)
            target_index = next(i for i, lab in enumerate(labels) if np.array_equal(lab, target))
            best_index = int(np.argmin(objectives))
            if mode == "reference":
                assert best_index == target_index
            else:
                assert objectives[target_index] > objectives[best_index] + 1e-7
            sorted_values = np.sort(objectives)
            assert sorted_values[1] > sorted_values[0] + 1e-7
            records.append({"trial": trial, "mode": mode,
                            "coordinate_error": float(error),
                            "reference_minus_competitor": float(a - beta),
                            "retained_gap": float(eigs[-2] - eigs[-3]),
                            "hard_gap": float(sorted_values[1] - sorted_values[0])})
    return {"states": len(records), "partitions_per_state": 127, "records": records}


def extremal_and_scope_checks():
    exact = []
    for m in (4, 16, 64, 256):
        alpha, c = Fraction(1, 4), Fraction(63, 64)
        width = alpha * (1 - c) / (m - 1) ** 2
        assert width == Fraction(1, 256 * (m - 1) ** 2)
        exact.append({"m": m, "width": str(width), "balanced_margin": str(width / 2)})
    angles = 2 * np.pi * np.arange(3) / 3
    columns = np.vstack((np.cos(angles), np.sin(angles)))
    full = largest(columns @ columns.T / 3)
    face_values = []
    for omitted in range(3):
        a, b = np.delete(columns, omitted, axis=1).T
        value = minimize_scalar(
            lambda w: largest(w * np.outer(a, a) + (1 - w) * np.outer(b, b)),
            bounds=(0, 1), method="bounded", options={"xatol": 1e-14}).fun
        face_values.append(float(value))
    face = min(face_values)
    assert abs(full - .5) < 1e-12 and abs(face - .75) < 1e-12
    assert face - full > (1 - full) / 4 + .1
    return {"main_family_exact": exact,
            "non_acute_scope_control": {"rank": 2, "views": 3,
                                         "full": full, "face": face}}


def main():
    rng = np.random.default_rng(SEED)
    result = {"seed": SEED, "precision": "binary64 diagnostics; analytic proof is in the paper",
              "geometry": geometry_checks(rng),
              "sparse_witness": sparse_witness_checks(rng),
              "hard_readout": hard_readout_checks(rng),
              "extremal_and_scope": extremal_and_scope_checks()}
    result["source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    output = ROOT / "results" / "verification" / "structural_limits.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"geometry_cases": result["geometry"]["cases"],
                      "interior_Gram_cases": result["geometry"]["interior_Gram_cases"],
                      "errors": result["geometry"]["errors"],
                      "sparse_witness_cases": result["sparse_witness"]["cases"],
                      "hard_readout_states": result["hard_readout"]["states"],
                      "all_checks_passed": True}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
