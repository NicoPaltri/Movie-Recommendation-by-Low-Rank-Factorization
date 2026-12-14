"""Verification on a small synthetic example + difficult case (ill-conditioning).

Part A: checks the SGD implementation on a small synthetic low-rank matrix
        and verifies the regularized normal equations of the fixed-factor
        subproblem (M3) against an independent least-squares solve.
Part B: studies the conditioning of the fixed-factor subproblems
        (Q^T Q) and (Q^T Q + lambda * s * I) on MovieLens 100K for the
        selected model (k=20, lambda=0.1, eta=0.01).
"""

import numpy as np
import pandas as pd

from M1_M2 import load_ratings, split_ratings
from M3_M4 import MatrixFactorizationSGD, SEED


def solve_fixed_factor(Q, y, reg, s):
    """Regularized normal equations (Q^T Q + reg*s*I) p = Q^T y."""
    k = Q.shape[1]
    return np.linalg.solve(Q.T @ Q + reg * s * np.eye(k), Q.T @ y)


def synthetic_check():
    rng = np.random.default_rng(SEED)
    m, n, k_true, noise = 60, 50, 3, 0.1

    U = rng.normal(0, 0.4, size=(m, k_true))
    V = rng.normal(0, 0.4, size=(n, k_true))
    R = 3.0 + rng.normal(0, 0.3, m)[:, None] + rng.normal(0, 0.3, n)[None, :] + U @ V.T

    mask = rng.random((m, n)) < 0.6
    users, movies = np.nonzero(mask)
    ratings = R[users, movies] + rng.normal(0, noise, len(users))
    df = pd.DataFrame({"user_id": users, "movie_id": movies, "rating": ratings})

    perm = rng.permutation(len(df))
    train = df.iloc[perm[: int(0.8 * len(df))]]
    val = df.iloc[perm[int(0.8 * len(df)):]]

    model = MatrixFactorizationSGD(k=k_true, learning_rate=0.01, reg=0.01,
                                   epochs=300, seed=SEED).fit(train, val)

    # Error against the noise-free ground truth on unobserved entries
    hidden_u, hidden_i = np.nonzero(~mask)
    hidden = pd.DataFrame({"user_id": hidden_u, "movie_id": hidden_i,
                           "rating": R[hidden_u, hidden_i]})

    print("=== A1. SGD ON A SYNTHETIC RANK-3 MATRIX (60 x 50, 60% observed, noise sd 0.1) ===")
    print(f"Observed entries:            {len(df)}")
    print(f"Train RMSE:                  {model.rmse(train):.4f}")
    print(f"Validation RMSE (best ep.):  {model.best_val_rmse:.4f} (epoch {model.best_epoch})")
    print(f"RMSE on unobserved entries:  {model.rmse(hidden):.4f}")
    print(f"Std of true ratings:         {R.std():.4f}")

    # A2: normal equations vs. independent augmented least squares
    reg = 0.1
    max_rel = 0.0
    for u in range(m):
        rows = train[train["user_id"] == u]
        idx = model.movie_ids.get_indexer(rows["movie_id"])
        Q = model.V[idx]
        uu = model.user_ids.get_loc(u)
        y = (rows["rating"].to_numpy() - model.mu - model.user_bias[uu]
             - model.movie_bias[idx])
        s = len(rows)
        p_ne = solve_fixed_factor(Q, y, reg, s)
        A = np.vstack([Q, np.sqrt(reg * s) * np.eye(Q.shape[1])])
        b = np.concatenate([y, np.zeros(Q.shape[1])])
        p_ls = np.linalg.lstsq(A, b, rcond=None)[0]
        max_rel = max(max_rel, np.linalg.norm(p_ne - p_ls) / np.linalg.norm(p_ls))
    print("\n=== A2. FIXED-FACTOR SUBPROBLEM: NORMAL EQUATIONS VS AUGMENTED LSTSQ ===")
    print(f"Max relative difference over {m} users: {max_rel:.2e}")


def conditioning(F, groups, reg, k):
    rows = []
    for s, idx in groups:
        Q = F[idx]
        G = Q.T @ Q
        sv = np.linalg.svd(G, compute_uv=False)
        kappa_plain = sv[0] / sv[-1] if sv[-1] > 0 else np.inf
        kappa_reg = (sv[0] + reg * s) / (sv[-1] + reg * s)
        rows.append({"s": s, "rank_deficient": s < k,
                     "kappa_plain": kappa_plain, "kappa_reg": kappa_reg})
    return pd.DataFrame(rows)


def summarize(df, label):
    out = []
    for name, part in [("s < k", df[df.rank_deficient]), ("s >= k", df[~df.rank_deficient])]:
        if len(part) == 0:
            continue
        out.append({
            "Subproblem": label, "Group": name, "Count": len(part),
            "Median_kappa(QtQ)": np.median(part.kappa_plain),
            "Max_kappa(QtQ)": part.kappa_plain.max(),
            "Median_kappa(reg)": np.median(part.kappa_reg),
            "Max_kappa(reg)": part.kappa_reg.max(),
        })
    return out


def movielens_conditioning():
    ratings = load_ratings()
    train, val, _ = split_ratings(ratings, seed=SEED)
    model = MatrixFactorizationSGD().fit(train, val)
    k, reg = model.k, model.reg

    u_idx = model.user_ids.get_indexer(train["user_id"])
    i_idx = model.movie_ids.get_indexer(train["movie_id"])

    user_groups = [(len(g), i_idx[g]) for g in pd.Series(np.arange(len(train))).groupby(u_idx).groups.values()]
    movie_groups = [(len(g), u_idx[g]) for g in pd.Series(np.arange(len(train))).groupby(i_idx).groups.values()]

    # User subproblem: fixed V (rows of rated movies); movie subproblem: fixed U.
    users = conditioning(model.V, [(s, np.asarray(ix)) for s, ix in user_groups], reg, k)
    movies = conditioning(model.U, [(s, np.asarray(ix)) for s, ix in movie_groups], reg, k)

    table = pd.DataFrame(summarize(users, "user (V fixed)") + summarize(movies, "movie (U fixed)"))
    pd.set_option("display.float_format", lambda x: f"{x:.3g}")
    print("\n=== B. CONDITIONING OF THE FIXED-FACTOR SUBPROBLEMS (k=20, lambda=0.1) ===")
    print(f"Users: {len(users)} (min s_u = {users.s.min()}) | Movies: {len(movies)} (min s_i = {movies.s.min()})")
    print(table.to_string(index=False))


if __name__ == "__main__":
    synthetic_check()
    movielens_conditioning()
