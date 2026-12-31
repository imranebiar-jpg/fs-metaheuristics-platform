import os
import time
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.spatial.distance import cdist

plt.rcParams["figure.dpi"] = 120
plt.rcParams["axes.edgecolor"] = "#CBD5E1"

K_DEFAULT, LAM_DEFAULT = 5, 0.5


def stratified_split(X, y, test_ratio=0.20, seed=42):
    rng = np.random.default_rng(seed)
    idx_0, idx_1 = np.where(y == 0)[0], np.where(y == 1)[0]
    rng.shuffle(idx_0); rng.shuffle(idx_1)
    n0_test = max(1, int(round(len(idx_0) * test_ratio)))
    n1_test = max(1, int(round(len(idx_1) * test_ratio)))
    test_idx = np.concatenate([idx_0[:n0_test], idx_1[:n1_test]])
    train_idx = np.concatenate([idx_0[n0_test:], idx_1[n1_test:]])
    rng.shuffle(train_idx); rng.shuffle(test_idx)
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def fit_transform_split(X_tr, X_te):
    medians = np.nanmedian(X_tr, axis=0)
    medians = np.where(np.isnan(medians), 0.0, medians)
    X_tr_imp = np.where(np.isnan(X_tr), medians, X_tr)
    X_te_imp = np.where(np.isnan(X_te), medians, X_te)

    mean = X_tr_imp.mean(axis=0)
    std = X_tr_imp.std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    return (X_tr_imp - mean) / std, (X_te_imp - mean) / std, medians, mean, std


def solve_plne_mrmr(r, c, K=5, lam=0.5):
    t0 = time.perf_counter()
    n = len(r)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    m = len(pairs)
    total_vars = n + m  # 15 + 105 = 120

    c_obj = np.zeros(total_vars)
    c_obj[:n] = -r
    for idx_p, (i, j) in enumerate(pairs):
        c_obj[n + idx_p] = lam * c[i, j]

    rows, lbs, ubs = [], [], []
    row_card = np.zeros(total_vars); row_card[:n] = 1.0
    rows.append(row_card); lbs.append(1.0); ubs.append(float(K))

    for idx_p, (i, j) in enumerate(pairs):
        y_col = n + idx_p
        r1 = np.zeros(total_vars); r1[y_col] = 1.0; r1[i] = -1.0
        rows.append(r1); lbs.append(-np.inf); ubs.append(0.0)
        r2 = np.zeros(total_vars); r2[y_col] = 1.0; r2[j] = -1.0
        rows.append(r2); lbs.append(-np.inf); ubs.append(0.0)
        r3 = np.zeros(total_vars); r3[i] = 1.0; r3[j] = 1.0; r3[y_col] = -1.0
        rows.append(r3); lbs.append(-np.inf); ubs.append(1.0)

    A = np.vstack(rows)
    res = milp(c=c_obj, integrality=np.ones(total_vars), bounds=Bounds(0.0, 1.0), constraints=LinearConstraint(A, lbs, ubs))
    elapsed = time.perf_counter() - t0
    v_opt = np.round(res.x).astype(int)
    return v_opt[:n], v_opt[n:], -res.fun, A.shape, elapsed


def solve_branch_and_bound(r, c, K=5, lam=0.5, trace_limit=0, feature_names=None):
    t0 = time.perf_counter()
    n = len(r)
    if feature_names is None:
        feature_names = [f"X{idx}" for idx in range(n)]
    order = np.argsort(-r)
    best_Z, best_S = -np.inf, []
    stats = {"nodes_visited": 0, "nodes_pruned": 0}

    def dfs(pos, S_cur, Z_cur):
        nonlocal best_Z, best_S
        stats["nodes_visited"] += 1
        nid = stats["nodes_visited"]
        if len(S_cur) >= 1 and Z_cur > best_Z:
            best_Z, best_S = Z_cur, list(S_cur)

        rem_slots = K - len(S_cur)
        remaining_vars = order[pos : min(n, pos + rem_slots)]
        U = Z_cur + float(np.sum(r[remaining_vars]))

        if nid <= trace_limit:
            s_names = [feature_names[idx] for idx in S_cur]
            print(f"Itération {nid-1} | S={s_names} | Z={Z_cur:.4f} | U={U:.4f} | Z_best={best_Z:.4f}")

        if len(S_cur) == K or pos == n:
            return
        if U <= best_Z + 1e-12:
            stats["nodes_pruned"] += 1
            if nid <= trace_limit + 2:
                print(f"  -> ÉLAGAGE au nœud {nid-1} : U ({U:.4f}) <= Z_best ({best_Z:.4f})")
            return

        j = int(order[pos])
        delta_red = sum(c[j, i] for i in S_cur)
        S_cur.append(j)
        dfs(pos + 1, S_cur, Z_cur + r[j] - lam * delta_red)
        S_cur.pop()
        dfs(pos + 1, S_cur, Z_cur)

    dfs(0, [], 0.0)
    elapsed = time.perf_counter() - t0
    x_bb = np.zeros(n, dtype=int); x_bb[best_S] = 1
    return x_bb, best_Z, stats, elapsed


def knn_accuracy(X_tr, y_tr, X_te, y_te, cols, k=5):
    dists = cdist(X_te[:, cols], X_tr[:, cols], metric="euclidean")
    nn_idx = np.argpartition(dists, kth=k, axis=1)[:, :k]
    preds = (y_tr[nn_idx].sum(axis=1) >= (k / 2.0)).astype(int)
    return float(np.mean(preds == y_te))


if __name__ == "__main__":
    LOCAL_PATH = "/working_dir/c_b872baa3d1c770bd/user_uploaded_files/ttl=63d/user_uploaded/framingham_heart_study.csv"
    DATA_PATH = LOCAL_PATH if os.path.exists(LOCAL_PATH) else "framingham_heart_study.csv"
    FIGDIR = "."

    df = pd.read_csv(DATA_PATH, na_values=["NA", "?", "", " "]).dropna(subset=["TenYearCHD"]).copy()
    y = df["TenYearCHD"].astype(int).to_numpy()
    X_df = df.drop(columns=["TenYearCHD"]).apply(pd.to_numeric, errors="coerce")
    feature_names = list(X_df.columns)
    X = X_df.to_numpy(dtype=np.float64)

    n_obs, n_features = X.shape
    print(f"Matrice X : {X.shape} | Vecteur y : {y.shape} | Taux positifs : {y.mean():.3f}")
    print("Aperçu des 3 premières lignes brutes (4 premières colonnes) :")
    print(X_df.iloc[:3, :5])

    X_opt, X_hold, y_opt, y_hold = stratified_split(X, y, test_ratio=0.20, seed=42)
    print(f"D_opt (80%) : {X_opt.shape} | D_holdout (20%) : {X_hold.shape}")

    X_opt_sc, X_hold_sc, med_opt, mu_opt, sd_opt = fit_transform_split(X_opt, X_hold)
    print(f"Exemple de traduction pour 'age' : médiane={med_opt[1]:.1f}, μ={mu_opt[1]:.2f}, σ={sd_opt[1]:.2f}")
    print(f"Obs 0 brute age={X_opt[0,1]:.1f} -> z = ({X_opt[0,1]:.1f} - {mu_opt[1]:.2f}) / {sd_opt[1]:.2f} = {X_opt_sc[0,1]:.4f}")

    r = np.array([abs(np.corrcoef(X_opt_sc[:, j], y_opt)[0, 1]) for j in range(n_features)])
    r = np.nan_to_num(r, nan=0.0)
    c = np.abs(np.corrcoef(X_opt_sc, rowvar=False))
    c = np.nan_to_num(c, nan=0.0)
    np.fill_diagonal(c, 0.0)

    order_desc = np.argsort(-r)
    for rank, j in enumerate(order_desc, 1):
        print(f"Rang {rank:2d} | {feature_names[j]:16s} | r_j = {r[j]:.4f}")

    fig, ax = plt.subplots(figsize=(8.0, 5.5))
    im = ax.imshow(c, cmap="YlOrRd", vmin=0, vmax=0.85)
    ax.set_xticks(range(n_features)); ax.set_yticks(range(n_features))
    ax.set_xticklabels(feature_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(feature_names, fontsize=8)
    plt.colorbar(im, ax=ax, label="c_ij = |ρ(z_i, z_j)|")
    ax.set_title("Matrice de redondance C = (c_ij) 15×15 sur D_opt", fontweight="bold")
    plt.tight_layout()
    plt.show()

    x_plne, y_plne, Z_plne, shape_A, t_plne = solve_plne_mrmr(r, c, K=K_DEFAULT, lam=LAM_DEFAULT)
    sel_plne = [feature_names[j] for j in range(n_features) if x_plne[j] == 1]
    print(f"Matrice A : {shape_A} | Z*_PLNE = {Z_plne:.6f} | S* = {sel_plne}")

    pairs = [(i, j) for i in range(n_features) for j in range(i + 1, n_features)]
    violations = sum(1 for idx_p, (i, j) in enumerate(pairs) if y_plne[idx_p] != x_plne[i] * x_plne[j])
    print(f"Lemme 5.1 vérifié sur 105 paires : {violations} violation(s).")

    print("--- Trace des premières itérations (K=5, λ=0,5) ---")
    x_bb, Z_bb, stats_bb, t_bb = solve_branch_and_bound(r, c, K=5, lam=0.5, trace_limit=5, feature_names=feature_names)
    print(f"\nRésultat final : Z*_BB = {Z_bb:.6f} == Z*_PLNE = {Z_plne:.6f} | Nœuds = {stats_bb['nodes_visited']} | Élagués = {stats_bb['nodes_pruned']}")

    print("=== Sensibilité à K (λ = 0,50) ===")
    K_vals, Z_K, nodes_K = list(range(1, 9)), [], []
    for Kv in K_vals:
        xb, zb, st, _ = solve_branch_and_bound(r, c, K=Kv, lam=0.50, feature_names=feature_names)
        Z_K.append(zb); nodes_K.append(st["nodes_visited"])
        acc = knn_accuracy(X_opt_sc, y_opt, X_hold_sc, y_hold, np.where(xb == 1)[0])
        print(f"K={Kv} | Z*={zb:.4f} | |S*|={xb.sum()} | Nœuds={st['nodes_visited']:4d} | Hold-out={acc:.4f}")

    print("\n=== Sensibilité à λ (K = 5) ===")
    lams = [0.10, 0.25, 0.50, 0.75, 1.00, 1.50]
    Z_L, sizes_L, accs_L = [], [], []
    for lv in lams:
        xb, zb, _, _ = solve_branch_and_bound(r, c, K=5, lam=lv, feature_names=feature_names)
        cols = np.where(xb == 1)[0]
        acc = knn_accuracy(X_opt_sc, y_opt, X_hold_sc, y_hold, cols)
        Z_L.append(zb); sizes_L.append(len(cols)); accs_L.append(acc)
        print(f"λ={lv:4.2f} | Z*={zb:.4f} | |S*|={len(cols)} | Hold-out={acc:.4f} | S*={[feature_names[i] for i in cols]}")

    acc_all = knn_accuracy(X_opt_sc, y_opt, X_hold_sc, y_hold, np.arange(n_features))
    print(f"\nRéférence toutes variables (15/15) : Hold-out = {acc_all:.4f}")

    S_star_idx = [j for j in range(n_features) if x_bb[j] == 1]
    rows_interp = []
    for j in range(n_features):
        in_S = j in S_star_idx
        others = [i for i in S_star_idx if i != j]
        sum_red = sum(c[j, i] for i in others)
        pen = 0.5 * sum_red
        delta_Z = r[j] - pen
        max_partner = max(others, key=lambda i: c[j, i])
        rows_interp.append({
            "Variable": feature_names[j],
            "Décision": "RETENUE (S*)" if in_S else "ÉLIMINÉE",
            "r_j": round(float(r[j]), 4),
            "∑ c_ij": round(float(sum_red), 4),
            "λ·∑c": round(float(pen), 4),
            "ΔZ_j": round(float(delta_Z), 4),
            "Lien max dans S*": f"{feature_names[max_partner]} ({c[j, max_partner]:.3f})"
        })

    df_interp = pd.DataFrame(rows_interp).sort_values(by=["Décision", "ΔZ_j"], ascending=[False, False])
    print(df_interp.to_string(index=False))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2))
    df_plot = df_interp.sort_values(by="ΔZ_j", ascending=True)
    cols_bar = ["#1E6B52" if d == "RETENUE (S*)" else "#8B2635" for d in df_plot["Décision"]]
    ax1.barh(df_plot["Variable"], df_plot["ΔZ_j"], color=cols_bar)
    ax1.axvline(0, color="#0B1B2B", lw=1.2, ls="--")
    ax1.set_title("Gain marginal net ΔZ_j (K=5, λ=0,5)", fontweight="bold")
    ax1.set_xlabel("ΔZ_j = r_j − λ·∑ c_ij")
    ax1.grid(axis="x", ls=":", alpha=0.6)

    ax2.plot(lams, [a * 100 for a in accs_L], marker="D", lw=2.0, color="#1E6B52")
    ax2.axvline(0.50, color="#B8860B", ls="--", lw=1.3, label="λ = 0,50 (défaut)")
    ax2.set_title("Précision Hold-out (%) selon λ (K=5)", fontweight="bold")
    ax2.set_xlabel("λ"); ax2.set_ylabel("Accuracy (%)")
    ax2.legend(); ax2.grid(True, ls=":", alpha=0.6)
    plt.tight_layout()
    plt.show()

    RES = {}
    stab_rows = []
    freq = Counter()
    for s in range(20):
        Xo_, Xh_, yo_, yh_ = stratified_split(X, y, test_ratio=0.20, seed=s)
        Xo_sc_, _, _, _, _ = fit_transform_split(Xo_, Xh_)
        r_s = np.nan_to_num(np.array([abs(np.corrcoef(Xo_sc_[:, j], yo_)[0, 1]) for j in range(n_features)]), nan=0.0)
        c_s = np.nan_to_num(np.abs(np.corrcoef(Xo_sc_, rowvar=False)), nan=0.0)
        np.fill_diagonal(c_s, 0.0)
        xs, _, Zs, _, _ = solve_plne_mrmr(r_s, c_s, K=K_DEFAULT, lam=LAM_DEFAULT)
        S_s = tuple(feature_names[j] for j in range(n_features) if xs[j] == 1)
        freq.update(S_s)
        stab_rows.append((s, float(Zs), S_s))
    print(f"{'seed':>4} | {'Z*':>9} | sous-ensemble S*")
    for s_, Z_, S_ in stab_rows:
        print(f"{s_:>4} | {Z_:9.6f} | {', '.join(S_)}")
    cnt = Counter(S_ for _, _, S_ in stab_rows)
    top_sub, top_n = cnt.most_common(1)[0]
    print(f"\nSous-ensembles distincts : {len(cnt)} | le plus fréquent ({', '.join(top_sub)}) : {top_n}/20 partitions")
    print("\nFréquence de sélection par variable :")
    for f_, n_ in freq.most_common():
        print(f"  {f_:16s} {n_:2d}/20")

    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    names_f = [f_ for f_, _ in freq.most_common()]
    vals_f = [freq[f_] / 20 for f_ in names_f]
    ax.barh(names_f, vals_f, color=["#1F6B52" if v >= 0.5 else "#9CA3AF" for v in vals_f])
    ax.invert_yaxis(); ax.set_xlim(0, 1.05)
    ax.axvline(0.5, color="#8B1E2D", ls=":", lw=1)
    ax.set_xlabel("fréquence de sélection (20 partitions)")
    ax.set_title("Stabilité de la solution exacte (vert : ≥ 50 %)", fontweight="bold")
    plt.tight_layout(); plt.savefig(os.path.join(FIGDIR, "phase_stability.png"), dpi=170, facecolor="white")

    RES["stability"] = dict(rows=[(s_, Z_, list(S_)) for s_, Z_, S_ in stab_rows],
                            freq={f_: n_ for f_, n_ in freq.items()}, top_subset=list(top_sub),
                            top_n=top_n, n_distinct=len(cnt))
