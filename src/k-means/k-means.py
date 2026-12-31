import os, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import networkx as nx
from scipy.optimize import milp, LinearConstraint, Bounds
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

plt.rcParams["figure.dpi"] = 120
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
NAVY, GOLD, RED, GREEN, GREY = "#0B1F33", "#B8860B", "#8B1E2D", "#1F6B52", "#6B7280"
PALETTE = [NAVY, GOLD, GREEN, RED, "#4B6CB7", "#A0522D", "#6A5ACD", "#2E8B57"]

MIN_MINORITY = 10        # variable discrète : valeur minoritaire < 10 obs. -> exclue
K_CLUSTERS = 4           # nombre de catégories K-means (choisi à l'étape 4)
K_DEFAULT, LAM_DEFAULT = 5, 0.5


def load_xy(path, target, drop=()):
    df = pd.read_csv(path, na_values=["NA", "?", "", " "]).dropna(subset=[target]).copy()
    y = df[target].astype(int).to_numpy()
    X_df = df.drop(columns=[target] + [c for c in drop if c in df.columns])
    X_df = X_df.apply(pd.to_numeric, errors="coerce")
    excl = {}
    excl["manquantes > 50 %"] = list(X_df.columns[X_df.isna().mean() > 0.5])
    X_df = X_df.loc[:, X_df.isna().mean() <= 0.5]
    excl["constantes"] = list(X_df.columns[X_df.nunique(dropna=True) <= 1])
    X_df = X_df.loc[:, X_df.nunique(dropna=True) > 1]
    excl["quasi-constantes"] = [c for c in X_df.columns
                                if X_df[c].nunique() <= 10 and X_df[c].value_counts().min() < MIN_MINORITY]
    X_df = X_df.drop(columns=excl["quasi-constantes"])
    return X_df, y, excl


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


def kmeans_scan(C, ks=range(2, 9)):
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=20, random_state=42).fit(C)
        rows.append((k, silhouette_score(C, km.labels_), km.inertia_))
    return pd.DataFrame(rows, columns=["k", "silhouette", "inertie"])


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


def analyse(path, target, drop, k):
    Xdf, yy, excl = load_xy(path, target, drop)
    names = list(Xdf.columns)
    Xa = Xdf.to_numpy(dtype=np.float64)
    Xo, Xh, yo, yh = stratified_split(Xa, yy, test_ratio=0.20, seed=42)
    Xo_sc, _, _, _, _ = fit_transform_split(Xo, Xh)
    rr = np.nan_to_num(np.array([abs(np.corrcoef(Xo_sc[:, j], yo)[0, 1]) for j in range(len(names))]), nan=0.0)
    cc = np.nan_to_num(np.abs(np.corrcoef(Xo_sc, rowvar=False)), nan=0.0)
    np.fill_diagonal(cc, 0.0)
    sc = kmeans_scan(cc, ks=range(2, min(9, len(names))))
    lab = KMeans(n_clusters=k, n_init=20, random_state=42).fit(cc).labels_
    cs = []
    for b in np.unique(lab):
        idx = np.where(lab == b)[0]
        rep = idx[np.argmax(rr[idx])]
        cs.append(dict(members=[names[i] for i in idx], representative=names[rep], r_rep=float(rr[rep]), size=len(idx)))
    cs.sort(key=lambda d: (-d["size"], -d["r_rep"]))
    xs, _, Zs, _, _ = solve_plne_mrmr(rr, cc, K=max(3, round(len(names) / 3)), lam=LAM_DEFAULT)
    S_ = [names[j] for j in range(len(names)) if xs[j] == 1]
    print(f"--- {os.path.basename(path)} : {Xa.shape[1]} variables utilisées, exclues : "
          f"{ {kk: vv for kk, vv in excl.items() if vv} or 'aucune'}")
    print(f"silhouette(k = {k}) = {sc.loc[sc.k == k, 'silhouette'].iloc[0]:.3f} | Z*_PLNE = {Zs:.6f} | S* = {S_}")
    for n_, cat in enumerate(cs, 1):
        inside = [m for m in cat["members"] if m in S_]
        print(f"  C{n_} (taille {cat['size']}) : {', '.join(cat['members'])}")
        print(f"       représentant : {cat['representative']} | dans S* : {', '.join(inside) if inside else 'aucune'}")
    return dict(names=names, cats=cs, Z=float(Zs), S=S_, scan=sc.to_dict("records"), C=cc, r=rr, labels=lab)


if __name__ == "__main__":
    FR_CANDIDATES = ["framingham_heart_study.csv", "/mnt/user-data/uploads/framingham_heart_study.csv"]
    CV_CANDIDATES = ["kag_risk_factors_cervical_cancer.csv", "/mnt/user-data/uploads/kag_risk_factors_cervical_cancer.csv"]
    FR_PATH = next(p for p in FR_CANDIDATES if os.path.exists(p))
    CV_PATH = next(p for p in CV_CANDIDATES if os.path.exists(p))

    X_df, y, excl_fr = load_xy(FR_PATH, "TenYearCHD")
    feature_names = list(X_df.columns)
    X = X_df.to_numpy(dtype=np.float64)
    n_obs, n_features = X.shape
    print(f"Framingham : {X.shape} | taux positifs = {y.mean():.3f}")
    print("Exclues :", {k: v for k, v in excl_fr.items() if v} or "aucune")

    X_opt, X_hold, y_opt, y_hold = stratified_split(X, y, test_ratio=0.20, seed=42)
    print(f"D_opt (80%) : {X_opt.shape} | D_holdout (20%) : {X_hold.shape}")
    print(f"D_opt : {X_opt.shape} | D_holdout : {X_hold.shape}")

    X_opt_sc, X_hold_sc, med_opt, mu_opt, sd_opt = fit_transform_split(X_opt, X_hold)
    print(f"Exemple de traduction pour 'age' : médiane={med_opt[1]:.1f}, μ={mu_opt[1]:.2f}, σ={sd_opt[1]:.2f}")
    print(f"Obs 0 brute age={X_opt[0,1]:.1f} -> z = ({X_opt[0,1]:.1f} - {mu_opt[1]:.2f}) / {sd_opt[1]:.2f} = {X_opt_sc[0,1]:.4f}")

    r = np.array([abs(np.corrcoef(X_opt_sc[:, j], y_opt)[0, 1]) for j in range(n_features)])
    r = np.nan_to_num(r, nan=0.0)
    c = np.abs(np.corrcoef(X_opt_sc, rowvar=False))
    c = np.nan_to_num(c, nan=0.0)
    np.fill_diagonal(c, 0.0)
    for rank, j in enumerate(np.argsort(-r), 1):
        print(f"Rang {rank:2d} | {feature_names[j]:16s} | r_j = {r[j]:.4f}")

    scan = kmeans_scan(c)
    print(scan.round(4).to_string(index=False))
    print(f"\nSilhouette maximale : k = {int(scan.loc[scan.silhouette.idxmax(), 'k'])} (trop grossier pour l'interprétation).")
    print(f"Choix retenu : K_CLUSTERS = {K_CLUSTERS} (silhouette = {scan.loc[scan.k == K_CLUSTERS, 'silhouette'].iloc[0]:.3f}).")

    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(scan.k, scan.silhouette, marker="o", color=NAVY)
    ax.axvline(K_CLUSTERS, color=RED, ls=":", lw=1.5)
    ax.set_xlabel("nombre de catégories k"); ax.set_ylabel("silhouette")
    ax.set_title(f"Choix de k par K-means (retenu : k = {K_CLUSTERS})", fontweight="bold")
    plt.tight_layout()

    km = KMeans(n_clusters=K_CLUSTERS, n_init=20, random_state=42).fit(c)
    labels = km.labels_
    cats = []
    for b in np.unique(labels):
        idx = np.where(labels == b)[0]
        rep = idx[np.argmax(r[idx])]
        cats.append(dict(id=int(b), members=[feature_names[i] for i in idx],
                         representative=feature_names[rep], r_rep=float(r[rep]), size=len(idx)))
    cats.sort(key=lambda d: (-d["size"], -d["r_rep"]))
    for n_, cat in enumerate(cats, 1):
        print(f"C{n_} (taille {cat['size']}) : {', '.join(cat['members'])}")
        print(f"     représentant : {cat['representative']} (r = {cat['r_rep']:.4f})")

    order = np.concatenate([[feature_names.index(m) for m in cat["members"]] for cat in cats])
    fig, ax = plt.subplots(figsize=(8.2, 6.6))
    im = ax.imshow(c[np.ix_(order, order)], cmap="YlOrRd", vmin=0, vmax=0.85)
    names_o = [feature_names[i] for i in order]
    ax.set_xticks(range(n_features)); ax.set_yticks(range(n_features))
    ax.set_xticklabels(names_o, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(names_o, fontsize=8)
    plt.colorbar(im, ax=ax, label="c_ij = |ρ(z_i, z_j)|")
    bounds_, pos_ = [], 0
    for cat in cats:
        pos_ += cat["size"]
        bounds_.append(pos_ - 0.5)
    for bb in bounds_[:-1]:
        ax.axhline(bb, color=NAVY, lw=1.2); ax.axvline(bb, color=NAVY, lw=1.2)
    ax.set_title("Matrice C réordonnée par catégorie K-means (Framingham)", fontweight="bold")
    plt.tight_layout()

    # graphe circulaire : une couleur par catégorie, traits pleins si c_ij >= 0.5
    pos = {}
    for t, m in enumerate(names_o):
        a = 2 * np.pi * t / n_features + np.pi / 2
        pos[m] = (np.cos(a), np.sin(a))
    color, handles, kc_ = {}, [], 0
    for cat in cats:
        if cat["size"] > 1:
            col = PALETTE[kc_ % len(PALETTE)]; kc_ += 1
            handles.append(Patch(color=col, label=f"{cat['representative']} : {cat['size']} variables"))
        else:
            col = GREY
        for m in cat["members"]:
            color[m] = col
    fig, ax = plt.subplots(figsize=(8, 6.2))
    for a_ in range(n_features):
        for b_ in range(a_ + 1, n_features):
            w = c[feature_names.index(names_o[a_]), feature_names.index(names_o[b_])]
            if w >= 0.3:
                (x1, y1), (x2, y2) = pos[names_o[a_]], pos[names_o[b_]]
                ax.plot([x1, x2], [y1, y2], color=NAVY if w >= 0.5 else GREY,
                        lw=1.5 if w >= 0.5 else 0.6, ls="-" if w >= 0.5 else ":",
                        alpha=0.9 if w >= 0.5 else 0.5, zorder=1)
    for m in names_o:
        x, yv = pos[m]
        ax.scatter([x], [yv], s=170, color=color[m], edgecolors=NAVY, zorder=2)
        ax.text(1.13 * x, 1.13 * yv, m, ha="left" if x >= 0 else "right", va="center", fontsize=7)
    ax.set_xlim(-2.2, 2.2); ax.set_ylim(-1.45, 1.45); ax.set_aspect("equal"); ax.set_axis_off()
    ax.legend(handles=handles, loc="lower left", fontsize=7, frameon=False)
    ax.set_title("Corrélations |ρ| ≥ 0,50 (traits pleins) · couleurs = catégories K-means", fontweight="bold")
    plt.tight_layout()

    K_DEFAULT, LAM_DEFAULT = 5, 0.5
    x_plne, y_plne, Z_plne, shape_A, t_plne = solve_plne_mrmr(r, c, K=K_DEFAULT, lam=LAM_DEFAULT)
    sel_plne = [feature_names[j] for j in range(n_features) if x_plne[j] == 1]
    print(f"Matrice A : {shape_A} | Z*_PLNE = {Z_plne:.6f} | S* = {sel_plne}")
    x_plne, y_plne, Z_plne, shape_A, t_plne = solve_plne_mrmr(r, c, K=K_DEFAULT, lam=LAM_DEFAULT)
    S_star = [feature_names[j] for j in range(n_features) if x_plne[j] == 1]
    print(f"Z*_PLNE = {Z_plne:.6f} | S* = {S_star}")
    print("\nCouverture des catégories par S* :")
    cover = []
    for n_, cat in enumerate(cats, 1):
        inside = [m for m in cat["members"] if m in S_star]
        cover.append(dict(categorie=f"C{n_}", representant=cat["representative"],
                          nb_membres=cat["size"], dans_S=", ".join(inside) if inside else "aucune"))
        print(f"  C{n_} ({cat['representative']}, {cat['size']} vars) -> {', '.join(inside) if inside else 'aucune'}")
    n_cat_covered = sum(1 for d in cover if d["dans_S"] != "aucune")
    print(f"\nCatégories couvertes : {n_cat_covered}/{len(cats)} | variables de S* hors représentant : "
          f"{[m for m in S_star if m not in [c_['representative'] for c_ in cats]]}")
    RES_FR = dict(Z=float(Z_plne), S=S_star, cover=cover, n_cat_covered=n_cat_covered,
                  cats=cats, scan=scan.to_dict("records"))

    RES_CV = analyse(CV_PATH, "Biopsy",
                     ["Hinselmann", "Schiller", "Citology", "Dx:Cancer", "Dx:CIN", "Dx:HPV", "Dx"], K_CLUSTERS)

    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    ax.plot([d["k"] for d in RES_CV["scan"]],
            [d["silhouette"] for d in RES_CV["scan"]], marker="o", color=NAVY)
    ax.axvline(K_CLUSTERS, color=RED, ls=":", lw=1.5)
    ax.set_xlabel("nombre de catégories k"); ax.set_ylabel("silhouette")
    ax.set_title("Cervical Cancer : choix de k par K-means", fontweight="bold")
    plt.tight_layout()
