import importlib.util
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.exact_solver import (
    fit_transform_split,
    knn_accuracy,
    solve_branch_and_bound,
    solve_plne_mrmr,
    stratified_split,
)


def _load_kmeans_module():
    km_path = ROOT_DIR / "src" / "k-means" / "k-means.py"
    spec = importlib.util.spec_from_file_location("src_kmeans", str(km_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


kmeans_mod = _load_kmeans_module()

st.set_page_config(
    page_title="FS Metaheuristics & Exact Platform",
    page_icon="📊",
    layout="wide",
)

st.title("Plateforme de Sélection de Caractéristiques")
st.caption("Catégorisation automatique (K-Means) · Phase exacte (PLNE mRMR & Branch & Bound) · Sensibilité & Stabilité")


def _list_local_csvs():
    data_dir = ROOT_DIR / "data"
    csvs = list(ROOT_DIR.glob("*.csv"))
    if data_dir.exists():
        csvs.extend(data_dir.rglob("*.csv"))
    return sorted({str(p) for p in csvs})


def _safe_stratified_split(X, y, test_ratio=0.20, seed=42):
    unique_classes = np.unique(y)
    if set(unique_classes.tolist()) == {0, 1}:
        return stratified_split(X, y, test_ratio=test_ratio, seed=seed)
    rng = np.random.default_rng(seed)
    train_parts, test_parts = [], []
    for cls in unique_classes:
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        n_test = max(1, int(round(len(idx) * test_ratio))) if len(idx) > 1 else 0
        test_parts.append(idx[:n_test])
        train_parts.append(idx[n_test:])
    test_idx = np.concatenate(test_parts)
    train_idx = np.concatenate(train_parts)
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def _encode_target_if_needed(df_raw, target_col):
    series = df_raw[target_col].dropna()
    if pd.api.types.is_numeric_dtype(series):
        uniq = sorted(series.unique().tolist())
        if set(uniq).issubset({0, 1}):
            return df_raw, None
    codes, uniques = pd.factorize(df_raw[target_col])
    df_copy = df_raw.copy()
    df_copy[target_col] = np.where(df_raw[target_col].isna(), np.nan, codes)
    mapping = {str(val): int(idx) for idx, val in enumerate(uniques)}
    return df_copy, mapping


# --- Sidebar: Dataset selection ---
st.sidebar.header("1. Jeu de données")
source_mode = st.sidebar.radio(
    "Source des données",
    ["Importer un CSV", "Fichier local", "Jeu de démonstration synthétique"],
)

raw_df = None
dataset_label = ""

if source_mode == "Importer un CSV":
    uploaded = st.sidebar.file_uploader("Choisir un fichier CSV", type=["csv"])
    if uploaded is not None:
        raw_df = pd.read_csv(uploaded, na_values=["NA", "?", "", " "])
        dataset_label = uploaded.name
elif source_mode == "Fichier local":
    local_csvs = _list_local_csvs()
    if local_csvs:
        chosen = st.sidebar.selectbox("Fichiers CSV détectés", local_csvs)
        raw_df = pd.read_csv(chosen, na_values=["NA", "?", "", " "])
        dataset_label = Path(chosen).name
    else:
        st.sidebar.info("Aucun fichier `.csv` trouvé dans le dépôt ou dans `data/`.")
else:
    rng_demo = np.random.default_rng(42)
    n_demo = 600
    x1 = rng_demo.normal(0, 1, n_demo)
    x2 = 0.85 * x1 + rng_demo.normal(0, 0.3, n_demo)
    x3 = rng_demo.normal(0, 1, n_demo)
    x4 = -0.75 * x3 + rng_demo.normal(0, 0.4, n_demo)
    x5 = rng_demo.normal(0, 1, n_demo)
    x6 = rng_demo.normal(0, 1, n_demo)
    x7 = 0.65 * x5 + rng_demo.normal(0, 0.5, n_demo)
    x8 = rng_demo.normal(0, 1, n_demo)
    logits = 1.4 * x1 - 1.1 * x3 + 0.8 * x5 + rng_demo.normal(0, 0.6, n_demo)
    y_demo = (logits > np.median(logits)).astype(int)
    raw_df = pd.DataFrame({
        "var_A1": x1, "var_A2": x2,
        "var_B1": x3, "var_B2": x4,
        "var_C1": x5, "var_C2": x7,
        "var_D1": x6, "var_D2": x8,
        "target": y_demo,
    })
    dataset_label = "demo_synthetique.csv"

if raw_df is None:
    st.info("Sélectionnez ou importez un fichier CSV dans la barre latérale pour démarrer l'analyse.")
    st.stop()

all_cols = list(raw_df.columns)
default_target_idx = len(all_cols) - 1
for candidate in ["TenYearCHD", "Biopsy", "target", "y", "label", "class"]:
    if candidate in all_cols:
        default_target_idx = all_cols.index(candidate)
        break

target_col = st.sidebar.selectbox("Colonne cible (y)", all_cols, index=default_target_idx)
drop_candidates = [c for c in all_cols if c != target_col]
drop_cols = st.sidebar.multiselect("Colonnes à exclure manuellement", drop_candidates)

st.sidebar.header("2. Paramètres")
test_ratio = st.sidebar.slider("Ratio Hold-out", 0.10, 0.40, 0.20, 0.05)
seed = st.sidebar.number_input("Graine aléatoire (seed)", min_value=0, max_value=9999, value=42, step=1)

# Prepare CSV via k-means.load_xy so preprocessing matches the module strictly
df_encoded, target_mapping = _encode_target_if_needed(raw_df, target_col)
with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, encoding="utf-8") as tmp:
    df_encoded.to_csv(tmp.name, index=False)
    tmp_path = tmp.name

try:
    X_df, y, excl = kmeans_mod.load_xy(tmp_path, target_col, drop=tuple(drop_cols))
finally:
    if os.path.exists(tmp_path):
        os.remove(tmp_path)

if X_df.shape[1] < 2:
    st.error("Il faut au moins 2 variables explicatives numériques après nettoyage pour exécuter l'analyse.")
    st.stop()

feature_names = list(X_df.columns)
X = X_df.to_numpy(dtype=np.float64)
n_obs, n_features = X.shape

X_opt, X_hold, y_opt, y_hold = _safe_stratified_split(X, y, test_ratio=test_ratio, seed=int(seed))
X_opt_sc, X_hold_sc, med_opt, mu_opt, sd_opt = fit_transform_split(X_opt, X_hold)

r = np.array([abs(np.corrcoef(X_opt_sc[:, j], y_opt)[0, 1]) for j in range(n_features)])
r = np.nan_to_num(r, nan=0.0)
c = np.abs(np.corrcoef(X_opt_sc, rowvar=False))
c = np.nan_to_num(c, nan=0.0)
np.fill_diagonal(c, 0.0)

max_k_clusters = min(8, n_features - 1)
ks_range = range(2, max_k_clusters + 1) if max_k_clusters >= 2 else range(2, 3)
scan_df = kmeans_mod.kmeans_scan(c, ks=ks_range) if max_k_clusters >= 2 else pd.DataFrame(
    [{"k": 1, "silhouette": 0.0, "inertie": 0.0}]
)
best_k_auto = int(scan_df.loc[scan_df["silhouette"].idxmax(), "k"])

st.sidebar.header("3. K-Means & Phase Exacte")
k_clusters = st.sidebar.slider(
    "Nombre de catégories K-Means (k)",
    min_value=1 if max_k_clusters < 2 else 2,
    max_value=max(2, max_k_clusters),
    value=best_k_auto,
    step=1,
)
K_sel = st.sidebar.slider("Cardinalité max S* (K)", 1, n_features, min(5, n_features), 1)
lam_val = st.sidebar.slider("Pénalité de redondance (λ)", 0.0, 2.0, 0.50, 0.05)

# Run K-means clustering
km = KMeans(n_clusters=k_clusters, n_init=20, random_state=42).fit(c)
labels = km.labels_
cats = []
for b in np.unique(labels):
    idx = np.where(labels == b)[0]
    rep = idx[np.argmax(r[idx])]
    cats.append(
        dict(
            id=int(b),
            members=[feature_names[i] for i in idx],
            representative=feature_names[rep],
            r_rep=float(r[rep]),
            size=len(idx),
        )
    )
cats.sort(key=lambda d: (-d["size"], -d["r_rep"]))

# Run Exact Solvers
x_plne, y_plne, Z_plne, shape_A, t_plne = solve_plne_mrmr(r, c, K=K_sel, lam=lam_val)
S_plne = [feature_names[j] for j in range(n_features) if x_plne[j] == 1]

run_bb = n_features <= 25
if run_bb:
    x_bb, Z_bb, stats_bb, t_bb = solve_branch_and_bound(
        r, c, K=K_sel, lam=lam_val, trace_limit=0, feature_names=feature_names
    )
    S_bb = [feature_names[j] for j in range(n_features) if x_bb[j] == 1]
else:
    x_bb, Z_bb, stats_bb, t_bb, S_bb = x_plne, Z_plne, None, None, S_plne

tab_data, tab_kmeans, tab_exact, tab_sens, tab_meta = st.tabs([
    "Données & Prétraitement",
    "Catégorisation K-Means",
    "Phase Exacte (PLNE & B&B)",
    "Sensibilité & Stabilité",
    "Métaheuristiques",
])

with tab_data:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jeu de données", dataset_label)
    c2.metric("Observations", f"{n_obs}")
    c3.metric("Variables retenues", f"{n_features}")
    c4.metric("D_opt / D_holdout", f"{len(X_opt)} / {len(X_hold)}")

    if target_mapping:
        st.info(f"Encodage automatique de la cible `{target_col}` : {target_mapping}")

    excl_non_empty = {k: v for k, v in excl.items() if v}
    if excl_non_empty:
        st.warning(f"Variables exclues automatiquement : {excl_non_empty}")
    else:
        st.success("Aucune variable exclue lors du nettoyage automatique.")

    col_left, col_right = st.columns([1, 1.3])
    with col_left:
        st.subheader("Pertinence individuelle r_j = |ρ(z_j, y)|")
        df_r = pd.DataFrame({
            "Variable": feature_names,
            "r_j": np.round(r, 4),
        }).sort_values("r_j", ascending=False)
        st.dataframe(df_r, use_container_width=True, hide_index=True)

    with col_right:
        st.subheader("Matrice de redondance C = (c_ij)")
        fig_c = px.imshow(
            c,
            x=feature_names,
            y=feature_names,
            color_continuous_scale="YlOrRd",
            zmin=0,
            zmax=max(0.85, float(c.max()) if c.size else 0.85),
            labels=dict(color="|ρ(z_i, z_j)|"),
        )
        fig_c.update_layout(height=480, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_c, use_container_width=True)

with tab_kmeans:
    st.subheader("Sélection automatique du nombre de catégories k")
    col_scan1, col_scan2 = st.columns([1, 1.5])
    with col_scan1:
        st.dataframe(scan_df.round(4), use_container_width=True, hide_index=True)
        st.caption(f"k recommandé automatiquement (silhouette max) : **{best_k_auto}**")
    with col_scan2:
        fig_sil = go.Figure()
        fig_sil.add_trace(go.Scatter(x=scan_df["k"], y=scan_df["silhouette"], mode="lines+markers", name="Silhouette"))
        fig_sil.add_vline(x=k_clusters, line_dash="dot", line_color="#8B1E2D")
        fig_sil.update_layout(
            xaxis_title="Nombre de catégories k",
            yaxis_title="Score de silhouette",
            height=300,
            margin=dict(l=10, r=10, t=20, b=10),
        )
        st.plotly_chart(fig_sil, use_container_width=True)

    st.subheader(f"Catégories K-Means (k = {k_clusters}) et couverture par S*")
    cat_rows = []
    for idx_c, cat in enumerate(cats, 1):
        inside = [m for m in cat["members"] if m in S_plne]
        cat_rows.append({
            "Catégorie": f"C{idx_c}",
            "Taille": cat["size"],
            "Représentant": cat["representative"],
            "r_rep": round(cat["r_rep"], 4),
            "Variables membres": ", ".join(cat["members"]),
            "Retenues dans S*": ", ".join(inside) if inside else "aucune",
        })
    st.dataframe(pd.DataFrame(cat_rows), use_container_width=True, hide_index=True)

    order = np.concatenate([[feature_names.index(m) for m in cat["members"]] for cat in cats])
    names_o = [feature_names[i] for i in order]
    fig_reord = px.imshow(
        c[np.ix_(order, order)],
        x=names_o,
        y=names_o,
        color_continuous_scale="YlOrRd",
        zmin=0,
        zmax=max(0.85, float(c.max()) if c.size else 0.85),
        title="Matrice C réordonnée par catégorie K-Means",
    )
    pos_b = 0
    for cat in cats[:-1]:
        pos_b += cat["size"]
        fig_reord.add_hline(y=pos_b - 0.5, line_color="#0B1F33", line_width=2)
        fig_reord.add_vline(x=pos_b - 0.5, line_color="#0B1F33", line_width=2)
    fig_reord.update_layout(height=540, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig_reord, use_container_width=True)

with tab_exact:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Z*_PLNE", f"{Z_plne:.6f}")
    m2.metric("Temps PLNE", f"{t_plne * 1000:.2f} ms")
    m3.metric("|S*| retenues", f"{len(S_plne)} / {n_features}")
    if run_bb and stats_bb is not None:
        m4.metric("Nœuds B&B (visités / élagués)", f"{stats_bb['nodes_visited']} / {stats_bb['nodes_pruned']}")
    else:
        m4.metric("Branch & Bound", "Désactivé (n > 25)")

    st.success(f"**Sous-ensemble optimal S*** : `{', '.join(S_plne)}`")
    if run_bb:
        st.caption(f"Vérification Branch & Bound : Z*_BB = {Z_bb:.6f} (temps : {t_bb * 1000:.2f} ms) · Matrice A PLNE : {shape_A}")

    S_star_idx = [j for j in range(n_features) if x_plne[j] == 1]
    rows_interp = []
    for j in range(n_features):
        in_S = j in S_star_idx
        others = [i for i in S_star_idx if i != j]
        sum_red = sum(c[j, i] for i in others)
        pen = lam_val * sum_red
        delta_Z = r[j] - pen
        if others:
            max_partner = max(others, key=lambda i: c[j, i])
            partner_str = f"{feature_names[max_partner]} ({c[j, max_partner]:.3f})"
        else:
            partner_str = "—"
        rows_interp.append({
            "Variable": feature_names[j],
            "Décision": "RETENUE (S*)" if in_S else "ÉLIMINÉE",
            "r_j": round(float(r[j]), 4),
            "∑ c_ij": round(float(sum_red), 4),
            "λ·∑c": round(float(pen), 4),
            "ΔZ_j": round(float(delta_Z), 4),
            "Lien max dans S*": partner_str,
        })
    df_interp = pd.DataFrame(rows_interp).sort_values(by=["Décision", "ΔZ_j"], ascending=[False, False])

    col_i1, col_i2 = st.columns([1.2, 1])
    with col_i1:
        st.dataframe(df_interp, use_container_width=True, hide_index=True)
    with col_i2:
        df_plot = df_interp.sort_values(by="ΔZ_j", ascending=True)
        fig_dz = px.bar(
            df_plot,
            x="ΔZ_j",
            y="Variable",
            color="Décision",
            orientation="h",
            color_discrete_map={"RETENUE (S*)": "#1E6B52", "ÉLIMINÉE": "#8B2635"},
            title=f"Gain marginal net ΔZ_j (K={K_sel}, λ={lam_val:.2f})",
        )
        fig_dz.add_vline(x=0, line_dash="dash", line_color="#0B1B2B")
        fig_dz.update_layout(height=420, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_dz, use_container_width=True)

with tab_sens:
    k_knn = min(5, max(1, len(X_opt_sc)))
    col_s1, col_s2 = st.columns(2)

    with col_s1:
        st.subheader(f"Sensibilité à K (λ = {lam_val:.2f})")
        k_vals = list(range(1, min(9, n_features) + 1))
        rows_k = []
        for Kv in k_vals:
            if run_bb:
                xb, zb, st_k, _ = solve_branch_and_bound(r, c, K=Kv, lam=lam_val, feature_names=feature_names)
                nodes_v = st_k["nodes_visited"]
            else:
                xb, _, zb, _, _ = solve_plne_mrmr(r, c, K=Kv, lam=lam_val)
                nodes_v = None
            cols_idx = np.where(xb == 1)[0]
            acc = knn_accuracy(X_opt_sc, y_opt, X_hold_sc, y_hold, cols_idx, k=k_knn)
            rows_k.append({"K": Kv, "Z*": round(float(zb), 4), "|S*|": int(xb.sum()), "Nœuds": nodes_v, "Hold-out": round(acc, 4)})
        df_k = pd.DataFrame(rows_k)
        st.dataframe(df_k, use_container_width=True, hide_index=True)

    with col_s2:
        st.subheader(f"Sensibilité à λ (K = {K_sel})")
        lams = [0.10, 0.25, 0.50, 0.75, 1.00, 1.50]
        rows_l = []
        for lv in lams:
            xb, _, zb, _, _ = solve_plne_mrmr(r, c, K=K_sel, lam=lv)
            cols_idx = np.where(xb == 1)[0]
            acc = knn_accuracy(X_opt_sc, y_opt, X_hold_sc, y_hold, cols_idx, k=k_knn)
            rows_l.append({
                "λ": lv,
                "Z*": round(float(zb), 4),
                "|S*|": len(cols_idx),
                "Hold-out (%)": round(acc * 100, 2),
                "S*": ", ".join(feature_names[i] for i in cols_idx),
            })
        df_l = pd.DataFrame(rows_l)
        st.dataframe(df_l, use_container_width=True, hide_index=True)

    n_seeds = st.slider("Nombre de partitions pour l'étude de stabilité", 5, 30, 20, 5)
    if st.button("Lancer l'analyse de stabilité"):
        freq = Counter()
        stab_rows = []
        for s in range(n_seeds):
            Xo_, Xh_, yo_, _ = _safe_stratified_split(X, y, test_ratio=test_ratio, seed=s)
            Xo_sc_, _, _, _, _ = fit_transform_split(Xo_, Xh_)
            r_s = np.nan_to_num(np.array([abs(np.corrcoef(Xo_sc_[:, j], yo_)[0, 1]) for j in range(n_features)]), nan=0.0)
            c_s = np.nan_to_num(np.abs(np.corrcoef(Xo_sc_, rowvar=False)), nan=0.0)
            np.fill_diagonal(c_s, 0.0)
            xs, _, Zs, _, _ = solve_plne_mrmr(r_s, c_s, K=K_sel, lam=lam_val)
            S_s = tuple(feature_names[j] for j in range(n_features) if xs[j] == 1)
            freq.update(S_s)
            stab_rows.append({"seed": s, "Z*": round(float(Zs), 6), "S*": ", ".join(S_s)})

        cnt = Counter(row["S*"] for row in stab_rows)
        top_sub, top_n = cnt.most_common(1)[0]
        st.info(f"Sous-ensembles distincts : **{len(cnt)}** | Plus fréquent ({top_sub}) : **{top_n}/{n_seeds}**")

        col_st1, col_st2 = st.columns([1, 1])
        with col_st1:
            st.dataframe(pd.DataFrame(stab_rows), use_container_width=True, hide_index=True)
        with col_st2:
            df_freq = pd.DataFrame([
                {"Variable": f_, "Fréquence": n_ / n_seeds, "Compte": f"{n_}/{n_seeds}"}
                for f_, n_ in freq.most_common()
            ])
            fig_st = px.bar(
                df_freq,
                x="Fréquence",
                y="Variable",
                orientation="h",
                text="Compte",
                title=f"Fréquence de sélection sur {n_seeds} partitions",
            )
            fig_st.add_vline(x=0.5, line_dash="dot", line_color="#8B1E2D")
            fig_st.update_layout(yaxis=dict(autorange="reversed"), xaxis_range=[0, 1.08], height=400)
            st.plotly_chart(fig_st, use_container_width=True)

with tab_meta:
    st.subheader("État des modules métaheuristiques (`src/meta/`)")
    meta_status = []
    for mod_name, label in [("tabu", "Recherche Tabou"), ("sa", "Recuit Simulé"), ("vns", "VNS"), ("ga", "Algorithme Génétique")]:
        try:
            mod = importlib.import_module(f"src.meta.{mod_name}")
            has_solve = callable(getattr(mod, "solve", None))
            meta_status.append({"Algorithme": label, "Module": f"src/meta/{mod_name}.py", "Statut": "Prêt (`solve` disponible)" if has_solve else "En attente d'implémentation"})
        except Exception as exc:
            meta_status.append({"Algorithme": label, "Module": f"src/meta/{mod_name}.py", "Statut": f"Erreur d'import : {exc}"})
    st.dataframe(pd.DataFrame(meta_status), use_container_width=True, hide_index=True)
