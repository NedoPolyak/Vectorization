import json
import os
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import linkage, cophenet, dendrogram
from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score, silhouette_score,
    davies_bouldin_score, calinski_harabasz_score,
)

OUT = Path.cwd()
names = json.loads((OUT / "model_names.json").read_text(encoding="utf-8"))
selected = json.loads((OUT / "selected_features.json").read_text(encoding="utf-8"))["selected"]
arch_selected = json.loads((OUT / "arch_features.json").read_text(encoding="utf-8"))["selected"]
auto_selected = json.loads((OUT / "auto_features.json").read_text(encoding="utf-8"))["selected"]
X_raw = np.load(OUT / "X_selected_raw.npy")
X_z = np.load(OUT / "X_selected_z.npy")
X_arch_raw = np.load(OUT / "X_arch_raw.npy")
X_arch_z = np.load(OUT / "X_arch_z.npy")
X_auto_raw = np.load(OUT / "X_auto_raw.npy")
X_auto_z = np.load(OUT / "X_auto_z.npy")


def group_of(name: str) -> str:
    if name.startswith("base"):     return "base"
    if name.startswith("audio_wm"): return "audio_wm"
    if name.startswith("cache"):    return "cache"
    if name.startswith("parallel"): return "parallel"
    return "other"


groups = [group_of(n) for n in names]


def clustering_scores(X, k_range=range(2, 8)):
    rows = []
    for k in k_range:
        if k >= X.shape[0]:
            break
        km = KMeans(n_clusters=k, n_init=50, random_state=0).fit(X)
        lab = km.labels_
        if len(set(lab)) < 2:
            continue
        rows.append({
            "k": k,
            "silhouette": silhouette_score(X, lab),
            "davies_bouldin": davies_bouldin_score(X, lab),
            "calinski_harabasz": calinski_harabasz_score(X, lab),
        })
    return pd.DataFrame(rows)


def gap_statistic(X, k_range=range(2, 7), n_boot=50, random_state=0):
    rng = np.random.default_rng(random_state)
    rows = []
    for k in k_range:
        if k >= X.shape[0]:
            break
        km = KMeans(n_clusters=k, n_init=20, random_state=0).fit(X)
        W_k = km.inertia_
        mins = X.min(axis=0)
        maxs = X.max(axis=0)
        W_kb = []
        for _ in range(n_boot):
            U = rng.uniform(mins, maxs, size=X.shape)
            km_b = KMeans(n_clusters=k, n_init=5, random_state=0).fit(U)
            W_kb.append(km_b.inertia_)
        W_kb = np.array(W_kb)
        log_W = np.log(W_k + 1e-12)
        log_Wb = np.log(W_kb + 1e-12)
        gap = log_Wb.mean() - log_W
        s = log_Wb.std(ddof=1) * np.sqrt(1 + 1.0 / n_boot)
        rows.append({"k": k, "gap": gap, "s": s, "W_k": W_k})
    return pd.DataFrame(rows)


def bootstrap_stability(X, k=4, n_boot=100, frac=0.8, random_state=0):
    rng = np.random.default_rng(random_state)
    n = X.shape[0]
    labels_full = KMeans(n_clusters=k, n_init=50, random_state=0).fit_predict(X)
    aris = []
    for _ in range(n_boot):
        idx = rng.choice(n, size=max(int(frac * n), k), replace=False)
        lab_sub = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X[idx])
        aris.append(adjusted_rand_score(labels_full[idx], lab_sub))
    return float(np.mean(aris)), float(np.std(aris))


def permanova(X, groups, n_perm=9999, random_state=0):
    rng = np.random.default_rng(random_state)
    n = X.shape[0]
    D = pdist(X)
    D2 = D ** 2
    ss_total = D2.sum() / n

    def ss_within(g):
        s = 0.0
        for gv in set(g):
            idx = [i for i in range(n) if g[i] == gv]
            if len(idx) > 1:
                sub = pdist(X[idx])
                s += (sub ** 2).sum() / len(idx)
        return s

    ss_within_obs = ss_within(groups)
    ss_between_obs = ss_total - ss_within_obs
    a = len(set(groups))
    F_obs = (ss_between_obs / (a - 1)) / (ss_within_obs / (n - a)) if ss_within_obs > 0 else np.inf
    F_perm = []
    g_arr = np.array(groups)
    for _ in range(n_perm):
        g_perm = rng.permutation(g_arr)
        ss_w = ss_within(g_perm)
        ss_b = ss_total - ss_w
        F_perm.append((ss_b / (a - 1)) / (ss_w / (n - a)) if ss_w > 0 else np.inf)
    p = (np.sum(np.array(F_perm) >= F_obs) + 1) / (n_perm + 1)
    return F_obs, p


def anova_per_feature(X_raw, groups, feature_names):
    rows = []
    for j, fname in enumerate(feature_names):
        vals = X_raw[:, j]
        group_vals = [vals[[i for i, g in enumerate(groups) if g == gv]]
                      for gv in sorted(set(groups))]
        group_vals = [v for v in group_vals if len(v) > 0]
        if len(group_vals) < 2:
            continue
        all_mean = vals.mean()
        ss_between = sum(len(v) * (v.mean() - all_mean) ** 2 for v in group_vals)
        ss_within = sum(((v - v.mean()) ** 2).sum() for v in group_vals)
        df_b = len(group_vals) - 1
        df_w = len(vals) - len(group_vals)
        F = (ss_between / df_b) / (ss_within / df_w) if ss_within > 0 and df_w > 0 else 0.0
        rows.append({"feature": fname, "F": F})
    return pd.DataFrame(rows).sort_values("F", ascending=False)


def silhouette_significance_test(X, labels, k, n_perm=999, random_state=0):
    rng = np.random.default_rng(random_state)
    n = X.shape[0]
    sil_obs = silhouette_score(X, labels)

    sil_perm = []
    for _ in range(n_perm):
        lab_perm = rng.permutation(labels)
        if len(set(lab_perm)) < 2:
            continue
        sil_perm.append(silhouette_score(X, lab_perm))
    sil_perm = np.array(sil_perm)
    p_perm = (np.sum(sil_perm >= sil_obs) + 1) / (len(sil_perm) + 1)

    sil_rand = []
    for _ in range(n_perm):
        lab_rand = rng.integers(0, k, size=n)
        if len(set(lab_rand)) < 2:
            continue
        sil_rand.append(silhouette_score(X, lab_rand))
    sil_rand = np.array(sil_rand)

    return {
        "silhouette_obs": float(sil_obs),
        "perm_mean": float(sil_perm.mean()),
        "perm_std": float(sil_perm.std()),
        "perm_p": float(p_perm),
        "random_mean": float(sil_rand.mean()),
        "random_std": float(sil_rand.std()),
        "random_p95": float(np.percentile(sil_rand, 95)),
        "obs_above_random_p95": bool(sil_obs > np.percentile(sil_rand, 95)),
    }


print("=== 1. Silhouette / DB / CH (архитектурный набор, 15) ===")
df_scores = clustering_scores(X_arch_z)
print(df_scores.to_string(index=False))
df_scores.to_csv(OUT / "clustering_scores_arch_v12.csv", index=False)

print("\n=== 2. Gap statistic (архитектурный набор) ===")
df_gap = gap_statistic(X_arch_z)
print(df_gap.to_string(index=False))
df_gap.to_csv(OUT / "gap_arch_v12.csv", index=False)

print("\n=== 3. Bootstrap stability (k=4, архитектурный) ===")
m, s = bootstrap_stability(X_arch_z)
print(f"  ARI = {m:.3f} ± {s:.3f}")

print("\n=== 4. PERMANOVA (архитектурный набор, 9999 перестановок) ===")
F_a, p_a = permanova(X_arch_z, groups)
print(f"  pseudo-F = {F_a:.3f}, p = {p_a:.4f}")

print("\n=== 5. PERMANOVA (полный набор) ===")
F_f, p_f = permanova(X_z, groups)
print(f"  pseudo-F = {F_f:.3f}, p = {p_f:.4f}")

print("\n=== 6. PERMANOVA (автоматический набор, 10) ===")
F_auto, p_auto = permanova(X_auto_z, groups)
print(f"  pseudo-F = {F_auto:.3f}, p = {p_auto:.4f}")

print("\n=== 7. Silhouette significance test (архитектурный, k=4) ===")
km_a = KMeans(n_clusters=4, n_init=50, random_state=0).fit(X_arch_z)
labels_a = km_a.labels_
sig = silhouette_significance_test(X_arch_z, labels_a, k=4)
print(f"  silhouette_obs = {sig['silhouette_obs']:.3f}")
print(f"  permutation: mean = {sig['perm_mean']:.3f}, std = {sig['perm_std']:.3f}, p = {sig['perm_p']:.4f}")
print(f"  random baseline: mean = {sig['random_mean']:.3f}, std = {sig['random_std']:.3f}, "
      f"95% = {sig['random_p95']:.3f}")
print(f"  obs_above_random_p95 = {sig['obs_above_random_p95']}")

print("\n=== 8. Silhouette significance test (автоматический, k=4) ===")
km_auto = KMeans(n_clusters=4, n_init=50, random_state=0).fit(X_auto_z)
labels_auto = km_auto.labels_
sig_auto = silhouette_significance_test(X_auto_z, labels_auto, k=4)
print(f"  silhouette_obs = {sig_auto['silhouette_obs']:.3f}")
print(f"  permutation: mean = {sig_auto['perm_mean']:.3f}, p = {sig_auto['perm_p']:.4f}")
print(f"  random baseline: mean = {sig_auto['random_mean']:.3f}, "
      f"95% = {sig_auto['random_p95']:.3f}")
print(f"  obs_above_random_p95 = {sig_auto['obs_above_random_p95']}")

print("\n=== 9. ANOVA по архитектурным (15) ===")
anova_arch = anova_per_feature(X_arch_raw, groups, arch_selected)
print(anova_arch.to_string(index=False))
anova_arch.to_csv(OUT / "anova_arch_v12.csv", index=False)

print("\n=== 10. Spearman heatmap (архитектурный) ===")
corr = pd.DataFrame(X_arch_raw, columns=arch_selected).corr(method="spearman")
plt.figure(figsize=(14, 12))
sns.heatmap(corr, cmap="coolwarm", center=0, square=True,
            cbar_kws={"shrink": 0.7}, linewidths=0.3,
            xticklabels=True, yticklabels=True, annot=True, fmt=".2f",
            annot_kws={"size": 7})
plt.title("Spearman correlation (arch features, v12)")
plt.tight_layout()
plt.savefig(OUT / "corr_spearman_arch_v12.png", dpi=150)
plt.close()
print("Сохранено: corr_spearman_arch_v12.png")

print("\n=== 11. Cophenetic correlation (архитектурный) ===")
for method in ["ward", "average", "complete"]:
    Z = linkage(X_arch_z, method=method)
    coph, _ = cophenet(Z, pdist(X_arch_z))
    print(f"  {method:8s}: {coph:.3f}")

print("\n=== 12. Кластерные профили (k=4, архитектурный) ===")
df_prof_a = pd.DataFrame(X_arch_raw, columns=arch_selected)
df_prof_a["cluster"] = labels_a
df_prof_a["model"] = names
cluster_means_a = df_prof_a.groupby("cluster")[arch_selected].mean()
print(cluster_means_a.round(3).to_string())
cluster_means_a.to_csv(OUT / "cluster_profiles_arch_v12.csv")
print("\nСостав архитектурных кластеров:")
for cl in sorted(set(labels_a)):
    members = [names[i] for i in range(len(names)) if labels_a[i] == cl]
    print(f"  cluster {cl}: {members}")

print("\n=== 13. Кластерные профили (k=4, полный) ===")
km_f = KMeans(n_clusters=4, n_init=50, random_state=0).fit(X_z)
labels_f = km_f.labels_
df_prof_f = pd.DataFrame(X_raw, columns=selected)
df_prof_f["cluster"] = labels_f
df_prof_f["model"] = names
cluster_means_f = df_prof_f.groupby("cluster")[selected].mean()
print(cluster_means_f.round(3).to_string())
cluster_means_f.to_csv(OUT / "cluster_profiles_full_v12.csv")
print("\nСостав полных кластеров:")
for cl in sorted(set(labels_f)):
    members = [names[i] for i in range(len(names)) if labels_f[i] == cl]
    print(f"  cluster {cl}: {members}")

print("\n=== 14. Кластерные профили (k=4, автоматический) ===")
df_prof_auto = pd.DataFrame(X_auto_raw, columns=auto_selected)
df_prof_auto["cluster"] = labels_auto
df_prof_auto["model"] = names
cluster_means_auto = df_prof_auto.groupby("cluster")[auto_selected].mean()
print(cluster_means_auto.round(3).to_string())
cluster_means_auto.to_csv(OUT / "cluster_profiles_auto_v12.csv")
print("\nСостав автоматических кластеров:")
for cl in sorted(set(labels_auto)):
    members = [names[i] for i in range(len(names)) if labels_auto[i] == cl]
    print(f"  cluster {cl}: {members}")

print("\n=== 15. PCA (архитектурный) ===")
pca = PCA(n_components=2, random_state=0)
Xp = pca.fit_transform(X_arch_z)
plt.figure(figsize=(11, 8))
palette = {"base": "tab:blue", "audio_wm": "tab:orange",
           "cache": "tab:green", "parallel": "tab:red", "other": "tab:gray"}
for i, name in enumerate(names):
    plt.scatter(Xp[i, 0], Xp[i, 1], s=180,
                color=palette[groups[i]], edgecolor="black", alpha=0.85)
    plt.annotate(name, (Xp[i, 0], Xp[i, 1]), fontsize=8,
                 xytext=(5, 5), textcoords="offset points")
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
plt.title("PCA (arch features, v12)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / "pca_arch_v12.png", dpi=150)
plt.close()
print("Сохранено: pca_arch_v12.png")

print("\n=== 16. Дендрограмма (архитектурный) ===")
Z = linkage(X_arch_z, method="ward")
fig, ax = plt.subplots(figsize=(12, 6))
dendrogram(Z, labels=names, ax=ax, leaf_rotation=45, leaf_font_size=9)
ax.set_title("Иерархическая кластеризация (arch features, v12)")
ax.set_ylabel("Расстояние объединения")
plt.tight_layout()
plt.savefig(OUT / "dendrogram_arch_v12.png", dpi=150)
plt.close()
print("Сохранено: dendrogram_arch_v12.png")

print("\n=== 17. Сводка ===")
summary = {
    "n_models": len(names),
    "n_features_full": len(selected),
    "n_features_arch": len(arch_selected),
    "n_features_auto": len(auto_selected),
    "clustering_arch": {
        "k_opt_silhouette": int(df_scores.loc[df_scores["silhouette"].idxmax(), "k"]),
        "silhouette_max": float(df_scores["silhouette"].max()),
        "k_opt_gap": int(df_gap.loc[df_gap["gap"].idxmax(), "k"]),
        "bootstrap_ari_k4": m,
        "bootstrap_ari_std": s,
        "permanova_pseudo_F": F_a,
        "permanova_p": p_a,
        "ari_clusters_vs_groups": float(adjusted_rand_score(groups, labels_a)),
        "silhouette_obs": sig["silhouette_obs"],
        "silhouette_perm_mean": sig["perm_mean"],
        "silhouette_perm_p": sig["perm_p"],
        "random_baseline_mean": sig["random_mean"],
        "random_baseline_p95": sig["random_p95"],
        "obs_above_random_p95": sig["obs_above_random_p95"],
    },
    "clustering_full": {
        "permanova_pseudo_F": F_f,
        "permanova_p": p_f,
        "ari_clusters_vs_groups": float(adjusted_rand_score(groups, labels_f)),
    },
    "clustering_auto": {
        "permanova_pseudo_F": F_auto,
        "permanova_p": p_auto,
        "ari_clusters_vs_groups": float(adjusted_rand_score(groups, labels_auto)),
        "silhouette_obs": sig_auto["silhouette_obs"],
        "silhouette_perm_p": sig_auto["perm_p"],
        "obs_above_random_p95": sig_auto["obs_above_random_p95"],
    },
}
with open(OUT / "summary_v12.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2))

print("\nГотово.")