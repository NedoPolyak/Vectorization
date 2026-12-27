import json
import os
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.metrics.pairwise import euclidean_distances

from pcm_vectorizer_v12 import build_vector, FEATURE_NAMES
from normalization_v12 import (
    normalize_zscore, normalize_robust, normalize_theoretical,
    describe_ranges,
)

BASE = Path.cwd() / "data" / "MediaStore_Example"
OUT = Path.cwd()
RE = BASE / "ms.resourceenvironment"
REPO = BASE / "ms.repository"

COMBOS = [
    ("base_realistic", "ms_base.system",
     "ms_base_usage_realistic.usagemodel", "ms_base.allocation"),
    ("base_all", "ms_base.system",
     "ms_base_usage_all.usagemodel", "ms_base.allocation"),
    ("audio_wm_realistic", "ms_audio_wm.system",
     "ms_audio_wm_usage_realistic.usagemodel", "ms_audio_wm.allocation"),
    ("audio_wm_all", "ms_audio_wm.system",
     "ms_audio_wm_usage_all.usagemodel", "ms_audio_wm.allocation"),
    ("audio_wm_distr", "ms_audio_wm.system",
     "ms_audio_wm_usage_realistic.usagemodel", "ms_audio_wm_distr.allocation"),
    ("audio_wm_replicas_distr", "ms_audio_wm_replicas.system",
     "ms_audio_wm_replicas_usage_realistic.usagemodel",
     "ms_audio_wm_distr_replicas.allocation"),
    ("cache_realistic", "ms_cache.system",
     "ms_cache_usage_realistic.usagemodel", "ms_cache.allocation"),
    ("cache_all", "ms_cache.system",
     "ms_cache_usage_all.usagemodel", "ms_cache.allocation"),
    ("parallel_replicas_distr", "ms_parallel_audio_wm_replicas.system",
     "ms_parallel_audio_wm_replicas_usage_realistic.usagemodel",
     "ms_parallel_audio_wm_distr_replicas.allocation"),
    ("base_distr_reenc", "ms_base.system",
     "ms_base_usage_realistic.usagemodel", "ms_distr_reenc.allocation"),
]

MANUAL_SELECTION = [
    "lambda_total",
    "expected_entry_calls",
    "n_closed_zero_think",
    "population_total",
    "n_components",
    "n_connectors",
    "avg_path_length",
    "clustering_coefficient",
    "n_hubs",
    "server_load_balance",
    "allocation_gini",
    "remote_call_ratio",
    "n_used_servers",
    "n_seff_reachable",
    "control_flow_complexity",
    "n_branch_transitions",
    "n_probabilistic_branches",
    "n_resource_demands",
    "total_cpu_demand",
    "cpu_pressure",
]

ARCH_SELECTION = [
    "n_components",
    "n_connectors",
    "avg_path_length",
    "clustering_coefficient",
    "n_hubs",
    "n_seff_reachable",
    "control_flow_complexity",
    "n_branch_transitions",
    "n_probabilistic_branches",
    "n_resource_demands",
    "total_cpu_demand",
    "allocation_gini",
    "remote_call_ratio",
    "n_used_servers",
    "server_load_balance",
]


def group_of(name: str) -> str:
    if name.startswith("base"):     return "base"
    if name.startswith("audio_wm"): return "audio_wm"
    if name.startswith("cache"):    return "cache"
    if name.startswith("parallel"): return "parallel"
    return "other"


def anova_F(X_raw, groups):
    rows = []
    for j in range(X_raw.shape[1]):
        vals = X_raw[:, j]
        group_vals = [vals[[i for i, g in enumerate(groups) if g == gv]]
                      for gv in sorted(set(groups))]
        group_vals = [v for v in group_vals if len(v) > 0]
        if len(group_vals) < 2:
            rows.append(0.0)
            continue
        all_mean = vals.mean()
        ss_between = sum(len(v) * (v.mean() - all_mean) ** 2 for v in group_vals)
        ss_within = sum(((v - v.mean()) ** 2).sum() for v in group_vals)
        df_b = len(group_vals) - 1
        df_w = len(vals) - len(group_vals)
        F = (ss_between / df_b) / (ss_within / df_w) if ss_within > 0 and df_w > 0 else 0.0
        rows.append(F)
    return np.array(rows)


def greedy_select(X_raw, kept_names, F_vals, top_k=10, corr_thresh=0.9):
    order = np.argsort(-F_vals)
    selected, selected_idx = [], []
    for idx in order:
        if len(selected) >= top_k:
            break
        if F_vals[idx] <= 0:
            continue
        collinear = False
        for s_idx in selected_idx:
            r = pd.Series(X_raw[:, idx]).corr(pd.Series(X_raw[:, s_idx]), method="spearman")
            if abs(r) > corr_thresh:
                collinear = True
                break
        if not collinear:
            selected.append(kept_names[idx])
            selected_idx.append(int(idx))
    return selected, selected_idx


def main():
    assert len(FEATURE_NAMES) == 56

    print("=== Схема нормализации (v12) ===")
    print(describe_ranges())
    print()

    X, names, raw_all = [], [], {}
    for name, sys_f, um_f, al_f in COMBOS:
        sys_p, um_p, al_p = BASE / sys_f, BASE / um_f, BASE / al_f
        missing = [p.name for p in (sys_p, um_p, al_p) if not p.exists()]
        if missing:
            print(f"[SKIP] {name}: нет файлов {missing}")
            continue
        try:
            vec, raw = build_vector(RE, sys_p, um_p, al_p, REPO)
        except Exception as e:
            import traceback
            print(f"[ERR ] {name}: {e}")
            traceback.print_exc()
            continue
        X.append(vec)
        names.append(name)
        raw_all[name] = raw
        print(
            f"[OK  ] {name:28s} "
            f"lam={raw['lambda_total']:.2e} | "
            f"entry={raw['expected_entry_calls']:.1f} | "
            f"zero_think={raw['n_closed_zero_think']:.0f} | "
            f"pop={raw['population_total']:.0f} | "
            f"seff={raw['n_seff_reachable']:.0f} | "
            f"cpu_p={raw['cpu_pressure']:.4g} | "
            f"gini={raw['allocation_gini']:.2f}"
        )

    if not X:
        print("\nНи одной модели не обработано.")
        return

    X = np.array(X)
    print(f"\nМатрица X: {X.shape}")
    print(f"Признаков: {X.shape[1]}")

    X_z = normalize_zscore(X)
    X_r = normalize_robust(X)
    X_t = normalize_theoretical(X)

    np.save(OUT / "X.npy", X)
    np.save(OUT / "X_zscore.npy", X_z)
    np.save(OUT / "X_robust.npy", X_r)
    np.save(OUT / "X_theor.npy", X_t)

    with open(OUT / "model_names.json", "w", encoding="utf-8") as f:
        json.dump(names, f, ensure_ascii=False, indent=2)
    with open(OUT / "X_raw.json", "w", encoding="utf-8") as f:
        json.dump(raw_all, f, ensure_ascii=False, indent=2, default=str)
    with open(OUT / "feature_names.json", "w", encoding="utf-8") as f:
        json.dump(FEATURE_NAMES, f, ensure_ascii=False, indent=2)

    const_idx = np.where(X.std(axis=0) == 0)[0].tolist()
    print(f"\nКонстантные признаки: {const_idx}")
    for i in const_idx:
        print(f"  [{i}] {FEATURE_NAMES[i]}")

    print("\n=== Диагностика коллизий ===")
    for label, Xn in [("zscore", X_z), ("robust", X_r), ("theor", X_t)]:
        D = euclidean_distances(Xn)
        collisions = [(names[i], names[j]) for i in range(len(names))
                      for j in range(i + 1, len(names)) if D[i, j] < 1e-9]
        print(f"  {label:8s}: {len(collisions)} коллизий")

    keep = X.std(axis=0) > 0
    kept_names = [FEATURE_NAMES[i] for i in range(len(FEATURE_NAMES)) if keep[i]]
    print(f"\nНе-константных признаков: {len(kept_names)}")

    pd.DataFrame(X[:, keep], index=names, columns=kept_names).to_csv(
        OUT / "X_raw_table.csv", encoding="utf-8"
    )
    print("Сохранено: X_raw_table.csv")

    print("\n=== Ручной набор (полный) ===")
    manual_idx = [FEATURE_NAMES.index(f) for f in MANUAL_SELECTION if f in FEATURE_NAMES]
    manual_names = [FEATURE_NAMES[i] for i in manual_idx]
    X_man_raw = X[:, manual_idx]
    X_man_z = (X_man_raw - X_man_raw.mean(axis=0)) / (X_man_raw.std(axis=0) + 1e-12)
    np.save(OUT / "X_selected_raw.npy", X_man_raw)
    np.save(OUT / "X_selected_z.npy", X_man_z)
    with open(OUT / "selected_features.json", "w", encoding="utf-8") as f:
        json.dump({"selected": manual_names, "selected_idx": manual_idx,
                   "mode": "manual_full"}, f, ensure_ascii=False, indent=2)
    pd.DataFrame(X_man_raw, index=names, columns=manual_names).to_csv(
        OUT / "X_selected_table.csv", encoding="utf-8"
    )
    print(f"  {len(manual_names)} признаков")
    print("  Сохранено: X_selected_*.npy, selected_features.json, X_selected_table.csv")

    print("\n=== Архитектурный набор (15, без нагрузочных) ===")
    arch_idx = [FEATURE_NAMES.index(f) for f in ARCH_SELECTION if f in FEATURE_NAMES]
    arch_names = [FEATURE_NAMES[i] for i in arch_idx]
    X_arch_raw = X[:, arch_idx]
    X_arch_z = (X_arch_raw - X_arch_raw.mean(axis=0)) / (X_arch_raw.std(axis=0) + 1e-12)
    np.save(OUT / "X_arch_raw.npy", X_arch_raw)
    np.save(OUT / "X_arch_z.npy", X_arch_z)
    with open(OUT / "arch_features.json", "w", encoding="utf-8") as f:
        json.dump({"selected": arch_names, "selected_idx": arch_idx,
                   "mode": "arch"}, f, ensure_ascii=False, indent=2)
    pd.DataFrame(X_arch_raw, index=names, columns=arch_names).to_csv(
        OUT / "X_arch_table.csv", encoding="utf-8"
    )
    print(f"  {len(arch_names)} признаков")
    print("  Сохранено: X_arch_*.npy, arch_features.json, X_arch_table.csv")

    print("\n=== Автоматический набор (top-10 по ANOVA F, |r|<=0.9) ===")
    groups = [group_of(n) for n in names]
    F_vals = anova_F(X[:, keep], groups)
    auto_selected, auto_idx_in_keep = greedy_select(
        X[:, keep], kept_names, F_vals, top_k=10, corr_thresh=0.9
    )
    auto_idx_global = [FEATURE_NAMES.index(f) for f in auto_selected]
    X_auto_raw = X[:, auto_idx_global]
    X_auto_z = (X_auto_raw - X_auto_raw.mean(axis=0)) / (X_auto_raw.std(axis=0) + 1e-12)
    np.save(OUT / "X_auto_raw.npy", X_auto_raw)
    np.save(OUT / "X_auto_z.npy", X_auto_z)
    with open(OUT / "auto_features.json", "w", encoding="utf-8") as f:
        json.dump({"selected": auto_selected, "selected_idx": auto_idx_global,
                   "mode": "auto_top_k"}, f, ensure_ascii=False, indent=2)
    pd.DataFrame(X_auto_raw, index=names, columns=auto_selected).to_csv(
        OUT / "X_auto_table.csv", encoding="utf-8"
    )
    print(f"  {len(auto_selected)} признаков: {auto_selected}")
    print("  Сохранено: X_auto_*.npy, auto_features.json, X_auto_table.csv")

    print("\n=== Кластеризация k=4: полный набор ===")
    km = KMeans(n_clusters=4, n_init=50, random_state=0).fit(X_man_z)
    labels = km.labels_
    ari_groups = adjusted_rand_score(groups, labels)
    sil = silhouette_score(X_man_z, labels)
    print(f"  ARI(кластеры, группы) = {ari_groups:.3f}")
    print(f"  silhouette = {sil:.3f}")
    for i, (n, lab) in enumerate(zip(names, labels)):
        print(f"    {n:28s} -> cluster {lab}")

    print("\n=== Кластеризация k=4: архитектурный набор (15) ===")
    km_a = KMeans(n_clusters=4, n_init=50, random_state=0).fit(X_arch_z)
    labels_a = km_a.labels_
    ari_groups_a = adjusted_rand_score(groups, labels_a)
    sil_a = silhouette_score(X_arch_z, labels_a)
    print(f"  ARI(кластеры, группы) = {ari_groups_a:.3f}")
    print(f"  silhouette = {sil_a:.3f}")
    for i, (n, lab) in enumerate(zip(names, labels_a)):
        print(f"    {n:28s} -> cluster {lab}")

    print("\n=== Кластеризация k=4: автоматический набор (10) ===")
    km_auto = KMeans(n_clusters=4, n_init=50, random_state=0).fit(X_auto_z)
    labels_auto = km_auto.labels_
    ari_groups_auto = adjusted_rand_score(groups, labels_auto)
    sil_auto = silhouette_score(X_auto_z, labels_auto)
    print(f"  ARI(кластеры, группы) = {ari_groups_auto:.3f}")
    print(f"  silhouette = {sil_auto:.3f}")
    for i, (n, lab) in enumerate(zip(names, labels_auto)):
        print(f"    {n:28s} -> cluster {lab}")

    with open(OUT / "clusters_v12.json", "w", encoding="utf-8") as f:
        json.dump({
            "full": {"labels": labels.tolist(), "ari_groups": ari_groups,
                     "silhouette": sil, "features": manual_names},
            "arch": {"labels": labels_a.tolist(), "ari_groups": ari_groups_a,
                     "silhouette": sil_a, "features": arch_names},
            "auto": {"labels": labels_auto.tolist(), "ari_groups": ari_groups_auto,
                     "silhouette": sil_auto, "features": auto_selected},
        }, f, ensure_ascii=False, indent=2)

    print("\nГотово. Файлы сохранены в:", OUT.resolve())


if __name__ == "__main__":
    main()