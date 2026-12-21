# -*- coding: utf-8 -*-
"""
run_all_60_exact_subinstances.py
================================
Complète l'étude pour que LES 6 ALGORITHMES PRINCIPAUX (3 méthodes × 2 algorithmes)
soient tous testés sur TOUS LES 60 FICHIERS RÉELS Homberger !

Pour chacun des 60 fichiers, on extrait une vraie sous-instance de n = 8 clients
(les 8 premiers clients du fichier) et on exécute :
  1. Méthode Exacte :
     - Branch & Bound
     - Programmation Dynamique (Held-Karp + partition DP)
  2. Méthode Heuristique :
     - Nearest Neighbor (NN)
     - Greedy (EDD)
  3. Méthode Métaheuristique :
     - Recuit Simulé (SA)
     - Algorithme Génétique (GA)

Cela permet de calculer le VRAI ÉCART À L'OPTIMUM GLOBAL (%) pour les 60 fichiers
et de prouver mathématiquement que B&B == DP sur l'ensemble des 6 familles !

Sauvegarde :
  - results/tables/all_60_exact_vs_approx_n8_detailed.csv
  - results/tables/all_60_exact_vs_approx_n8_by_family.csv
  - results/plots/all_60_exact_vs_approx_n8.png
"""

# %% [0] Imports et paramètres
import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    PROJECT_DIR = os.getcwd()

if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from vrptw_core import (
    format_result_row,
    list_homberger_instances,
    load_homberger_instance,
)
from exact_methods import (
    solve_branch_and_bound,
    solve_dynamic_programming,
)
from heuristics import (
    solve_greedy_edd,
    solve_nearest_neighbor,
)
from metaheuristics import (
    solve_genetic_algorithm,
    solve_simulated_annealing,
)
from visualization import CATEGORY_COLORS

DATA_DIR = os.path.join(PROJECT_DIR, "data", "homberger_1000")
TABLES_DIR = os.path.join(PROJECT_DIR, "results", "tables")
PLOTS_DIR = os.path.join(PROJECT_DIR, "results", "plots")
os.makedirs(TABLES_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

SUB_N = 8             # Nombre de clients par sous-instance (optimal en < 0.1s/fichier)
EXACT_TIME_LIMIT = 10.0

# %% [1] Exécution des 3 méthodes × 2 algorithmes sur les 60 sous-instances (n=8)
files = list_homberger_instances(DATA_DIR)
print(f"Exécution des 6 algorithmes sur {len(files)} sous-instances réelles (n={SUB_N})...")
t0 = time.perf_counter()
rows = []
opt_matches = 0
opt_both_solved = 0

for idx, path in enumerate(files, start=1):
    full_inst = load_homberger_instance(path)
    sub = full_inst.subset(list(range(1, SUB_N + 1)), suffix=f"n{SUB_N}")

    # 1. Méthode Exacte (2 algorithmes)
    r_bb = solve_branch_and_bound(sub, time_limit_s=EXACT_TIME_LIMIT)
    r_dp = solve_dynamic_programming(sub, max_n=12, time_limit_s=EXACT_TIME_LIMIT)

    # 2. Méthode Heuristique (2 algorithmes)
    r_nn = solve_nearest_neighbor(sub)
    r_edd = solve_greedy_edd(sub)

    # 3. Méthode Métaheuristique (2 algorithmes)
    r_sa = solve_simulated_annealing(
        sub,
        initial_routes=None,
        initial_temp=150.0,
        alpha=0.996,
        max_iterations=3000,
        time_limit_s=2.0,
        seed=42 + idx,
    )
    r_ga = solve_genetic_algorithm(
        sub,
        pop_size=24,
        generations=40,
        time_limit_s=2.0,
        polish_best_2opt=True,
        seed=42 + idx,
    )

    if r_bb["optimal"] and r_dp["optimal"]:
        opt_both_solved += 1
        if abs(r_bb["distance"] - r_dp["distance"]) < 1e-5:
            opt_matches += 1

    opt_dist = min(
        d for d in [r_bb["distance"], r_dp["distance"]] if np.isfinite(d)
    )

    for label, cat, res in [
        ("Branch & Bound", "Exacte", r_bb),
        ("Programmation Dynamique", "Exacte", r_dp),
        ("Nearest Neighbor (NN)", "Heuristique", r_nn),
        ("Greedy (EDD)", "Heuristique", r_edd),
        ("Recuit Simulé (SA)", "Métaheuristique", r_sa),
        ("Algorithme Génétique (GA)", "Métaheuristique", r_ga),
    ]:
        extra = {
            "optimal_flag": bool(res.get("optimal", False)),
            "status": res.get("status", "OK"),
        }
        row = format_result_row(label, cat, res["routes"], sub, res["time_s"], extra=extra)
        if np.isfinite(opt_dist) and opt_dist > 0 and np.isfinite(row["total_distance"]):
            row["gap_vs_opt_pct"] = round(100.0 * (row["total_distance"] - opt_dist) / opt_dist, 2)
        else:
            row["gap_vs_opt_pct"] = np.nan
        rows.append(row)

    if idx == 1 or idx % 10 == 0 or idx == len(files):
        print(
            f"  [{idx:2d}/{len(files)}] {full_inst.name:10s} | "
            f"OPT(B&B={r_bb['distance']:.1f}, DP={r_dp['distance']:.1f}) | "
            f"NN={r_nn['distance']:.1f} | EDD={r_edd['distance']:.1f} | "
            f"SA={r_sa['distance']:.1f} | GA={r_ga['distance']:.1f}"
        )

# %% [2] Sauvegarde des tableaux CSV
df = pd.DataFrame(rows)
det_csv = os.path.join(TABLES_DIR, "all_60_exact_vs_approx_n8_detailed.csv")
df.to_csv(det_csv, index=False)

df_fam = (
    df.groupby(["family", "method", "category"], as_index=False)
    .agg(
        nb_instances=("instance", "count"),
        dist_mean=("total_distance", "mean"),
        gap_vs_opt_mean_pct=("gap_vs_opt_pct", "mean"),
        veh_mean=("num_vehicles", "mean"),
        all_feasible=("feasible", "all"),
        time_mean_s=("time_s", "mean"),
    )
    .round(4)
)
fam_csv = os.path.join(TABLES_DIR, "all_60_exact_vs_approx_n8_by_family.csv")
df_fam.to_csv(fam_csv, index=False)

df_global = (
    df.groupby(["method", "category"], as_index=False)
    .agg(
        nb_instances=("instance", "count"),
        gap_vs_opt_mean_pct=("gap_vs_opt_pct", "mean"),
        gap_vs_opt_max_pct=("gap_vs_opt_pct", "max"),
        exact_opt_reached_pct=("gap_vs_opt_pct", lambda s: round(100.0 * (s.abs() < 1e-6).mean(), 1)),
        all_feasible=("feasible", "all"),
        time_mean_s=("time_s", "mean"),
    )
    .round(4)
)

# %% [3] Graphique comparatif global des 6 algorithmes (écart à l'optimum global sur 60 fichiers)
order_methods = [
    "Branch & Bound",
    "Programmation Dynamique",
    "Nearest Neighbor (NN)",
    "Greedy (EDD)",
    "Recuit Simulé (SA)",
    "Algorithme Génétique (GA)",
]
df_plot = df_global.set_index("method").loc[order_methods].reset_index()
colors = [CATEGORY_COLORS.get(c, "#475569") for c in df_plot["category"]]
x = np.arange(len(df_plot))

fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0), dpi=150)

# 1) Écart moyen à l'optimum global (%)
b1 = axes[0].bar(x, df_plot["gap_vs_opt_mean_pct"], color=colors, edgecolor="white")
axes[0].set_title(f"Écart moyen à l'optimum global (%)\n60 sous-instances réelles (n={SUB_N})")
axes[0].set_ylabel("Écart (%) — 0% = optimal")
axes[0].set_xticks(x)
axes[0].set_xticklabels(df_plot["method"], rotation=26, ha="right", fontsize=8.5)
for bar, val in zip(b1, df_plot["gap_vs_opt_mean_pct"]):
    axes[0].text(bar.get_x() + bar.get_width() / 2, val, f"{val:.2f}%", ha="center", va="bottom", fontsize=8)

# 2) Taux d'atteinte de l'optimum global (%)
b2 = axes[1].bar(x, df_plot["exact_opt_reached_pct"], color=colors, edgecolor="white")
axes[1].set_title(f"Fréquence de l'optimum global atteint (%)\nsur les 60 fichiers (n={SUB_N})")
axes[1].set_ylabel("% des instances à 0% d'écart")
axes[1].set_ylim(0, 112)
axes[1].set_xticks(x)
axes[1].set_xticklabels(df_plot["method"], rotation=26, ha="right", fontsize=8.5)
for bar, val in zip(b2, df_plot["exact_opt_reached_pct"]):
    axes[1].text(bar.get_x() + bar.get_width() / 2, val, f"{val:.1f}%", ha="center", va="bottom", fontsize=8)

# 3) Temps moyen d'exécution (échelle log)
times = np.maximum(df_plot["time_mean_s"].to_numpy(dtype=float), 1e-5)
b3 = axes[2].bar(x, times, color=colors, edgecolor="white")
axes[2].set_yscale("log")
axes[2].set_title(f"Temps moyen par instance (s)\n60 sous-instances réelles (n={SUB_N})")
axes[2].set_ylabel("Secondes (échelle log)")
axes[2].set_xticks(x)
axes[2].set_xticklabels(df_plot["method"], rotation=26, ha="right", fontsize=8.5)
for bar, val in zip(b3, df_plot["time_mean_s"]):
    axes[2].text(bar.get_x() + bar.get_width() / 2, max(val, 1e-5), f"{val:.4f}s", ha="center", va="bottom", fontsize=7.5)

present_cats = ["Exacte", "Heuristique", "Métaheuristique"]
handles = [plt.Rectangle((0, 0), 1, 1, color=CATEGORY_COLORS[c]) for c in present_cats]
fig.legend(handles, present_cats, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 1.02))
plt.tight_layout(rect=[0, 0, 1, 0.93])

plot_path = os.path.join(PLOTS_DIR, "all_60_exact_vs_approx_n8.png")
fig.savefig(plot_path, dpi=150, bbox_inches="tight")
plt.close(fig)

elapsed = time.perf_counter() - t0
print("\n" + "=" * 75)
print(f"TERMINÉ EN {elapsed:.1f} s ! Preuve B&B == DP : {opt_matches}/{opt_both_solved} instances")
print(f"100% des 360 exécutions (60 × 6) faisables : {bool(df['feasible'].all())}")
print(f"Tableau détaillé   : {det_csv}")
print(f"Résumé par famille : {fam_csv}")
print(f"Graphique global   : {plot_path}")
print("=" * 75)
print(df_plot.to_string(index=False))
