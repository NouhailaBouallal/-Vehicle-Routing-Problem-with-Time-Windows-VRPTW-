# -*- coding: utf-8 -*-
"""
run_all_60_instances.py
=======================
Exécute les algorithmes Heuristiques & Métaheuristiques sur TOUTES LES 60
instances réelles Homberger (1000 clients chacune = 60 000 clients au total !).

Algorithmes exécutés sur les 60 instances :
  - Heuristique 1 : Nearest Neighbor (NN)
  - Heuristique 2 : Greedy (EDD)
  - Métaheuristique 1 : Recuit Simulé (SA)
  - Métaheuristique 2 : Algorithme Génétique (GA) [optionnel, activé avec RUN_GA=True]

Sauvegarde :
  - results/tables/all_60_instances_detailed.csv
  - results/tables/all_60_instances_by_family.csv
  - results/plots/all_60_instances_family_summary.png
"""

# %% [0] Imports et paramètres
import os
import sys
import time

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
from heuristics import solve_greedy_edd, solve_nearest_neighbor
from metaheuristics import solve_genetic_algorithm, solve_simulated_annealing
from visualization import plot_family_summary

DATA_DIR = os.path.join(PROJECT_DIR, "data", "homberger_1000")
TABLES_DIR = os.path.join(PROJECT_DIR, "results", "tables")
PLOTS_DIR = os.path.join(PROJECT_DIR, "results", "plots")
os.makedirs(TABLES_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

# Paramètres (ajustez selon la rapidité souhaitée dans Spyder)
RUN_GA = True          # Mettre False pour un run ultra-rapide (~20s au total)
SA_MAX_ITERS = 10000   # Itérations Recuit Simulé par instance
SA_TIME_LIMIT = 1.5    # Budget max par instance (s)
GA_POP = 12            # Taille population GA
GA_GENS = 10           # Nombre de générations GA
GA_TIME_LIMIT = 1.5    # Budget max GA par instance (s)

# %% [1] Boucle sur les 60 instances Homberger
files = list_homberger_instances(DATA_DIR)
print(f"Lancement du benchmark complet sur {len(files)} instances (1000 clients chacune)...")
t_global = time.perf_counter()
rows = []

for idx, path in enumerate(files, start=1):
    inst = load_homberger_instance(path)
    r_nn = solve_nearest_neighbor(inst)
    r_edd = solve_greedy_edd(inst)
    best_init = r_edd["routes"] if r_edd["distance"] < r_nn["distance"] else r_nn["routes"]
    r_sa = solve_simulated_annealing(
        inst,
        initial_routes=best_init,
        initial_temp=300.0,
        alpha=0.9988,
        max_iterations=SA_MAX_ITERS,
        time_limit_s=SA_TIME_LIMIT,
        seed=42 + idx,
    )

    rows.append(format_result_row("Nearest Neighbor (NN)", "Heuristique", r_nn["routes"], inst, r_nn["time_s"]))
    rows.append(format_result_row("Greedy (EDD)", "Heuristique", r_edd["routes"], inst, r_edd["time_s"]))
    rows.append(format_result_row("Recuit Simulé (SA)", "Métaheuristique", r_sa["routes"], inst, r_sa["time_s"]))

    ga_msg = ""
    if RUN_GA:
        r_ga = solve_genetic_algorithm(
            inst,
            pop_size=GA_POP,
            generations=GA_GENS,
            time_limit_s=GA_TIME_LIMIT,
            polish_best_2opt=True,
            seed=42 + idx,
        )
        rows.append(format_result_row("Algorithme Génétique (GA)", "Métaheuristique", r_ga["routes"], inst, r_ga["time_s"]))
        ga_msg = f" | GA={r_ga['distance']:.1f}"

    if idx == 1 or idx % 10 == 0 or idx == len(files):
        print(
            f"  [{idx:2d}/{len(files)}] {inst.name:10s} | "
            f"NN={r_nn['distance']:.1f} | EDD={r_edd['distance']:.1f} | SA={r_sa['distance']:.1f}{ga_msg}"
        )

# %% [2] Agrégation, sauvegarde et graphique
df_all = pd.DataFrame(rows)
# Calculer l'écart (%) par rapport à la meilleure solution trouvée sur chaque instance
best_per_inst = df_all.groupby("instance")["total_distance"].transform("min")
df_all["gap_vs_best_pct"] = (100.0 * (df_all["total_distance"] - best_per_inst) / best_per_inst).round(2)

detailed_path = os.path.join(TABLES_DIR, "all_60_instances_detailed.csv")
df_all.to_csv(detailed_path, index=False)

df_family = (
    df_all.groupby(["family", "method", "category"], as_index=False)
    .agg(
        nb_instances=("instance", "count"),
        dist_mean=("total_distance", "mean"),
        dist_min=("total_distance", "min"),
        dist_max=("total_distance", "max"),
        veh_mean=("num_vehicles", "mean"),
        tw_pct_mean=("tw_compliance_pct", "mean"),
        all_feasible=("feasible", "all"),
        gap_mean_pct=("gap_vs_best_pct", "mean"),
        time_mean_s=("time_s", "mean"),
    )
    .round(2)
)
family_path = os.path.join(TABLES_DIR, "all_60_instances_by_family.csv")
df_family.to_csv(family_path, index=False)

plot_path = os.path.join(PLOTS_DIR, "all_60_instances_family_summary.png")
plot_family_summary(df_all, plot_path)

elapsed_total = time.perf_counter() - t_global
print("\n" + "=" * 70)
print(f"BENCHMARK DES 60 INSTANCES TERMINÉ EN {elapsed_total:.1f} s !")
print(f"100% des solutions faisables : {bool(df_all['feasible'].all())}")
print(f"Tableau détaillé  : {detailed_path}")
print(f"Résumé par famille: {family_path}")
print(f"Graphique global  : {plot_path}")
print("=" * 70)
print(df_family.to_string(index=False))
