# -*- coding: utf-8 -*-
"""
main_spyder.py
==============
SCRIPT PRINCIPAL PRÊT POUR SPYDER !
Vous pouvez l'exécuter :
  - en entier avec F5
  - OU cellule par cellule avec Ctrl+Entrée (grâce aux marqueurs # %%)

ARCHITECTURE DEMANDÉE (3 MÉTHODES × 2 ALGORITHMES = 6 ALGORITHMES PRINCIPAUX) :
------------------------------------------------------------------------------
1. MÉTHODE EXACTE (Optimum global — sur petites instances) :
   - Branch & Bound (Séparation et Évaluation)
   - Programmation Dynamique (Held-Karp / mémoïsation)
   (+ Bonus : Force Brute & MILP HiGHS disponibles dans exact_methods.py)

2. MÉTHODE HEURISTIQUE (Rapide — sur 1000 clients) :
   - Plus Proche Voisin (Nearest Neighbor - NN)
   - Algorithme Glouton par échéance (Greedy EDD — code exact du cours p. 20)
   (+ Bonus : Recherche Locale 2-opt pour continuité avec la PPTX)

3. MÉTHODE MÉTAHEURISTIQUE (Échappe aux optima locaux — sur 1000 clients) :
   - Recuit Simulé (Simulated Annealing - SA)
   - Algorithme Génétique (Genetic Algorithm - GA)
   (+ Bonus : Colonies de Fourmis ACO disponibles dans metaheuristics.py)
"""

# %% [0] Configuration initiale (compatible Spyder)
import os
import sys

import pandas as pd

# S'assurer que le dossier du projet est dans le PYTHONPATH même si Spyder est lancé ailleurs
try:
    PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    PROJECT_DIR = os.getcwd()

if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

DATA_DIR = os.path.join(PROJECT_DIR, "data", "homberger_1000")
TABLES_DIR = os.path.join(PROJECT_DIR, "results", "tables")
PLOTS_DIR = os.path.join(PROJECT_DIR, "results", "plots")
os.makedirs(TABLES_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

from vrptw_core import (
    build_dataset_summary,
    evaluate_solution,
    format_result_row,
    list_homberger_instances,
    load_homberger_instance,
    load_pptx_example,
    routes_to_string,
)
from exact_methods import (
    solve_branch_and_bound,
    solve_brute_force,
    solve_dynamic_programming,
    solve_milp,
)
from heuristics import (
    solve_greedy_edd,
    solve_local_search_2opt,
    solve_nearest_neighbor,
)
from metaheuristics import (
    solve_ant_colony,
    solve_genetic_algorithm,
    solve_simulated_annealing,
)
from visualization import (
    plot_exact_scalability,
    plot_family_summary,
    plot_metaheuristic_convergence,
    plot_method_comparison,
    plot_routes,
)

pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 140)

print("=" * 75)
print("  PROJET VRPTW — 3 MÉTHODES × 2 ALGORITHMES (SUR DONNÉES HOMBERGER 1000)")
print("=" * 75)
print(f"Dossier projet : {PROJECT_DIR}")
print(f"Instances trouvées : {len(list_homberger_instances(DATA_DIR))}")


# %% [1] Exploration et résumé du dataset réel (60 instances Homberger 1000 clients)
print("\n[ÉTAPE 1] Analyse des 60 instances réelles Gehring & Homberger...")
df_data = build_dataset_summary(DATA_DIR)
summary_csv = os.path.join(PROJECT_DIR, "data", "dataset_summary.csv")
df_data.to_csv(summary_csv, index=False)

family_overview = df_data.groupby("family").agg(
    nb_instances=("instance", "count"),
    n_clients=("n_customers", "first"),
    capacite_Q=("capacity", "first"),
    demande_moy=("demand_mean", "mean"),
    largeur_fenetre_moy=("tw_width_mean", "mean"),
    service_moy=("service_time_mean", "mean"),
    camions_min_LB=("min_veh_lb", "mean"),
).round(1)
print(family_overview)
print(f"-> Tableau complet sauvegardé dans : {summary_csv}")


# %% [2] Validation sur l'étude de cas de la PPTX (8 clients fictifs)
print("\n[ÉTAPE 2] Vérification des 3 méthodes (6 algorithmes) sur l'exemple PPTX (8 clients)...")
pptx_inst = load_pptx_example(round_dist=1)

# 1. Méthode Exacte (2 algorithmes)
res_bb_pptx = solve_branch_and_bound(pptx_inst, time_limit_s=15.0)
res_dp_pptx = solve_dynamic_programming(pptx_inst, max_n=12, time_limit_s=15.0)
# 2. Méthode Heuristique (2 algorithmes)
res_nn_pptx = solve_nearest_neighbor(pptx_inst)
res_edd_pptx = solve_greedy_edd(pptx_inst)
# 3. Méthode Métaheuristique (2 algorithmes)
res_sa_pptx = solve_simulated_annealing(pptx_inst, initial_routes=res_nn_pptx["routes"], max_iterations=4000, seed=42)
res_ga_pptx = solve_genetic_algorithm(pptx_inst, pop_size=30, generations=60, seed=42)
# Bonus : vérification Force Brute & NN+2-opt (comme dans la PPTX)
res_2opt_pptx = solve_local_search_2opt(pptx_inst, initial_routes=res_nn_pptx["routes"], method_name="NN + 2-opt [Bonus PPTX]")
res_milp_pptx = solve_milp(pptx_inst, time_limit_s=15.0)

pptx_rows = [
    format_result_row("Branch & Bound", "Exacte", res_bb_pptx["routes"], pptx_inst, res_bb_pptx["time_s"], {"status": res_bb_pptx["status"]}),
    format_result_row("Programmation Dynamique", "Exacte", res_dp_pptx["routes"], pptx_inst, res_dp_pptx["time_s"], {"status": res_dp_pptx["status"]}),
    format_result_row("Nearest Neighbor (NN)", "Heuristique", res_nn_pptx["routes"], pptx_inst, res_nn_pptx["time_s"]),
    format_result_row("Greedy (EDD)", "Heuristique", res_edd_pptx["routes"], pptx_inst, res_edd_pptx["time_s"]),
    format_result_row("Recuit Simulé (SA)", "Métaheuristique", res_sa_pptx["routes"], pptx_inst, res_sa_pptx["time_s"]),
    format_result_row("Algorithme Génétique (GA)", "Métaheuristique", res_ga_pptx["routes"], pptx_inst, res_ga_pptx["time_s"]),
    format_result_row("NN + 2-opt [Bonus PPTX]", "Bonus", res_2opt_pptx["routes"], pptx_inst, res_2opt_pptx["time_s"]),
    format_result_row("MILP (HiGHS) [Bonus]", "Bonus", res_milp_pptx["routes"], pptx_inst, res_milp_pptx["time_s"], {"status": res_milp_pptx["status"]}),
]
df_pptx = pd.DataFrame(pptx_rows)
best_pptx = df_pptx["total_distance"].min()
df_pptx["gap_vs_opt_pct"] = (100.0 * (df_pptx["total_distance"] - best_pptx) / best_pptx).round(2)

print(df_pptx[["method", "category", "num_vehicles", "total_distance", "total_duration", "tw_compliance_pct", "gap_vs_opt_pct", "time_s"]])
print("\nMeilleure tournée optimale (Branch & Bound) sur PPTX :")
print(routes_to_string(res_bb_pptx["routes"], pptx_inst))

df_pptx.to_csv(os.path.join(TABLES_DIR, "01_pptx_8clients_comparison.csv"), index=False)
plot_method_comparison(df_pptx[df_pptx["category"] != "Bonus"], "PPTX (8 clients)", os.path.join(PLOTS_DIR, "01_pptx_comparison_3x2.png"))
plot_routes(pptx_inst, res_bb_pptx["routes"], f"PPTX 8 clients — Optimum Global ({res_bb_pptx['distance']:.1f} km)", os.path.join(PLOTS_DIR, "01_pptx_optimal_routes.png"))


# %% [3] MÉTHODE EXACTE sur sous-instances réelles Homberger (C1_10_1)
# Démontre aussi l'explosion exponentielle du temps quand n augmente (Cours p. 7) !
print("\n[ÉTAPE 3] Méthode Exacte (Branch & Bound vs Programmation Dynamique) sur sous-instances réelles C1_10_1...")
inst_c1_full = load_homberger_instance(os.path.join(DATA_DIR, "C1_10_1.TXT"))

exact_rows = []
for sub_n in [5, 6, 7, 8, 9, 10]:
    sub_inst = inst_c1_full.subset(list(range(1, sub_n + 1)), suffix=f"n{sub_n}")

    r_bb = solve_branch_and_bound(sub_inst, time_limit_s=15.0)
    r_dp = solve_dynamic_programming(sub_inst, max_n=12, time_limit_s=15.0)
    r_bf = solve_brute_force(sub_inst, max_n=7, time_limit_s=15.0)
    r_nn = solve_nearest_neighbor(sub_inst)

    exact_rows.append({
        "instance": sub_inst.name, "n_customers": sub_n,
        "method": "Branch & Bound", "category": "Exacte",
        "distance": round(r_bb["distance"], 2), "num_vehicles": len(r_bb["routes"]),
        "explored": r_bb["explored"], "time_s": round(r_bb["time_s"], 5),
        "status": r_bb["status"],
    })
    exact_rows.append({
        "instance": sub_inst.name, "n_customers": sub_n,
        "method": "Programmation Dynamique", "category": "Exacte",
        "distance": round(r_dp["distance"], 2), "num_vehicles": len(r_dp["routes"]),
        "explored": r_dp["explored"], "time_s": round(r_dp["time_s"], 5),
        "status": r_dp["status"],
    })
    if sub_n <= 7:
        exact_rows.append({
            "instance": sub_inst.name, "n_customers": sub_n,
            "method": "Force Brute", "category": "Bonus",
            "distance": round(r_bf["distance"], 2), "num_vehicles": len(r_bf["routes"]),
            "explored": r_bf["explored"], "time_s": round(r_bf["time_s"], 5),
            "status": r_bf["status"],
        })
    print(
        f"  n={sub_n:2d} | B&B={r_bb['distance']:.2f} ({r_bb['time_s']:.4f}s) "
        f"| DP={r_dp['distance']:.2f} ({r_dp['time_s']:.4f}s) "
        f"| NN={r_nn['distance']:.2f} (écart +{100*(r_nn['distance']-r_dp['distance'])/r_dp['distance']:.1f}%)"
    )

df_exact = pd.DataFrame(exact_rows)
df_exact.to_csv(os.path.join(TABLES_DIR, "02_exact_scalability_homberger.csv"), index=False)
plot_exact_scalability(df_exact, os.path.join(PLOTS_DIR, "02_exact_scalability.png"))


# %% [4] Comparaison complète sur une VRAIE instance 1000 clients (C1_10_1)
print("\n[ÉTAPE 4] Application des HEURISTIQUES & MÉTAHEURISTIQUES sur C1_10_1 (1000 clients réels)...")

# 2. Méthode Heuristique (2 algorithmes)
h_nn = solve_nearest_neighbor(inst_c1_full)
h_edd = solve_greedy_edd(inst_c1_full)

# 3. Méthode Métaheuristique (2 algorithmes)
m_sa = solve_simulated_annealing(
    inst_c1_full,
    initial_routes=None,  # Démarre automatiquement de la meilleure heuristique (NN ou EDD)
    initial_temp=350.0,
    min_temp=0.1,
    alpha=0.9992,
    max_iterations=30000,
    time_limit_s=10.0,
    seed=42,
)
m_ga = solve_genetic_algorithm(
    inst_c1_full,
    pop_size=24,
    generations=40,
    time_limit_s=12.0,
    polish_best_2opt=True,
    seed=42,
)

# Bonus : 2-opt et ACO
b_2opt = solve_local_search_2opt(inst_c1_full, initial_routes=h_nn["routes"], method_name="NN + 2-opt [Bonus]")
b_aco = solve_ant_colony(inst_c1_full, n_ants=8, n_iterations=15, candidate_k=25, time_limit_s=12.0, seed=42)

c1_rows = [
    format_result_row("Nearest Neighbor (NN)", "Heuristique", h_nn["routes"], inst_c1_full, h_nn["time_s"]),
    format_result_row("Greedy (EDD)", "Heuristique", h_edd["routes"], inst_c1_full, h_edd["time_s"]),
    format_result_row("Recuit Simulé (SA)", "Métaheuristique", m_sa["routes"], inst_c1_full, m_sa["time_s"]),
    format_result_row("Algorithme Génétique (GA)", "Métaheuristique", m_ga["routes"], inst_c1_full, m_ga["time_s"]),
    format_result_row("NN + 2-opt [Bonus]", "Bonus", b_2opt["routes"], inst_c1_full, b_2opt["time_s"]),
    format_result_row("Colonies de Fourmis (ACO) [Bonus]", "Bonus", b_aco["routes"], inst_c1_full, b_aco["time_s"]),
]
df_c1 = pd.DataFrame(c1_rows)
best_c1 = df_c1["total_distance"].min()
df_c1["gap_vs_best_pct"] = (100.0 * (df_c1["total_distance"] - best_c1) / best_c1).round(2)

print(df_c1[["method", "category", "num_vehicles", "total_distance", "tw_compliance_pct", "feasible", "gap_vs_best_pct", "time_s"]])

df_c1.to_csv(os.path.join(TABLES_DIR, "03_homberger_C1_10_1_1000clients.csv"), index=False)
plot_method_comparison(
    df_c1[df_c1["category"] != "Bonus"],
    "C1_10_1 (1000 clients)",
    os.path.join(PLOTS_DIR, "03_C1_10_1_comparison.png"),
)
plot_routes(
    inst_c1_full,
    m_sa["routes"],
    f"C1_10_1 (1000 clients) — Recuit Simulé SA ({m_sa['num_vehicles']} camions, d={m_sa['distance']:.1f})",
    os.path.join(PLOTS_DIR, "03_C1_10_1_routes_SA.png"),
)
plot_metaheuristic_convergence(
    m_sa["history"],
    m_ga["history"],
    "C1_10_1 (1000 clients)",
    os.path.join(PLOTS_DIR, "04_C1_10_1_convergence.png"),
    aco_history=b_aco["history"],
)


# %% [5] Benchmark sur les 6 familles Homberger (1 instance représentative par famille)
print("\n[ÉTAPE 5] Comparaison sur les 6 familles réelles Homberger (C1, C2, R1, R2, RC1, RC2)...")
rep_files = ["C1_10_1.TXT", "C2_10_1.TXT", "R1_10_1.TXT", "R2_10_1.TXT", "RC1_10_1.TXT", "RC2_10_1.TXT"]
rep_rows = []

for fname in rep_files:
    inst = load_homberger_instance(os.path.join(DATA_DIR, fname))
    r_nn = solve_nearest_neighbor(inst)
    r_edd = solve_greedy_edd(inst)
    best_init = r_edd["routes"] if r_edd["distance"] < r_nn["distance"] else r_nn["routes"]
    r_sa = solve_simulated_annealing(
        inst,
        initial_routes=best_init,
        initial_temp=350.0,
        alpha=0.999,
        max_iterations=18000,
        time_limit_s=5.0,
        seed=42,
    )
    r_ga = solve_genetic_algorithm(inst, pop_size=18, generations=20, time_limit_s=6.0, polish_best_2opt=True, seed=42)

    for label, cat, res in [
        ("Nearest Neighbor (NN)", "Heuristique", r_nn),
        ("Greedy (EDD)", "Heuristique", r_edd),
        ("Recuit Simulé (SA)", "Métaheuristique", r_sa),
        ("Algorithme Génétique (GA)", "Métaheuristique", r_ga),
    ]:
        rep_rows.append(format_result_row(label, cat, res["routes"], inst, res["time_s"]))

    print(
        f"  {fname:12s} | NN={r_nn['distance']:8.1f} | EDD={r_edd['distance']:8.1f} "
        f"| SA={r_sa['distance']:8.1f} | GA={r_ga['distance']:8.1f}"
    )

df_rep = pd.DataFrame(rep_rows)
df_rep.to_csv(os.path.join(TABLES_DIR, "04_6_families_representative_1000.csv"), index=False)
plot_family_summary(df_rep, os.path.join(PLOTS_DIR, "05_6_families_comparison.png"))

print("\n" + "=" * 75)
print("  TERMINÉ ! Tous les tableaux CSV et graphiques PNG sont dans results/")
print("  Pour traiter TOUTES les 60 instances (1000 clients chacune),")
print("  lancez :  run_all_60_instances.py")
print("=" * 75)
