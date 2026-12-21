# -*- coding: utf-8 -*-
"""
test_verify.py
==============
Tests automatisés de vérification mathématique et fonctionnelle :
1. Toutes les 60 instances Homberger se chargent proprement.
2. Les 4 méthodes exactes (B&B, DP, Force Brute, MILP) trouvent le MÊME optimum global
   sur l'exemple PPTX (8 clients) et sur une sous-instance réelle Homberger (n=6, n=7).
3. Toutes les heuristiques (NN, Greedy EDD, 2-opt, LS complète) et métaheuristiques
   (SA, GA, ACO) produisent des solutions 100% faisables (capacité, fenêtres horaires,
   couverture exacte de tous les clients sans doublons).
"""

import os
import sys

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from vrptw_core import (
    evaluate_solution,
    list_homberger_instances,
    load_homberger_instance,
    load_pptx_example,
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
    solve_local_search_full,
    solve_nearest_neighbor,
)
from metaheuristics import (
    solve_ant_colony,
    solve_genetic_algorithm,
    solve_simulated_annealing,
)

DATA_DIR = os.path.join(PROJECT_DIR, "data", "homberger_1000")


def test_all_60_files_load():
    files = list_homberger_instances(DATA_DIR)
    assert len(files) == 60, f"Attendu 60 fichiers, trouvé {len(files)}"
    for p in files:
        inst = load_homberger_instance(p)
        assert inst.n_customers == 1000
    print("[OK] 60/60 instances Homberger chargées sans erreur.")


def test_exact_methods_agree():
    # Test 1 : exemple PPTX (8 clients)
    pptx = load_pptx_example(round_dist=1)
    r_bb = solve_branch_and_bound(pptx, time_limit_s=15.0)
    r_dp = solve_dynamic_programming(pptx, max_n=12, time_limit_s=15.0)
    r_milp = solve_milp(pptx, time_limit_s=20.0)
    assert r_bb["optimal"] and r_dp["optimal"] and r_milp["optimal"]
    assert abs(r_bb["distance"] - r_dp["distance"]) < 1e-6, (r_bb["distance"], r_dp["distance"])
    assert abs(r_bb["distance"] - r_milp["distance"]) < 1e-5, (r_bb["distance"], r_milp["distance"])
    for res in (r_bb, r_dp, r_milp):
        ev = evaluate_solution(res["routes"], pptx)
        assert ev["feasible"], f"{res['method']} infaisable: {ev}"
    print(f"[OK] PPTX 8 clients : B&B = DP = MILP = {r_bb['distance']:.2f} km (optimum global confirmé).")

    # Test 2 : sous-instance réelle Homberger C1_10_1 (n=6 et n=7)
    full = load_homberger_instance(os.path.join(DATA_DIR, "C1_10_1.TXT"))
    for n_sub in (6, 7):
        sub = full.subset(list(range(1, n_sub + 1)), suffix=f"n{n_sub}")
        bf = solve_brute_force(sub, max_n=7, time_limit_s=15.0)
        bb = solve_branch_and_bound(sub, time_limit_s=15.0)
        dp = solve_dynamic_programming(sub, max_n=12, time_limit_s=15.0)
        ml = solve_milp(sub, time_limit_s=15.0)
        assert bf["optimal"] and bb["optimal"] and dp["optimal"] and ml["optimal"]
        assert abs(bf["distance"] - bb["distance"]) < 1e-6
        assert abs(bf["distance"] - dp["distance"]) < 1e-6
        assert abs(bf["distance"] - ml["distance"]) < 1e-5
        print(f"[OK] C1_10_1 (n={n_sub}) : Force Brute = B&B = DP = MILP = {bf['distance']:.2f}.")


def test_heuristics_and_metaheuristics_1000():
    for fname in ["C1_10_1.TXT", "R1_10_1.TXT", "RC2_10_1.TXT"]:
        inst = load_homberger_instance(os.path.join(DATA_DIR, fname))
        nn = solve_nearest_neighbor(inst)
        edd = solve_greedy_edd(inst)
        two_opt = solve_local_search_2opt(inst, initial_routes=nn["routes"])
        ls_full = solve_local_search_full(inst, initial_routes=nn["routes"], max_iterations=10, time_limit_s=2.0)
        sa = solve_simulated_annealing(inst, initial_routes=nn["routes"], max_iterations=1500, time_limit_s=2.0, seed=42)
        ga = solve_genetic_algorithm(inst, pop_size=12, generations=10, time_limit_s=2.0, seed=42)
        aco = solve_ant_colony(inst, n_ants=4, n_iterations=5, time_limit_s=2.0, seed=42)

        for name, res in [
            ("NN", nn), ("EDD", edd), ("2-opt", two_opt), ("LS-Full", ls_full),
            ("SA", sa), ("GA", ga), ("ACO", aco),
        ]:
            ev = evaluate_solution(res["routes"], inst)
            assert ev["feasible"], f"{fname} - {name} infaisable : {ev}"
        assert two_opt["distance"] <= nn["distance"] + 1e-6
        assert sa["distance"] <= nn["distance"] + 1e-6
        print(
            f"[OK] {fname:12s} | NN={nn['distance']:.1f} | EDD={edd['distance']:.1f} "
            f"| 2opt={two_opt['distance']:.1f} | SA={sa['distance']:.1f} "
            f"| GA={ga['distance']:.1f} | ACO={aco['distance']:.1f}"
        )


if __name__ == "__main__":
    test_all_60_files_load()
    test_exact_methods_agree()
    test_heuristics_and_metaheuristics_1000()
    print("\nTOUS LES TESTS SONT PASSÉS AVEC SUCCÈS (100% FAISABLE & OPTIMUM CONFIRMÉ) !")
