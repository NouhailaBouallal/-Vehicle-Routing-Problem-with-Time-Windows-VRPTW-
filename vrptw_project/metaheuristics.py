# -*- coding: utf-8 -*-
"""
metaheuristics.py
=================
Implémentation des MÉTAHEURISTIQUES demandées et mentionnées dans le cours (page 13) :

1. Recuit Simulé (SA - Simulated Annealing)
   -> Accepte parfois une moins bonne solution avec probabilité exp(-Δf / T)
      pour échapper aux optima locaux !
2. Algorithme Génétique (GA - Genetic Algorithm)
   -> Population de permutations (giant tour) + décodage VRPTW faisable (split)
      + sélection par tournoi + croisement OX + mutation + élitisme.
3. Colonies de Fourmis (ACO - Ant Colony Optimization)
   -> Phéromones τ_ij + attractivité heuristique η_ij (distance + urgence horaire)
      + listes de candidats (rapide sur n = 1000 clients) + évaporation.
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from heuristics import (
    improve_route_2opt,
    solve_greedy_edd,
    solve_nearest_neighbor,
)
from vrptw_core import (
    VRPTWInstance,
    build_candidate_lists,
    check_route_fast,
    clone_solution,
    neighbor_2opt,
    neighbor_relocate_intra,
    neighbor_swap_intra,
    route_distance,
    solution_total_distance,
)


# ---------------------------------------------------------------------------
# Utilitaires partagés
# ---------------------------------------------------------------------------

def _split_order_greedy_vrptw(order: Sequence[int], inst: VRPTWInstance) -> List[List[int]]:
    """
    Transforme une permutation (giant tour) de clients en une solution VRPTW
    100% faisable (capacité, fenêtres horaires, retour dépôt).
    """
    tm = inst.time_matrix
    dem = inst.demand
    rt = inst.ready_time
    dd = inst.due_date
    st = inst.service_time
    cap = inst.capacity
    depot_due = inst.depot_due

    routes: List[List[int]] = []
    cur_route: List[int] = []
    cur_node = 0
    cur_time = 0.0
    cur_load = 0.0

    for c in order:
        arr = cur_time + tm[cur_node, c]
        start = arr if arr > rt[c] else rt[c]
        end_t = start + st[c]
        feasible = (
            cur_load + dem[c] <= cap + 1e-9
            and start <= dd[c] + 1e-9
            and end_t + tm[c, 0] <= depot_due + 1e-9
        )
        if feasible:
            cur_route.append(c)
            cur_node = c
            cur_time = float(end_t)
            cur_load += float(dem[c])
        else:
            if cur_route:
                routes.append(cur_route)
            arr0 = tm[0, c]
            start0 = arr0 if arr0 > rt[c] else rt[c]
            cur_route = [c]
            cur_node = c
            cur_time = float(start0 + st[c])
            cur_load = float(dem[c])

    if cur_route:
        routes.append(cur_route)
    return routes


def _routes_to_order(routes: Sequence[Sequence[int]]) -> List[int]:
    """Concatène les tournées en une permutation (giant tour)."""
    order: List[int] = []
    for r in routes:
        order.extend(r)
    return order


# ---------------------------------------------------------------------------
# 1. RECUIT SIMULÉ (SA - Simulated Annealing)
# ---------------------------------------------------------------------------

def solve_simulated_annealing(
    inst: VRPTWInstance,
    initial_routes: Optional[Sequence[Sequence[int]]] = None,
    initial_temp: float = 200.0,
    min_temp: float = 0.1,
    alpha: float = 0.997,
    iterations_per_temp: int = 1,
    max_iterations: int = 8000,
    time_limit_s: float = 10.0,
    vehicle_penalty: float = 0.0,
    seed: int = 42,
) -> Dict:
    """
    Métaheuristique du Recuit Simulé (Simulated Annealing) pour le VRPTW :
    - Voisinages utilisés aléatoirement :
        1) Relocate inter-tournées (peut réduire le nombre de camions)
        2) Swap inter-tournées
        3) 2-opt intra-tournée
        4) Relocate intra-tournée
        5) Swap intra-tournée
    - Critère d'acceptation de Metropolis :
        * Si Δf <= 0 : toujours accepté
        * Si Δf > 0  : accepté avec probabilité exp(-Δf / T)
    - Refroidissement géométrique : T <- alpha * T
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    dm = inst.dist_matrix

    n = inst.n_customers
    if initial_routes is None:
        # Démarrer depuis la meilleure des deux heuristiques de base (NN vs Greedy EDD)
        nn_r = solve_nearest_neighbor(inst)["routes"]
        edd_r = solve_greedy_edd(inst)["routes"]
        d_nn = solution_total_distance(nn_r, dm)
        d_edd = solution_total_distance(edd_r, dm)
        curr_routes = clone_solution(edd_r if d_edd < d_nn else nn_r)
    else:
        curr_routes = clone_solution(initial_routes)

    curr_dists = [route_distance(r, dm) for r in curr_routes]
    curr_dist = sum(curr_dists)
    curr_obj = curr_dist + vehicle_penalty * len(curr_routes)

    best_routes = clone_solution(curr_routes)
    best_dist = curr_dist
    best_obj = curr_obj

    # Pour n > 30, cibler les voisins géographiques proches (liste de candidats)
    # afin d'obtenir un taux élevé de mouvements faisables sur 1000 clients !
    use_candidates = n > 30
    cand_lists = build_candidate_lists(inst, k=min(30, n)) if use_candidates else None

    r_of = [0] * (n + 1)
    p_of = [0] * (n + 1)

    def rebuild_pos() -> None:
        for ri, r in enumerate(curr_routes):
            for pi, c in enumerate(r):
                r_of[c] = ri
                p_of[c] = pi

    def update_route_pos(ri: int) -> None:
        for pi, c in enumerate(curr_routes[ri]):
            r_of[c] = ri
            p_of[c] = pi

    if use_candidates:
        rebuild_pos()

    temp = float(initial_temp)
    accepted_worse = 0
    accepted_better = 0
    feasible_moves = 0

    # Historique pour les courbes de convergence
    history_iter: List[int] = [0]
    history_best: List[float] = [best_dist]
    history_curr: List[float] = [curr_dist]
    history_temp: List[float] = [temp]
    log_every = max(1, max_iterations // 200)

    def try_accept(delta_obj: float, new_dist: float, new_obj: float, apply_fn) -> None:
        nonlocal curr_dist, curr_obj, best_dist, best_obj, best_routes
        nonlocal accepted_worse, accepted_better
        accept = False
        if delta_obj <= 1e-9:
            accept = True
            accepted_better += 1
        elif temp > 1e-9:
            prob = math.exp(-min(700.0, delta_obj / temp))
            if rng.random() < prob:
                accept = True
                accepted_worse += 1
        if accept:
            apply_fn()
            curr_dist = new_dist
            curr_obj = new_obj
            if curr_obj < best_obj - 1e-9 or (
                abs(curr_obj - best_obj) <= 1e-9 and curr_dist < best_dist - 1e-9
            ):
                best_dist = curr_dist
                best_obj = curr_obj
                best_routes = clone_solution(curr_routes)

    it = 0
    while it < max_iterations and temp >= min_temp and (time.perf_counter() - t0) < time_limit_s:
        for _ in range(iterations_per_temp):
            it += 1
            if it > max_iterations or (time.perf_counter() - t0) >= time_limit_s:
                break
            n_r = len(curr_routes)
            move_type = float(rng.random())

            if n_r >= 2 and move_type < 0.42:
                # 1) Relocate inter-tournées (ciblé par voisinage proche si n > 30)
                if use_candidates and cand_lists is not None:
                    node = int(rng.integers(1, n + 1))
                    r1 = r_of[node]
                    i1 = p_of[node]
                    nb = cand_lists[node][int(rng.integers(0, len(cand_lists[node])))]
                    r2 = r_of[nb]
                    if r2 == r1:
                        continue
                    ins = p_of[nb] + int(rng.integers(0, 2))
                else:
                    r1 = int(rng.integers(0, n_r))
                    r2 = int(rng.integers(0, n_r - 1))
                    if r2 >= r1:
                        r2 += 1
                    i1 = int(rng.integers(0, len(curr_routes[r1])))
                    ins = int(rng.integers(0, len(curr_routes[r2]) + 1))
                    node = curr_routes[r1][i1]

                route1, route2 = curr_routes[r1], curr_routes[r2]
                new_r1 = route1[:i1] + route1[i1 + 1 :]
                new_r2 = route2[:ins] + [node] + route2[ins:]
                ok2, d2 = check_route_fast(new_r2, inst)
                if ok2:
                    ok1, d1 = check_route_fast(new_r1, inst)
                    if ok1:
                        feasible_moves += 1
                        new_dist = curr_dist - curr_dists[r1] - curr_dists[r2] + d1 + d2
                        new_n_r = n_r - 1 if len(new_r1) == 0 else n_r
                        new_obj = new_dist + vehicle_penalty * new_n_r

                        def apply_reloc(r1=r1, r2=r2, new_r1=new_r1, new_r2=new_r2, d1=d1, d2=d2):
                            curr_routes[r2] = new_r2
                            curr_dists[r2] = d2
                            if new_r1:
                                curr_routes[r1] = new_r1
                                curr_dists[r1] = d1
                                if use_candidates:
                                    update_route_pos(r1)
                                    update_route_pos(r2)
                            else:
                                curr_routes.pop(r1)
                                curr_dists.pop(r1)
                                if use_candidates:
                                    rebuild_pos()

                        try_accept(new_obj - curr_obj, new_dist, new_obj, apply_reloc)

            elif n_r >= 2 and move_type < 0.72:
                # 2) Swap inter-tournées (ciblé par voisinage proche si n > 30)
                if use_candidates and cand_lists is not None:
                    c1 = int(rng.integers(1, n + 1))
                    r1 = r_of[c1]
                    i1 = p_of[c1]
                    c2 = cand_lists[c1][int(rng.integers(0, len(cand_lists[c1])))]
                    r2 = r_of[c2]
                    if r2 == r1:
                        continue
                    i2 = p_of[c2]
                else:
                    r1 = int(rng.integers(0, n_r))
                    r2 = int(rng.integers(0, n_r - 1))
                    if r2 >= r1:
                        r2 += 1
                    i1 = int(rng.integers(0, len(curr_routes[r1])))
                    i2 = int(rng.integers(0, len(curr_routes[r2])))

                route1, route2 = curr_routes[r1], curr_routes[r2]
                new_r1 = list(route1)
                new_r2 = list(route2)
                new_r1[i1], new_r2[i2] = new_r2[i2], new_r1[i1]
                ok1, d1 = check_route_fast(new_r1, inst)
                if ok1:
                    ok2, d2 = check_route_fast(new_r2, inst)
                    if ok2:
                        feasible_moves += 1
                        new_dist = curr_dist - curr_dists[r1] - curr_dists[r2] + d1 + d2
                        new_obj = new_dist + vehicle_penalty * n_r

                        def apply_swap(r1=r1, r2=r2, new_r1=new_r1, new_r2=new_r2, d1=d1, d2=d2):
                            curr_routes[r1] = new_r1
                            curr_dists[r1] = d1
                            curr_routes[r2] = new_r2
                            curr_dists[r2] = d2
                            if use_candidates:
                                n1 = new_r1[i1]
                                n2 = new_r2[i2]
                                r_of[n1], p_of[n1] = r1, i1
                                r_of[n2], p_of[n2] = r2, i2

                        try_accept(new_obj - curr_obj, new_dist, new_obj, apply_swap)

            elif move_type < 0.86:
                # 3) 2-opt intra-tournée
                r1 = int(rng.integers(0, n_r))
                route1 = curr_routes[r1]
                if len(route1) >= 2:
                    i = int(rng.integers(0, len(route1) - 1))
                    j = int(rng.integers(i + 1, len(route1)))
                    new_r1 = neighbor_2opt(route1, i, j)
                    ok1, d1 = check_route_fast(new_r1, inst)
                    if ok1:
                        feasible_moves += 1
                        new_dist = curr_dist - curr_dists[r1] + d1
                        new_obj = new_dist + vehicle_penalty * n_r

                        def apply_2opt(r1=r1, new_r1=new_r1, d1=d1):
                            curr_routes[r1] = new_r1
                            curr_dists[r1] = d1
                            if use_candidates:
                                update_route_pos(r1)

                        try_accept(new_obj - curr_obj, new_dist, new_obj, apply_2opt)

            elif move_type < 0.94:
                # 4) Relocate intra-tournée
                r1 = int(rng.integers(0, n_r))
                route1 = curr_routes[r1]
                if len(route1) >= 2:
                    i = int(rng.integers(0, len(route1)))
                    j = int(rng.integers(0, len(route1) - 1))
                    if j >= i:
                        j += 1
                    new_r1 = neighbor_relocate_intra(route1, i, j)
                    ok1, d1 = check_route_fast(new_r1, inst)
                    if ok1:
                        feasible_moves += 1
                        new_dist = curr_dist - curr_dists[r1] + d1
                        new_obj = new_dist + vehicle_penalty * n_r

                        def apply_ri(r1=r1, new_r1=new_r1, d1=d1):
                            curr_routes[r1] = new_r1
                            curr_dists[r1] = d1
                            if use_candidates:
                                update_route_pos(r1)

                        try_accept(new_obj - curr_obj, new_dist, new_obj, apply_ri)

            else:
                # 5) Swap intra-tournée
                r1 = int(rng.integers(0, n_r))
                route1 = curr_routes[r1]
                if len(route1) >= 2:
                    i = int(rng.integers(0, len(route1) - 1))
                    j = int(rng.integers(i + 1, len(route1)))
                    new_r1 = neighbor_swap_intra(route1, i, j)
                    ok1, d1 = check_route_fast(new_r1, inst)
                    if ok1:
                        feasible_moves += 1
                        new_dist = curr_dist - curr_dists[r1] + d1
                        new_obj = new_dist + vehicle_penalty * n_r

                        def apply_si(r1=r1, new_r1=new_r1, d1=d1):
                            curr_routes[r1] = new_r1
                            curr_dists[r1] = d1
                            if use_candidates:
                                update_route_pos(r1)

                        try_accept(new_obj - curr_obj, new_dist, new_obj, apply_si)

            if it % log_every == 0:
                history_iter.append(it)
                history_best.append(best_dist)
                history_curr.append(curr_dist)
                history_temp.append(temp)

        temp *= alpha

    # Toujours enregistrer le point final
    if history_iter[-1] != it:
        history_iter.append(it)
        history_best.append(best_dist)
        history_curr.append(curr_dist)
        history_temp.append(temp)

    elapsed = time.perf_counter() - t0
    return {
        "method": "Recuit Simulé (SA)",
        "routes": best_routes,
        "distance": best_dist,
        "num_vehicles": len(best_routes),
        "time_s": elapsed,
        "iterations": it,
        "feasible_moves": feasible_moves,
        "accepted_better": accepted_better,
        "accepted_worse": accepted_worse,
        "history": {
            "iteration": history_iter,
            "best": history_best,
            "current": history_curr,
            "temperature": history_temp,
        },
    }


# ---------------------------------------------------------------------------
# 2. ALGORITHME GÉNÉTIQUE (GA - Genetic Algorithm, Cours p. 13)
# ---------------------------------------------------------------------------

def _order_crossover_ox(p1: List[int], p2: List[int], rng: np.random.Generator) -> List[int]:
    """Croisement OX (Order Crossover) préservant l'ordre relatif des clients."""
    n = len(p1)
    if n < 2:
        return list(p1)
    a = int(rng.integers(0, n))
    b = int(rng.integers(0, n))
    if a > b:
        a, b = b, a
    child = [-1] * n
    child[a : b + 1] = p1[a : b + 1]
    in_child = set(child[a : b + 1])
    pos = (b + 1) % n
    for gene in p2[b + 1 :] + p2[: b + 1]:
        if gene not in in_child:
            child[pos] = gene
            pos = (pos + 1) % n
    return child


def solve_genetic_algorithm(
    inst: VRPTWInstance,
    pop_size: int = 30,
    generations: int = 80,
    crossover_rate: float = 0.85,
    mutation_rate: float = 0.25,
    elite_size: int = 3,
    time_limit_s: float = 15.0,
    polish_best_2opt: bool = True,
    seed: int = 42,
) -> Dict:
    """
    Algorithme Génétique (GA) pour le VRPTW (mentionné page 13 du cours) :
    - Représentation : chromosome = permutation complète des clients (giant tour).
    - Décodage       : découpage glouton respectant 100% des contraintes VRPTW.
    - Population     : initialisée avec NN, Greedy EDD, variantes NN aléatoires (GRASP)
                       et permutations triées par fenêtre horaire bruitée.
    - Opérateurs     : Sélection par tournoi, Croisement OX, Mutation (swap/inversion),
                       Élitisme + raffinement 2-opt final sur le meilleur individu.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    dm = inst.dist_matrix
    n = inst.n_customers

    def evaluate_chrom(chrom: List[int]) -> Tuple[float, List[List[int]]]:
        routes = _split_order_greedy_vrptw(chrom, inst)
        dist = solution_total_distance(routes, dm)
        return dist, routes

    # Population initiale diversifiée
    population: List[List[int]] = []
    nn_sol = solve_nearest_neighbor(inst)["routes"]
    population.append(_routes_to_order(nn_sol))

    if pop_size >= 2:
        edd_sol = solve_greedy_edd(inst)["routes"]
        population.append(_routes_to_order(edd_sol))

    if pop_size >= 3 and n <= 200:
        nn_urg = solve_nearest_neighbor(inst, urgency_weight=0.25)["routes"]
        population.append(_routes_to_order(nn_urg))

    # Compléter la population avec des permutations intelligentes / aléatoires
    base_edd = sorted(range(1, n + 1), key=lambda c: inst.due_date[c])
    while len(population) < pop_size:
        r_choice = len(population) % 3
        if r_choice == 0:
            # Perturbation locale d'une bonne solution (NN)
            chrom = list(population[0])
            swaps = max(2, n // 20)
            for _ in range(swaps):
                i, j = rng.integers(0, n, size=2)
                chrom[i], chrom[j] = chrom[j], chrom[i]
            population.append(chrom)
        elif r_choice == 1:
            # Tri par échéance bruité
            noise = rng.normal(0.0, max(1.0, float(np.std(inst.due_date[1:]) * 0.15)), size=n)
            idx_order = np.argsort(inst.due_date[base_edd] + noise)
            population.append([base_edd[i] for i in idx_order])
        else:
            # Permutation basée sur NN aléatoire (GRASP rapide pour petit n)
            if n <= 150:
                grasp = solve_nearest_neighbor(inst, urgency_weight=0.1, rcl_size=4, rng=rng)["routes"]
                population.append(_routes_to_order(grasp))
            else:
                # Segment aléatoire inversé depuis NN
                chrom = list(population[0])
                a, b = sorted(rng.integers(0, n, size=2))
                chrom[a : b + 1] = chrom[a : b + 1][::-1]
                population.append(chrom)

    # Évaluation initiale
    fitnesses = []
    best_dist = float("inf")
    best_routes: List[List[int]] = []
    best_chrom: List[int] = list(population[0])

    for chrom in population:
        d, routes = evaluate_chrom(chrom)
        fitnesses.append(d)
        if d < best_dist:
            best_dist = d
            best_routes = routes
            best_chrom = list(chrom)

    history_gen = [0]
    history_best = [best_dist]
    history_avg = [float(np.mean(fitnesses))]

    def tournament_select(k: int = 3) -> List[int]:
        idxs = rng.integers(0, len(population), size=k)
        winner = min(idxs, key=lambda idx: fitnesses[idx])
        return population[winner]

    gen_done = 0
    for gen in range(1, generations + 1):
        if (time.perf_counter() - t0) >= time_limit_s:
            break
        gen_done = gen

        # Élitisme
        order_idx = np.argsort(fitnesses)
        new_pop: List[List[int]] = [list(population[i]) for i in order_idx[:elite_size]]

        # Reproduction
        while len(new_pop) < pop_size:
            p1 = tournament_select(3)
            p2 = tournament_select(3)
            if rng.random() < crossover_rate:
                child = _order_crossover_ox(p1, p2, rng)
            else:
                child = list(p1)

            # Mutation : inversion de segment ou échange de deux gènes
            if rng.random() < mutation_rate and n >= 2:
                if rng.random() < 0.5:
                    i, j = sorted(rng.integers(0, n, size=2))
                    child[i : j + 1] = child[i : j + 1][::-1]
                else:
                    i, j = rng.integers(0, n, size=2)
                    child[i], child[j] = child[j], child[i]

            new_pop.append(child)

        population = new_pop
        fitnesses = []
        for chrom in population:
            d, routes = evaluate_chrom(chrom)
            fitnesses.append(d)
            if d < best_dist - 1e-9:
                best_dist = d
                best_routes = routes
                best_chrom = list(chrom)

        history_gen.append(gen)
        history_best.append(best_dist)
        history_avg.append(float(np.mean(fitnesses)))

    # Optionnel : léger raffinement 2-opt sur chaque tournée de la meilleure solution GA
    if polish_best_2opt and best_routes:
        polished_routes = []
        polished_d = 0.0
        for r in best_routes:
            pr, pd = improve_route_2opt(r, inst, max_passes=15)
            polished_routes.append(pr)
            polished_d += pd
        if polished_d < best_dist - 1e-9:
            best_routes = polished_routes
            best_dist = polished_d
            history_best[-1] = best_dist

    elapsed = time.perf_counter() - t0
    return {
        "method": "Algorithme Génétique (GA)",
        "routes": best_routes,
        "distance": best_dist,
        "num_vehicles": len(best_routes),
        "time_s": elapsed,
        "generations": gen_done,
        "history": {
            "generation": history_gen,
            "best": history_best,
            "average": history_avg,
        },
    }


# ---------------------------------------------------------------------------
# 3. COLONIES DE FOURMIS (ACO - Ant Colony Optimization, Cours p. 13)
# ---------------------------------------------------------------------------

def solve_ant_colony(
    inst: VRPTWInstance,
    n_ants: int = 12,
    n_iterations: int = 40,
    alpha_pher: float = 1.0,
    beta_heur: float = 3.0,
    evaporation: float = 0.2,
    candidate_k: int = 25,
    time_limit_s: float = 15.0,
    polish_best_2opt: bool = True,
    seed: int = 42,
) -> Dict:
    """
    Algorithme des Colonies de Fourmis (ACO) pour le VRPTW (mentionné page 13 du cours) :
    - Chaque fourmi construit une solution complète en choisissant le prochain client
      faisable avec probabilité proportionnelle à : (τ_ij)^alpha * (η_ij)^beta.
    - Utilise des listes de candidats (k voisins les plus proches) pour passer à l'échelle n=1000.
    - Évaporation des phéromones + dépôt élitiste par la meilleure fourmi globale.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n = inst.n_customers
    N = n + 1
    dm = inst.dist_matrix
    tm = inst.time_matrix
    dem = inst.demand
    rt = inst.ready_time
    dd = inst.due_date
    st = inst.service_time
    cap = inst.capacity
    depot_due = inst.depot_due

    # Initialisation des phéromones à partir de la solution Nearest Neighbor
    nn_res = solve_nearest_neighbor(inst)
    best_routes = nn_res["routes"]
    best_dist = nn_res["distance"]
    tau0 = 1.0 / max(1.0, best_dist)
    pheromone = np.full((N, N), tau0, dtype=np.float64)

    # Attractivité heuristique η_ij = 1 / (d_ij + eps)
    eta = 1.0 / (dm + 1e-3)
    np.fill_diagonal(eta, 0.0)

    cand_lists = build_candidate_lists(inst, k=candidate_k)

    history_iter = [0]
    history_best = [best_dist]
    history_iter_best = [best_dist]

    def build_ant_solution() -> Tuple[List[List[int]], float]:
        unvisited = set(range(1, n + 1))
        routes: List[List[int]] = []

        while unvisited:
            route: List[int] = []
            cur = 0
            cur_time = 0.0
            cur_load = 0.0

            while True:
                # 1) Chercher d'abord parmi les candidats proches (rapide sur n=1000)
                feas = []
                for c in cand_lists[cur]:
                    if c not in unvisited:
                        continue
                    if cur_load + dem[c] > cap + 1e-9:
                        continue
                    arr = cur_time + tm[cur, c]
                    start = arr if arr > rt[c] else rt[c]
                    if start > dd[c] + 1e-9:
                        continue
                    end_t = start + st[c]
                    if end_t + tm[c, 0] > depot_due + 1e-9:
                        continue
                    feas.append((c, end_t))

                # 2) Fallback : si aucun candidat proche n'est faisable, scanner tous les restants
                if not feas:
                    best_fb = None
                    best_fb_d = float("inf")
                    for c in unvisited:
                        if cur_load + dem[c] > cap + 1e-9:
                            continue
                        arr = cur_time + tm[cur, c]
                        start = arr if arr > rt[c] else rt[c]
                        if start > dd[c] + 1e-9:
                            continue
                        end_t = start + st[c]
                        if end_t + tm[c, 0] > depot_due + 1e-9:
                            continue
                        if dm[cur, c] < best_fb_d:
                            best_fb_d = float(dm[cur, c])
                            best_fb = (c, end_t)
                    if best_fb is None:
                        break
                    chosen, new_t = best_fb
                else:
                    # Tirage probabiliste selon phéromones & heuristique
                    weights = np.empty(len(feas), dtype=np.float64)
                    for idx, (c, _) in enumerate(feas):
                        weights[idx] = (pheromone[cur, c] ** alpha_pher) * (eta[cur, c] ** beta_heur)
                    w_sum = weights.sum()
                    if w_sum <= 0 or not np.isfinite(w_sum):
                        pick = int(rng.integers(0, len(feas)))
                    else:
                        probs = weights / w_sum
                        pick = int(rng.choice(len(feas), p=probs))
                    chosen, new_t = feas[pick]

                route.append(chosen)
                unvisited.remove(chosen)
                cur = chosen
                cur_time = float(new_t)
                cur_load += float(dem[chosen])

            if not route:
                c = next(iter(unvisited))
                route = [c]
                unvisited.remove(c)
            routes.append(route)

        dist = solution_total_distance(routes, dm)
        return routes, dist

    def deposit(routes: Sequence[Sequence[int]], dist: float, weight: float = 1.0) -> None:
        if dist <= 0:
            return
        delta = weight / dist
        for r in routes:
            prev = 0
            for c in r:
                pheromone[prev, c] += delta
                prev = c
            pheromone[prev, 0] += delta

    iters_done = 0
    for it in range(1, n_iterations + 1):
        if (time.perf_counter() - t0) >= time_limit_s:
            break
        iters_done = it
        iter_best_dist = float("inf")
        iter_best_routes: List[List[int]] = []

        for _ in range(n_ants):
            if (time.perf_counter() - t0) >= time_limit_s:
                break
            r_ant, d_ant = build_ant_solution()
            if d_ant < iter_best_dist:
                iter_best_dist = d_ant
                iter_best_routes = r_ant

        if iter_best_routes and iter_best_dist < best_dist - 1e-9:
            best_dist = iter_best_dist
            best_routes = clone_solution(iter_best_routes)

        # Évaporation + renforcement (fourmi de l'itération + meilleure globale)
        pheromone *= (1.0 - evaporation)
        if iter_best_routes:
            deposit(iter_best_routes, iter_best_dist, weight=1.0)
        deposit(best_routes, best_dist, weight=2.0)

        # Bornes numériques (évite la stagnation prématurée)
        np.clip(pheromone, tau0 * 0.05, tau0 * 20.0, out=pheromone)

        history_iter.append(it)
        history_best.append(best_dist)
        history_iter_best.append(iter_best_dist if iter_best_routes else best_dist)

    if polish_best_2opt and best_routes:
        polished_routes = []
        polished_d = 0.0
        for r in best_routes:
            pr, pd = improve_route_2opt(r, inst, max_passes=15)
            polished_routes.append(pr)
            polished_d += pd
        if polished_d < best_dist - 1e-9:
            best_routes = polished_routes
            best_dist = polished_d
            history_best[-1] = best_dist

    elapsed = time.perf_counter() - t0
    return {
        "method": "Colonies de Fourmis (ACO)",
        "routes": best_routes,
        "distance": best_dist,
        "num_vehicles": len(best_routes),
        "time_s": elapsed,
        "iterations": iters_done,
        "history": {
            "iteration": history_iter,
            "best": history_best,
            "iter_best": history_iter_best,
        },
    }
