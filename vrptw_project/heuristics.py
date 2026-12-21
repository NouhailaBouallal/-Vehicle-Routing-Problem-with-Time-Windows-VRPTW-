# -*- coding: utf-8 -*-
"""
heuristics.py
=============
Implémentation des HEURISTIQUES vues dans le cours (pages 13-15, 17, 19-20)
et dans la présentation PPTX (slides 12-14) :

1. Algorithme Glouton (Greedy - échéance / Earliest Due Date)
   -> Suit EXACTEMENT la structure vue à la page 20 du cours :
        def glouton(elements):
            solution = []
            while elements:
                x = meilleur_choix(elements)
                if est_valide(x, solution):
                    solution.append(x)
                elements.remove(x)
            return solution
2. Plus Proche Voisin (Nearest Neighbor - NN)
3. Recherche Locale : 2-opt (intra-tournée, PPTX)
4. Recherche Locale Complète : 2-opt + Relocate + Swap (intra & inter-tournées)
   -> Avec gestion des listes de candidats pour rester rapide sur n = 1000 clients.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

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
# 1. ALGORITHME GLOUTON — ÉCHÉANCE (structure exacte du cours p. 20)
# ---------------------------------------------------------------------------

def solve_greedy_edd(inst: VRPTWInstance) -> Dict:
    """
    Heuristique Gloutonne par échéance (Earliest Due Date - EDD).
    Chaque camion sélectionne le client faisable ayant la date limite
    (due_date = b_i) la plus urgente.
    Structure fidèle à l'algorithme glouton du cours (page 20).
    """
    t0 = time.perf_counter()
    dd = inst.due_date
    rt = inst.ready_time
    st = inst.service_time
    dem = inst.demand
    tm = inst.time_matrix
    cap = inst.capacity
    depot_due = inst.depot_due

    unvisited = list(range(1, inst.n_customers + 1))
    routes: List[List[int]] = []

    def meilleur_choix(elements: List[int]) -> int:
        """Retourne le client ayant la fenêtre horaire la plus urgente (min b_i)."""
        return min(elements, key=lambda c: (dd[c], rt[c]))

    def est_valide(c: int, cur_node: int, cur_time: float, cur_load: float) -> Tuple[bool, float]:
        """Vérifie capacité, fenêtre horaire [a_i, b_i] et retour dépôt."""
        if cur_load + dem[c] > cap + 1e-9:
            return False, cur_time
        arr = cur_time + tm[cur_node, c]
        start = arr if arr > rt[c] else rt[c]
        if start > dd[c] + 1e-9:
            return False, cur_time
        end_t = start + st[c]
        if end_t + tm[c, 0] > depot_due + 1e-9:
            return False, cur_time
        return True, float(end_t)

    while unvisited:
        route: List[int] = []
        cur_node = 0
        cur_time = 0.0
        cur_load = 0.0

        # Trier les candidats restants une fois par tournée pour rapidité sur n=1000
        candidates = sorted(unvisited, key=lambda c: (dd[c], rt[c]))
        remaining_after: List[int] = []

        for x in candidates:
            ok, new_t = est_valide(x, cur_node, cur_time, cur_load)
            if ok:
                route.append(x)
                cur_node = x
                cur_time = new_t
                cur_load += float(dem[x])
            else:
                remaining_after.append(x)

        if not route:
            # Sécurité (ne devrait jamais arriver sur des instances valides)
            x = meilleur_choix(unvisited)
            route = [x]
            remaining_after = [c for c in unvisited if c != x]

        routes.append(route)
        unvisited = remaining_after

    elapsed = time.perf_counter() - t0
    dist = solution_total_distance(routes, inst.dist_matrix)
    return {
        "method": "Greedy (EDD)",
        "routes": routes,
        "distance": dist,
        "num_vehicles": len(routes),
        "time_s": elapsed,
    }


# ---------------------------------------------------------------------------
# 2. PLUS PROCHE VOISIN (Nearest Neighbor - NN)
# ---------------------------------------------------------------------------

def solve_nearest_neighbor(
    inst: VRPTWInstance,
    urgency_weight: float = 0.0,
    rcl_size: int = 1,
    rng: Optional[np.random.Generator] = None,
) -> Dict:
    """
    Heuristique du Plus Proche Voisin (Nearest Neighbor) adaptée au VRPTW.
    - Part du dépôt, choisit à chaque étape le client faisable le plus proche.
    - urgency_weight > 0 : compromis distance / urgence horaire.
    - rcl_size > 1 : variante aléatoire (GRASP) pour diversifier la population du GA.
    """
    t0 = time.perf_counter()
    dm = inst.dist_matrix
    tm = inst.time_matrix
    dem = inst.demand
    rt = inst.ready_time
    dd = inst.due_date
    st = inst.service_time
    cap = inst.capacity
    depot_due = inst.depot_due

    unvisited = set(range(1, inst.n_customers + 1))
    routes: List[List[int]] = []

    while unvisited:
        route: List[int] = []
        cur_node = 0
        cur_time = 0.0
        cur_load = 0.0

        while True:
            feasible_cands = []
            for c in unvisited:
                if cur_load + dem[c] > cap + 1e-9:
                    continue
                arr = cur_time + tm[cur_node, c]
                start = arr if arr > rt[c] else rt[c]
                if start > dd[c] + 1e-9:
                    continue
                end_t = start + st[c]
                if end_t + tm[c, 0] > depot_due + 1e-9:
                    continue
                wait = max(0.0, rt[c] - arr)
                urgency = dd[c] - arr
                if urgency_weight > 0.0:
                    score = dm[cur_node, c] + urgency_weight * (0.5 * wait + 0.5 * urgency)
                else:
                    score = dm[cur_node, c]
                feasible_cands.append((score, c, end_t))

            if not feasible_cands:
                break

            if rcl_size > 1 and rng is not None:
                feasible_cands.sort(key=lambda x: x[0])
                k = min(rcl_size, len(feasible_cands))
                pick = int(rng.integers(0, k))
                _, chosen, new_t = feasible_cands[pick]
            else:
                _, chosen, new_t = min(feasible_cands, key=lambda x: x[0])

            route.append(chosen)
            unvisited.remove(chosen)
            cur_load += float(dem[chosen])
            cur_time = float(new_t)
            cur_node = chosen

        if not route:
            # Sécurité
            c = next(iter(unvisited))
            route = [c]
            unvisited.remove(c)
        routes.append(route)

    elapsed = time.perf_counter() - t0
    dist = solution_total_distance(routes, dm)
    return {
        "method": "Nearest Neighbor (NN)",
        "routes": routes,
        "distance": dist,
        "num_vehicles": len(routes),
        "time_s": elapsed,
    }


# ---------------------------------------------------------------------------
# 3. RECHERCHE LOCALE 2-OPT (intra-tournée, PPTX)
# ---------------------------------------------------------------------------

def improve_route_2opt(route: List[int], inst: VRPTWInstance, max_passes: int = 50) -> Tuple[List[int], float]:
    """
    Applique l'opérateur de voisinage 2-opt (inversion de segment) sur une tournée
    tant qu'il existe une amélioration faisable réduisant la distance.
    """
    dm = inst.dist_matrix
    best_r = list(route)
    m = len(best_r)
    if m < 2:
        return best_r, route_distance(best_r, dm)

    best_d = route_distance(best_r, dm)
    passes = 0
    improved = True

    while improved and passes < max_passes:
        improved = False
        passes += 1
        for i in range(m - 1):
            prev_i = 0 if i == 0 else best_r[i - 1]
            node_i = best_r[i]
            d_prev_i = dm[prev_i, node_i]
            for j in range(i + 1, m):
                node_j = best_r[j]
                next_j = 0 if j == m - 1 else best_r[j + 1]
                # Filtre rapide (delta distance si arêtes symétriques)
                delta = (dm[prev_i, node_j] + dm[node_i, next_j]) - (d_prev_i + dm[node_j, next_j])
                if delta < -1e-7:
                    cand = neighbor_2opt(best_r, i, j)
                    ok, cand_d = check_route_fast(cand, inst)
                    if ok and cand_d < best_d - 1e-7:
                        best_r = cand
                        best_d = cand_d
                        improved = True
                        break
            if improved:
                break

    return best_r, best_d


def solve_local_search_2opt(
    inst: VRPTWInstance,
    initial_routes: Optional[Sequence[Sequence[int]]] = None,
    max_passes: int = 50,
    method_name: str = "NN + 2-opt",
) -> Dict:
    """
    Recherche locale 2-opt (cf. PPTX : amélioration de Nearest Neighbor par 2-opt).
    """
    t0 = time.perf_counter()
    if initial_routes is None:
        base = solve_nearest_neighbor(inst)
        routes = base["routes"]
    else:
        routes = clone_solution(initial_routes)

    new_routes = []
    total_d = 0.0
    for r in routes:
        imp_r, imp_d = improve_route_2opt(r, inst, max_passes=max_passes)
        new_routes.append(imp_r)
        total_d += imp_d

    elapsed = time.perf_counter() - t0
    return {
        "method": method_name,
        "routes": new_routes,
        "distance": total_d,
        "num_vehicles": len(new_routes),
        "time_s": elapsed,
    }


# ---------------------------------------------------------------------------
# 4. RECHERCHE LOCALE COMPLÈTE (2-opt + Relocate + Swap intra & inter-tournées)
# ---------------------------------------------------------------------------

def solve_local_search_full(
    inst: VRPTWInstance,
    initial_routes: Optional[Sequence[Sequence[int]]] = None,
    max_iterations: int = 300,
    candidate_k: int = 25,
    time_limit_s: float = 5.0,
    method_name: str = "Recherche Locale (2-opt + Relocate + Swap)",
) -> Dict:
    """
    Descente de recherche locale multi-voisinage (intra et inter-tournées) :
    - 2-opt intra-tournée
    - Relocate inter-tournées (peut aussi vider un camion et réduire la flotte !)
    - Swap inter-tournées (échange de 2 clients entre deux camions)
    Utilise une liste de candidats des k plus proches voisins pour passer à l'échelle n=1000.
    S'arrête à un MINIMUM LOCAL (limite des heuristiques décrite page 14 du cours).
    """
    t0 = time.perf_counter()
    dm = inst.dist_matrix

    if initial_routes is None:
        routes = solve_nearest_neighbor(inst)["routes"]
    else:
        routes = clone_solution(initial_routes)

    # Optimisation 2-opt initiale sur chaque tournée
    for r_idx in range(len(routes)):
        routes[r_idx], _ = improve_route_2opt(routes[r_idx], inst, max_passes=15)

    # Maintenir la position (route_idx, pos) de chaque client pour accès O(1)
    n = inst.n_customers
    cand_lists = build_candidate_lists(inst, k=candidate_k)
    route_dists = [route_distance(r, dm) for r in routes]

    def rebuild_pos() -> Tuple[List[int], List[int]]:
        r_of = [0] * (n + 1)
        p_of = [0] * (n + 1)
        for ri, r in enumerate(routes):
            for pi, c in enumerate(r):
                r_of[c] = ri
                p_of[c] = pi
        return r_of, p_of

    r_of, p_of = rebuild_pos()
    improvements = 0

    for _it in range(max_iterations):
        if (time.perf_counter() - t0) > time_limit_s:
            break
        improved_any = False

        # --- Voisinage 1 : Relocate (déplacer un client c près d'un de ses voisins proches) ---
        for c in range(1, n + 1):
            if (time.perf_counter() - t0) > time_limit_s:
                break
            r1 = r_of[c]
            p1 = p_of[c]
            route1 = routes[r1]
            if p1 >= len(route1) or route1[p1] != c:
                continue

            best_gain = -1e-7
            best_move = None

            # Gain au retrait de c dans route1
            prev1 = 0 if p1 == 0 else route1[p1 - 1]
            next1 = 0 if p1 == len(route1) - 1 else route1[p1 + 1]
            rem_delta = dm[prev1, next1] - dm[prev1, c] - dm[c, next1]

            checked_targets = set()
            for nb in cand_lists[c]:
                r2 = r_of[nb]
                p2 = p_of[nb]
                route2 = routes[r2]
                if r2 == r1:
                    continue
                # Essayer d'insérer c juste avant ou juste après nb
                for ins_pos in (p2, p2 + 1):
                    key = (r2, ins_pos)
                    if key in checked_targets or ins_pos > len(route2):
                        continue
                    checked_targets.add(key)
                    prev2 = 0 if ins_pos == 0 else route2[ins_pos - 1]
                    next2 = 0 if ins_pos == len(route2) else route2[ins_pos]
                    ins_delta = dm[prev2, c] + dm[c, next2] - dm[prev2, next2]
                    gain = rem_delta + ins_delta
                    if gain < best_gain:
                        new_r2 = route2[:ins_pos] + [c] + route2[ins_pos:]
                        ok2, d2 = check_route_fast(new_r2, inst)
                        if ok2:
                            new_r1 = route1[:p1] + route1[p1 + 1 :]
                            ok1, d1 = check_route_fast(new_r1, inst)
                            if ok1 and (d1 + d2 - route_dists[r1] - route_dists[r2]) < best_gain:
                                best_gain = d1 + d2 - route_dists[r1] - route_dists[r2]
                                best_move = (r1, p1, r2, ins_pos, new_r1, d1, new_r2, d2)

            if best_move is not None:
                r1, p1, r2, ins_pos, new_r1, d1, new_r2, d2 = best_move
                routes[r1] = new_r1
                route_dists[r1] = d1
                routes[r2] = new_r2
                route_dists[r2] = d2
                # Mettre à jour les positions de r1 et r2
                for pi, node in enumerate(new_r1):
                    r_of[node] = r1
                    p_of[node] = pi
                for pi, node in enumerate(new_r2):
                    r_of[node] = r2
                    p_of[node] = pi
                improvements += 1
                improved_any = True

        # --- Voisinage 2 : Swap inter-tournées (échanger c et un voisin proche nb) ---
        if not improved_any and (time.perf_counter() - t0) <= time_limit_s:
            for c in range(1, n + 1):
                if (time.perf_counter() - t0) > time_limit_s:
                    break
                r1 = r_of[c]
                p1 = p_of[c]
                route1 = routes[r1]
                if not route1 or p1 >= len(route1) or route1[p1] != c:
                    continue
                prev1 = 0 if p1 == 0 else route1[p1 - 1]
                next1 = 0 if p1 == len(route1) - 1 else route1[p1 + 1]

                best_gain = -1e-7
                best_swap = None

                for nb in cand_lists[c]:
                    r2 = r_of[nb]
                    if r2 == r1:
                        continue
                    p2 = p_of[nb]
                    route2 = routes[r2]
                    if not route2 or p2 >= len(route2) or route2[p2] != nb:
                        continue
                    prev2 = 0 if p2 == 0 else route2[p2 - 1]
                    next2 = 0 if p2 == len(route2) - 1 else route2[p2 + 1]
                    delta = (
                        dm[prev1, nb] + dm[nb, next1] + dm[prev2, c] + dm[c, next2]
                        - dm[prev1, c] - dm[c, next1] - dm[prev2, nb] - dm[nb, next2]
                    )
                    if delta < best_gain:
                        new_r1 = list(route1)
                        new_r2 = list(route2)
                        new_r1[p1] = nb
                        new_r2[p2] = c
                        ok1, d1 = check_route_fast(new_r1, inst)
                        if ok1:
                            ok2, d2 = check_route_fast(new_r2, inst)
                            if ok2:
                                best_gain = delta
                                best_swap = (r1, p1, r2, p2, nb, c, new_r1, d1, new_r2, d2)

                if best_swap is not None:
                    r1, p1, r2, p2, nb, c_node, new_r1, d1, new_r2, d2 = best_swap
                    routes[r1] = new_r1
                    route_dists[r1] = d1
                    routes[r2] = new_r2
                    route_dists[r2] = d2
                    r_of[nb], p_of[nb] = r1, p1
                    r_of[c_node], p_of[c_node] = r2, p2
                    improvements += 1
                    improved_any = True

        # --- Voisinage 3 : Nettoyer les tournées vides + 2-opt rapide ---
        if improved_any:
            non_empty = [(r, d) for r, d in zip(routes, route_dists) if r]
            if len(non_empty) < len(routes):
                routes = [x[0] for x in non_empty]
                route_dists = [x[1] for x in non_empty]
                r_of, p_of = rebuild_pos()
            for r_idx in range(len(routes)):
                routes[r_idx], route_dists[r_idx] = improve_route_2opt(routes[r_idx], inst, max_passes=5)
                for pi, node in enumerate(routes[r_idx]):
                    r_of[node] = r_idx
                    p_of[node] = pi
        else:
            break

    routes = [r for r in routes if r]
    elapsed = time.perf_counter() - t0
    total_d = solution_total_distance(routes, dm)
    return {
        "method": method_name,
        "routes": routes,
        "distance": total_d,
        "num_vehicles": len(routes),
        "improvements": improvements,
        "time_s": elapsed,
    }
