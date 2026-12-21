# -*- coding: utf-8 -*-
"""
exact_methods.py
================
Implémentation des MÉTHODES EXACTES vues dans le cours (pages 9 à 12) :
1. Force Brute (Brute Force)           -> énumération complète, O(n!)
2. Branch & Bound (Séparation & Éval.) -> arbre + élagage par borne inférieure
3. Programmation Dynamique (DP)        -> Held-Karp avec mémoïsation par masque binaire
4. PLNE / MILP (HiGHS via SciPy)       -> formulation mathématique exacte de la PPTX (slide 8)

IMPORTANT :
Toutes ces méthodes garantissent l'OPTIMUM GLOBAL (minimum global du cours).
Comme expliqué dans le cours (page 7) :
    "Quand le problème est trop grand, les algorithmes exacts mettent des années."
Elles doivent donc être exécutées sur des sous-instances de petite taille
(ex. n = 5 à 10 clients extraits des données réelles Homberger, ou l'exemple PPTX à 8 clients).
"""

from __future__ import annotations

import itertools
import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import LinearConstraint, milp, Bounds
from scipy.sparse import lil_matrix

from vrptw_core import (
    VRPTWInstance,
    check_route_fast,
    route_distance,
)


def _split_giant_tour_dp_exact(
    perm: Tuple[int, ...],
    inst: VRPTWInstance,
) -> Tuple[float, List[List[int]]]:
    """
    Découpage optimal (algorithme de Prins / DP linéaire sur une permutation)
    d'une séquence de clients en tournées faisables VRPTW minimisant la distance.
    """
    n = len(perm)
    INF = float("inf")
    dp = [INF] * (n + 1)
    prev_idx = [-1] * (n + 1)
    dp[0] = 0.0

    dm = inst.dist_matrix
    tm = inst.time_matrix
    dem = inst.demand
    rt = inst.ready_time
    dd = inst.due_date
    st = inst.service_time
    cap = inst.capacity
    depot_due = inst.depot_due

    for i in range(n):
        if dp[i] >= INF:
            continue
        load = 0.0
        t = 0.0
        dist_in = 0.0
        last = 0
        for j in range(i, n):
            c = perm[j]
            load += dem[c]
            if load > cap + 1e-9:
                break
            dist_in += dm[last, c]
            t += tm[last, c]
            if t < rt[c]:
                t = rt[c]
            if t > dd[c] + 1e-9:
                break
            t += st[c]
            last = c
            ret_t = t + tm[last, 0]
            if ret_t <= depot_due + 1e-9:
                cost = dp[i] + dist_in + dm[last, 0]
                if cost < dp[j + 1]:
                    dp[j + 1] = cost
                    prev_idx[j + 1] = i

    if dp[n] >= INF:
        return INF, []

    routes = []
    cur = n
    while cur > 0:
        p = prev_idx[cur]
        routes.append(list(perm[p:cur]))
        cur = p
    routes.reverse()
    return dp[n], routes


# ---------------------------------------------------------------------------
# 1. FORCE BRUTE (Brute Force)
# ---------------------------------------------------------------------------

def solve_brute_force(
    inst: VRPTWInstance,
    max_n: int = 8,
    time_limit_s: float = 30.0,
) -> Dict:
    """
    Force Brute : teste toutes les permutations possibles des clients (n!),
    et pour chaque permutation calcule le découpage optimal en tournées faisables.
    Garantit l'optimum global si n <= max_n et time_limit_s non dépassé.
    """
    n = inst.n_customers
    if n > max_n:
        return {
            "method": "Force Brute",
            "routes": [],
            "distance": float("inf"),
            "time_s": 0.0,
            "explored": 0,
            "optimal": False,
            "status": f"Ignoré (n={n} > max_n={max_n}, {n}!={math.factorial(n):.2e} combinaisons)",
        }

    t0 = time.perf_counter()
    best_dist = float("inf")
    best_routes: List[List[int]] = []
    explored = 0
    timed_out = False

    for perm in itertools.permutations(range(1, n + 1)):
        explored += 1
        if explored % 1000 == 0 and (time.perf_counter() - t0) > time_limit_s:
            timed_out = True
            break
        dist, routes = _split_giant_tour_dp_exact(perm, inst)
        if dist < best_dist and len(routes) <= inst.max_vehicles:
            best_dist = dist
            best_routes = routes

    elapsed = time.perf_counter() - t0
    return {
        "method": "Force Brute",
        "routes": best_routes,
        "distance": best_dist,
        "time_s": elapsed,
        "explored": explored,
        "optimal": (not timed_out) and best_dist < float("inf"),
        "status": "Timeout" if timed_out else ("Optimal global" if best_dist < float("inf") else "Infaisable"),
    }


# ---------------------------------------------------------------------------
# 2. BRANCH & BOUND (Séparation et Évaluation)
# ---------------------------------------------------------------------------

def solve_branch_and_bound(
    inst: VRPTWInstance,
    time_limit_s: float = 30.0,
    initial_upper_bound: Optional[float] = None,
    initial_routes: Optional[List[List[int]]] = None,
) -> Dict:
    """
    Branch & Bound (Séparation et Évaluation) pour le VRPTW :
    - Construit les tournées client par client en éliminant la symétrie entre camions
      (le premier client d'une nouvelle tournée peut être fixé au plus petit client restant).
    - Élagage par faisabilité (capacité, fenêtre horaire [a_i, b_i], retour dépôt).
    - Élagage par borne inférieure :
        LB = coût_courant + dist_retour_dépôt_si_fermeture + min_arête_entrante(non_visités)
        Si LB >= meilleure_solution_connue (UB), on COUPE la branche !
    """
    n = inst.n_customers
    dm = inst.dist_matrix
    tm = inst.time_matrix
    dem = inst.demand
    rt = inst.ready_time
    dd = inst.due_date
    st = inst.service_time
    cap = inst.capacity
    depot_due = inst.depot_due
    max_v = inst.max_vehicles

    # Précalcul de la plus petite arête entrante de chaque client i (borne inférieure admissible)
    min_in = [0.0] * (n + 1)
    for j in range(1, n + 1):
        min_in[j] = float(min(dm[i, j] for i in range(n + 1) if i != j))
    # Plus petite arête sortante vers le dépôt depuis un client i
    min_out = [float(min(dm[i, j] for j in range(n + 1) if j != i)) for i in range(n + 1)]

    # Pour éviter d'explorer des routes symétriques identiques, on canonise :
    # - À l'ouverture d'un camion : choisir soit le plus petit client non visité
    #   (garantit un ordre unique des camions par leur premier client !).
    best_dist = float("inf") if initial_upper_bound is None else float(initial_upper_bound)
    best_routes: List[List[int]] = [list(r) for r in initial_routes] if initial_routes else []

    nodes_explored = 0
    branches_pruned = 0
    timed_out = False
    t0 = time.perf_counter()

    current_routes: List[List[int]] = []

    def lower_bound(remaining_mask: int, cur_node: int, open_route: bool) -> float:
        """Borne inférieure admissible (ne surestime jamais le coût optimal restant)."""
        lb = 0.0
        if open_route:
            lb += min_out[cur_node]
        m = remaining_mask
        while m:
            bit = m & -m
            c = bit.bit_length() - 1
            lb += min_in[c]
            m ^= bit
        return lb

    def dfs(
        remaining_mask: int,
        cur_node: int,
        cur_time: float,
        cur_load: float,
        cur_dist: float,
        route_open: bool,
        cur_route: List[int],
        min_first_node: int,
    ) -> None:
        nonlocal best_dist, best_routes, nodes_explored, branches_pruned, timed_out

        if timed_out:
            return
        nodes_explored += 1
        if nodes_explored % 4096 == 0 and (time.perf_counter() - t0) > time_limit_s:
            timed_out = True
            return

        # Cas de base : tous les clients ont été visités
        if remaining_mask == 0:
            total = cur_dist + (float(dm[cur_node, 0]) if route_open else 0.0)
            if route_open and cur_time + float(tm[cur_node, 0]) > depot_due + 1e-9:
                return
            if total < best_dist - 1e-9:
                best_dist = total
                sol = [list(r) for r in current_routes]
                if route_open and cur_route:
                    sol.append(list(cur_route))
                best_routes = sol
            return

        # Coupure par borne inférieure (Branch & Bound!)
        lb_rem = lower_bound(remaining_mask, cur_node, route_open)
        if cur_dist + lb_rem >= best_dist - 1e-9:
            branches_pruned += 1
            return

        if not route_open:
            # Ouvrir un nouveau camion : on impose que le 1er client du nouveau camion
            # soit > min_first_node (1er client du camion précédent).
            # Cela casse 100% des symétries de permutation des camions SANS perdre l'optimum !
            if len(current_routes) >= max_v:
                branches_pruned += 1
                return
            starts = []
            m = remaining_mask
            while m:
                bit = m & -m
                c = bit.bit_length() - 1
                m ^= bit
                if c < min_first_node:
                    continue
                if dem[c] > cap + 1e-9:
                    continue
                arr = float(tm[0, c])
                start = arr if arr > rt[c] else float(rt[c])
                if start > dd[c] + 1e-9:
                    continue
                end_t = start + float(st[c])
                if end_t + float(tm[c, 0]) > depot_due + 1e-9:
                    continue
                starts.append((float(dm[0, c]), c, bit, end_t))
            starts.sort(key=lambda x: x[0])
            for d_leg, c, bit, end_t in starts:
                dfs(
                    remaining_mask ^ bit,
                    c,
                    end_t,
                    float(dem[c]),
                    cur_dist + d_leg,
                    True,
                    [c],
                    c + 1,
                )
                if timed_out:
                    return
            return

        # Si une tournée est ouverte :
        # Option A : essayer d'ajouter un client non visité (ordonné par distance croissante)
        candidates = []
        m = remaining_mask
        while m:
            bit = m & -m
            c = bit.bit_length() - 1
            m ^= bit
            if cur_load + dem[c] > cap + 1e-9:
                continue
            arr = cur_time + float(tm[cur_node, c])
            start = arr if arr > rt[c] else float(rt[c])
            if start > dd[c] + 1e-9:
                continue
            end_t = start + float(st[c])
            if end_t + float(tm[c, 0]) > depot_due + 1e-9:
                continue
            candidates.append((float(dm[cur_node, c]), c, bit, end_t))

        # Heuristique d'ordre : explorer d'abord le client le plus proche (trouve vite une bonne UB)
        candidates.sort(key=lambda x: x[0])
        for d_leg, c, bit, end_t in candidates:
            cur_route.append(c)
            dfs(
                remaining_mask ^ bit,
                c,
                end_t,
                cur_load + float(dem[c]),
                cur_dist + d_leg,
                True,
                cur_route,
                min_first_node,
            )
            cur_route.pop()
            if timed_out:
                return

        # Option B : fermer la tournée en retournant au dépôt puis ouvrir un nouveau camion
        ret_time = cur_time + float(tm[cur_node, 0])
        if ret_time <= depot_due + 1e-9 and len(current_routes) + 1 < max_v:
            new_dist = cur_dist + float(dm[cur_node, 0])
            if new_dist < best_dist - 1e-9:
                current_routes.append(list(cur_route))
                dfs(remaining_mask, 0, 0.0, 0.0, new_dist, False, [], cur_route[0] + 1)
                current_routes.pop()

    full_mask = 0
    for c in range(1, n + 1):
        full_mask |= (1 << c)

    dfs(full_mask, 0, 0.0, 0.0, 0.0, False, [], 1)
    elapsed = time.perf_counter() - t0

    return {
        "method": "Branch & Bound",
        "routes": best_routes,
        "distance": best_dist,
        "time_s": elapsed,
        "explored": nodes_explored,
        "pruned": branches_pruned,
        "optimal": (not timed_out) and best_dist < float("inf"),
        "status": "Timeout" if timed_out else ("Optimal global" if best_dist < float("inf") else "Infaisable"),
    }


# ---------------------------------------------------------------------------
# 3. PROGRAMMATION DYNAMIQUE (Held-Karp + Partitionnement DP sur sous-ensembles)
# ---------------------------------------------------------------------------

def solve_dynamic_programming(
    inst: VRPTWInstance,
    max_n: int = 12,
    time_limit_s: float = 30.0,
) -> Dict:
    """
    Programmation Dynamique exacte (mémoïsation par masques binaires) :
    Étape 1 : Pour chaque sous-ensemble S de clients faisable sur UN SEUL camion,
              calculer le coût minimal d'une tournée servant exactement S (Held-Karp VRPTW).
              État : (mask, last_node) -> liste des états Pareto-optimaux (distance, temps).
    Étape 2 : Programmation Dynamique de partitionnement de l'ensemble complet {1..n} :
              DP[mask] = min_{sub ⊆ mask} ( DP[mask ^ sub] + best_single_route[sub] ).
    Garantit l'optimum global !
    """
    n = inst.n_customers
    if n > max_n:
        return {
            "method": "Programmation Dynamique",
            "routes": [],
            "distance": float("inf"),
            "time_s": 0.0,
            "explored": 0,
            "optimal": False,
            "status": f"Ignoré (n={n} > max_n={max_n}, 2^{n}={2**n} sous-ensembles)",
        }

    t0 = time.perf_counter()
    dm = inst.dist_matrix
    tm = inst.time_matrix
    dem = inst.demand
    rt = inst.ready_time
    dd = inst.due_date
    st = inst.service_time
    cap = inst.capacity
    depot_due = inst.depot_due
    full_mask = (1 << n) - 1

    def prune_pareto(labels: List[Tuple[float, float, int, int]]) -> List[Tuple[float, float, int, int]]:
        """
        Garde uniquement les états non-dominés (distance, temps, prev_node, prev_label_idx).
        Un état (d2, t2) est dominé si un autre état a d1 <= d2 ET t1 <= t2.
        """
        labels.sort(key=lambda x: (x[0], x[1]))
        kept = []
        best_t = float("inf")
        for lab in labels:
            if lab[1] < best_t - 1e-9:
                kept.append(lab)
                best_t = lab[1]
        return kept

    # Étape 1 : Held-Karp avec gestion des fenêtres horaires (labels Pareto)
    # dp_states[(mask, last)] = list of (dist, end_time, prev_node, prev_idx)
    dp_states: Dict[Tuple[int, int], List[Tuple[float, float, int, int]]] = {}
    best_single: Dict[int, Tuple[float, List[int]]] = {}
    load_of: Dict[int, float] = {0: 0.0}
    explored_states = 0
    timed_out = False

    # Initialisation : tournées de longueur 1
    for i in range(n):
        c = i + 1
        bit = 1 << i
        if dem[c] > cap + 1e-9:
            continue
        arr = float(tm[0, c])
        start = max(arr, float(rt[c]))
        if start > dd[c] + 1e-9:
            continue
        end_t = start + float(st[c])
        if end_t + float(tm[c, 0]) <= depot_due + 1e-9:
            load_of[bit] = float(dem[c])
            dp_states[(bit, c)] = [(float(dm[0, c]), end_t, 0, -1)]
            best_single[bit] = (float(dm[0, c] + dm[c, 0]), [c])
            explored_states += 1

    # Extension BFS par taille de masque croissant
    current_layer = list(dp_states.keys())
    while current_layer and not timed_out:
        next_states: Dict[Tuple[int, int], List[Tuple[float, float, int, int]]] = {}
        for mask, last in current_layer:
            if (time.perf_counter() - t0) > time_limit_s:
                timed_out = True
                break
            cur_load = load_of[mask]
            labels = dp_states[(mask, last)]
            for idx_lab, (d_cur, t_cur, _, _) in enumerate(labels):
                for j in range(n):
                    bit_j = 1 << j
                    if mask & bit_j:
                        continue
                    nxt = j + 1
                    new_load = cur_load + float(dem[nxt])
                    if new_load > cap + 1e-9:
                        continue
                    arr = t_cur + float(tm[last, nxt])
                    start = arr if arr > rt[nxt] else float(rt[nxt])
                    if start > dd[nxt] + 1e-9:
                        continue
                    end_t = start + float(st[nxt])
                    if end_t + float(tm[nxt, 0]) > depot_due + 1e-9:
                        continue
                    new_mask = mask | bit_j
                    load_of[new_mask] = new_load
                    new_d = d_cur + float(dm[last, nxt])
                    next_states.setdefault((new_mask, nxt), []).append((new_d, end_t, last, idx_lab))
                    explored_states += 1

        # Filtrage Pareto et mise à jour des meilleures tournées simples
        next_layer = []
        for key, raw_labs in next_states.items():
            kept = prune_pareto(raw_labs)
            dp_states[key] = kept
            next_layer.append(key)
            mask, last = key
            for d_cur, t_cur, _, _ in kept:
                total_r = d_cur + float(dm[last, 0])
                if mask not in best_single or total_r < best_single[mask][0] - 1e-9:
                    # Reconstruction de la route
                    best_single[mask] = (total_r, [last, -1])  # placeholder reconstruit ci-dessous

        current_layer = next_layer

    if timed_out:
        return {
            "method": "Programmation Dynamique",
            "routes": [],
            "distance": float("inf"),
            "time_s": time.perf_counter() - t0,
            "explored": explored_states,
            "optimal": False,
            "status": "Timeout (étape Held-Karp)",
        }

    def reconstruct_single_route(mask: int) -> List[int]:
        """Reconstruit la route optimale pour un sous-ensemble `mask`."""
        best_d = float("inf")
        best_end = None
        for j in range(n):
            c = j + 1
            if (mask, c) in dp_states:
                for idx_lab, (d_cur, _, _, _) in enumerate(dp_states[(mask, c)]):
                    tot = d_cur + float(dm[c, 0])
                    if tot < best_d - 1e-9:
                        best_d = tot
                        best_end = (mask, c, idx_lab)
        if best_end is None:
            return []
        seq = []
        m, node, idx_lab = best_end
        while node != 0:
            seq.append(node)
            _, _, prev_node, prev_idx = dp_states[(m, node)][idx_lab]
            m ^= (1 << (node - 1))
            node = prev_node
            idx_lab = prev_idx
        seq.reverse()
        return seq

    # Étape 2 : DP de partitionnement (set partitioning exact)
    # dp_part[mask] = (distance_min, nb_vehicules, last_submask)
    INF = float("inf")
    dp_part_dist = [INF] * (full_mask + 1)
    dp_part_veh = [10**9] * (full_mask + 1)
    dp_part_sub = [0] * (full_mask + 1)
    dp_part_dist[0] = 0.0
    dp_part_veh[0] = 0

    single_masks = sorted(best_single.keys())
    single_costs = {m: best_single[m][0] for m in single_masks}

    for mask in range(1, full_mask + 1):
        if (time.perf_counter() - t0) > time_limit_s:
            timed_out = True
            break
        # Prendre le bit le plus bas de mask pour éviter les doublons de partition
        lsb = mask & -mask
        sub = mask
        while sub:
            if (sub & lsb) and (sub in single_costs):
                rem = mask ^ sub
                if dp_part_veh[rem] + 1 <= inst.max_vehicles:
                    cand_d = dp_part_dist[rem] + single_costs[sub]
                    if cand_d < dp_part_dist[mask] - 1e-9:
                        dp_part_dist[mask] = cand_d
                        dp_part_veh[mask] = dp_part_veh[rem] + 1
                        dp_part_sub[mask] = sub
            sub = (sub - 1) & mask

    elapsed = time.perf_counter() - t0
    if timed_out or dp_part_dist[full_mask] >= INF:
        return {
            "method": "Programmation Dynamique",
            "routes": [],
            "distance": float("inf"),
            "time_s": elapsed,
            "explored": explored_states,
            "optimal": False,
            "status": "Timeout (étape partition)" if timed_out else "Infaisable",
        }

    # Reconstruction des tournées optimales
    routes = []
    cur = full_mask
    while cur > 0:
        sub = dp_part_sub[cur]
        routes.append(reconstruct_single_route(sub))
        cur ^= sub

    return {
        "method": "Programmation Dynamique",
        "routes": routes,
        "distance": float(dp_part_dist[full_mask]),
        "time_s": elapsed,
        "explored": explored_states,
        "optimal": True,
        "status": "Optimal global",
    }


# ---------------------------------------------------------------------------
# 4. MILP / PLNE (Formulation mathématique de la PPTX slide 8, solveur HiGHS)
# ---------------------------------------------------------------------------

def solve_milp(
    inst: VRPTWInstance,
    time_limit_s: float = 30.0,
) -> Dict:
    """
    Résout exactement la formulation mathématique PLNE (MILP) du VRPTW (cf. PPTX slide 8) :
      Variables :
        - x[i, j] ∈ {0, 1} : un véhicule va directement de i vers j
        - t[i] ≥ 0         : heure de début de service chez le client i
        - u[i] ≥ 0         : charge cumulée du véhicule après avoir servi i
      Objectif :
        Minimiser Σ d[i, j] * x[i, j]
      Contraintes :
        - Chaque client a exactement 1 prédécesseur et 1 successeur
        - Départ et retour au dépôt (≤ max_vehicles)
        - Fenêtres horaires : a_i ≤ t_i ≤ b_i et t_j ≥ t_i + s_i + t_ij - M_t (1 - x_ij)
        - Capacité (MTZ)    : q_i ≤ u_i ≤ Q et u_j ≥ u_i + q_j - Q (1 - x_ij)
    """
    t0 = time.perf_counter()
    n = inst.n_customers
    N = n + 1
    dm = inst.dist_matrix
    tm = inst.time_matrix
    dem = inst.demand
    rt = inst.ready_time
    dd = inst.due_date
    st = inst.service_time
    Q = float(inst.capacity)
    depot_due = float(inst.depot_due)

    # Indexation des variables :
    #   x_ij pour i != j : arc_idx[(i, j)]
    #   t_i  pour i=1..n
    #   u_i  pour i=1..n
    arc_list = [(i, j) for i in range(N) for j in range(N) if i != j]
    arc_idx = {arc: k for k, arc in enumerate(arc_list)}
    n_arcs = len(arc_list)
    t_off = n_arcs
    u_off = n_arcs + n
    n_vars = n_arcs + 2 * n

    # Fonction objectif : min Σ d_ij * x_ij
    c = np.zeros(n_vars, dtype=np.float64)
    for k, (i, j) in enumerate(arc_list):
        c[k] = float(dm[i, j])

    # Bornes et intégralité
    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.ones(n_vars, dtype=np.float64)
    integrality = np.zeros(n_vars, dtype=np.int8)
    integrality[:n_arcs] = 1  # x_ij binaires

    for i in range(1, N):
        lb[t_off + i - 1] = float(rt[i])
        ub[t_off + i - 1] = float(dd[i])
        lb[u_off + i - 1] = float(dem[i])
        ub[u_off + i - 1] = Q

    rows_A = []
    rows_lb = []
    rows_ub = []

    def add_constraint(entries: List[Tuple[int, float]], low: float, high: float) -> None:
        rows_A.append(entries)
        rows_lb.append(low)
        rows_ub.append(high)

    # 1) Chaque client i a exactement 1 arc sortant et 1 arc entrant
    for i in range(1, N):
        add_constraint([(arc_idx[(i, j)], 1.0) for j in range(N) if j != i], 1.0, 1.0)
        add_constraint([(arc_idx[(j, i)], 1.0) for j in range(N) if j != i], 1.0, 1.0)

    # 2) Nombre de camions sortant et rentrant au dépôt
    add_constraint([(arc_idx[(0, j)], 1.0) for j in range(1, N)], 1.0, float(inst.max_vehicles))
    add_constraint([(arc_idx[(i, 0)], 1.0) for i in range(1, N)], 1.0, float(inst.max_vehicles))

    # 3) Fenêtres horaires depuis le dépôt -> j et retour i -> dépôt
    for j in range(1, N):
        M0j = max(0.0, float(tm[0, j]) - float(rt[j]))
        if M0j > 0:
            # t_j >= tm[0, j] * x_0j (toujours vrai si rt[j] >= tm[0,j], sinon contrainte active)
            add_constraint([(t_off + j - 1, 1.0), (arc_idx[(0, j)], -float(tm[0, j]))], 0.0, np.inf)
        # Retour dépôt : t_j + s_j + tm[j, 0] <= depot_due si x_j0 = 1
        Mj0 = max(0.0, float(dd[j]) + float(st[j]) + float(tm[j, 0]) - depot_due)
        add_constraint(
            [(t_off + j - 1, 1.0), (arc_idx[(j, 0)], Mj0)],
            -np.inf,
            depot_due - float(st[j]) - float(tm[j, 0]) + Mj0,
        )

    # 4) Contraintes MTZ de temps et de capacité pour arcs (i, j) entre clients
    for i in range(1, N):
        for j in range(1, N):
            if i == j:
                continue
            k_ij = arc_idx[(i, j)]
            # Temps : t_j - t_i - M_t * x_ij >= s_i + tm[i, j] - M_t
            Mt = float(dd[i]) + float(st[i]) + float(tm[i, j]) - float(rt[j])
            if Mt < 0:
                Mt = 0.0
            add_constraint(
                [(t_off + j - 1, 1.0), (t_off + i - 1, -1.0), (k_ij, -Mt)],
                float(st[i]) + float(tm[i, j]) - Mt,
                np.inf,
            )
            # Capacité : u_j - u_i - Q * x_ij >= dem[j] - Q
            add_constraint(
                [(u_off + j - 1, 1.0), (u_off + i - 1, -1.0), (k_ij, -Q)],
                float(dem[j]) - Q,
                np.inf,
            )

    A = lil_matrix((len(rows_A), n_vars), dtype=np.float64)
    for r_idx, entries in enumerate(rows_A):
        for col, val in entries:
            A[r_idx, col] = val
    A_csc = A.tocsc()

    constraints = LinearConstraint(A_csc, np.array(rows_lb), np.array(rows_ub))
    bounds = Bounds(lb, ub)
    res = milp(
        c=c,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options={"time_limit": time_limit_s},
    )
    elapsed = time.perf_counter() - t0

    if res.x is None:
        return {
            "method": "MILP (HiGHS)",
            "routes": [],
            "distance": float("inf"),
            "time_s": elapsed,
            "explored": 0,
            "optimal": False,
            "status": f"Échec ({res.message})",
        }

    # Reconstruire les tournées à partir des arcs x_ij = 1
    succ: Dict[int, List[int]] = {i: [] for i in range(N)}
    for k, (i, j) in enumerate(arc_list):
        if res.x[k] > 0.5:
            succ[i].append(j)

    routes = []
    for start_c in succ[0]:
        route = []
        cur = start_c
        visited_guard = 0
        while cur != 0 and visited_guard <= n + 1:
            route.append(cur)
            nexts = succ[cur]
            cur = nexts[0] if nexts else 0
            visited_guard += 1
        routes.append(route)

    dist_total = sum(route_distance(r, dm) for r in routes)
    is_opt = bool(res.success and res.status == 0)
    return {
        "method": "MILP (HiGHS)",
        "routes": routes,
        "distance": float(dist_total),
        "time_s": elapsed,
        "explored": int(getattr(res, "mip_node_count", 0) or 0),
        "optimal": is_opt,
        "status": "Optimal global" if is_opt else f"Temps limité / heuristique ({res.message})",
    }
