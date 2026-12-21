# -*- coding: utf-8 -*-
"""
vrptw_core.py
=============
Module central pour le projet VRPTW (Vehicle Routing Problem with Time Windows).

Contenu :
- Structure de données VRPTWInstance (dépôt + clients + matrices de distances/temps)
- Chargement des 60 instances réelles Gehring & Homberger (1000 clients)
- Chargement de l'étude de cas fictive de la présentation PPTX (8 clients)
- Extraction de sous-instances (pour les méthodes exactes)
- Vérification complète des contraintes (capacité, fenêtres horaires, dépôt)
- Opérateurs de voisinage N(s) tels que définis dans le cours :
    * 2-opt (inversion de segment intra-tournée)
    * swap (échange de deux clients)
    * relocate (déplacement d'un client)
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


@dataclass
class VRPTWInstance:
    """Représente une instance complète du problème VRPTW."""

    name: str
    family: str
    n_customers: int
    max_vehicles: int
    capacity: float
    speed: float  # unités de distance par unité de temps (1.0 pour Homberger)
    coords: np.ndarray        # shape (n+1, 2)
    demand: np.ndarray        # shape (n+1,)
    ready_time: np.ndarray    # shape (n+1,) -> a_i
    due_date: np.ndarray      # shape (n+1,) -> b_i
    service_time: np.ndarray  # shape (n+1,) -> s_i
    orig_ids: List[int] = field(default_factory=list)
    dist_round: Optional[int] = None
    dist_matrix: np.ndarray = field(init=False, repr=False)
    time_matrix: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        diff = self.coords[:, np.newaxis, :] - self.coords[np.newaxis, :, :]
        dist = np.sqrt(np.sum(diff ** 2, axis=2))
        if self.dist_round is not None:
            dist = np.round(dist, self.dist_round)
        self.dist_matrix = dist
        # Temps de trajet : distance / vitesse (pour Homberger speed=1.0 -> t_ij = d_ij)
        self.time_matrix = dist / self.speed
        if not self.orig_ids:
            self.orig_ids = list(range(self.n_customers + 1))

    @property
    def depot_due(self) -> float:
        return float(self.due_date[0])

    @property
    def total_demand(self) -> float:
        return float(np.sum(self.demand[1:]))

    @property
    def min_vehicles_capacity_lb(self) -> int:
        return int(math.ceil(self.total_demand / self.capacity))

    def subset(self, customer_indices: Sequence[int], suffix: str = "") -> "VRPTWInstance":
        """
        Crée une sous-instance contenant le dépôt (0) et les clients choisis.
        Utile pour exécuter les méthodes exactes (Force Brute, Branch & Bound,
        Programmation Dynamique, MILP) sur des sous-problèmes extraits des
        vraies données Homberger.
        """
        idx = [0] + [int(i) for i in customer_indices if i != 0]
        sub_name = f"{self.name}_{suffix}" if suffix else f"{self.name}_n{len(idx) - 1}"
        return VRPTWInstance(
            name=sub_name,
            family=self.family,
            n_customers=len(idx) - 1,
            max_vehicles=min(self.max_vehicles, len(idx) - 1),
            capacity=self.capacity,
            speed=self.speed,
            coords=self.coords[idx].copy(),
            demand=self.demand[idx].copy(),
            ready_time=self.ready_time[idx].copy(),
            due_date=self.due_date[idx].copy(),
            service_time=self.service_time[idx].copy(),
            orig_ids=[self.orig_ids[i] for i in idx],
            dist_round=self.dist_round,
        )

    def label_node(self, local_idx: int) -> str:
        """Retourne le nom lisible d'un nœud (D pour dépôt, C# pour client)."""
        if local_idx == 0:
            return "D"
        return f"C{self.orig_ids[local_idx]}"


def load_homberger_instance(filepath: str, max_customers: Optional[int] = None) -> VRPTWInstance:
    """
    Charge un fichier d'instance au format Solomon / Gehring & Homberger (.TXT).
    """
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        lines = [line.strip() for line in f if line.strip()]

    name = lines[0]
    # Trouver la ligne VEHICLE puis NUMBER CAPACITY
    veh_idx = None
    cust_idx = None
    for idx, line in enumerate(lines):
        if line.upper().startswith("VEHICLE"):
            veh_idx = idx
        elif line.upper().startswith("CUSTOMER"):
            cust_idx = idx
            break

    if veh_idx is None or cust_idx is None:
        raise ValueError(f"Format non reconnu dans {filepath}")

    veh_parts = lines[veh_idx + 2].split()
    max_vehicles = int(veh_parts[0])
    capacity = float(veh_parts[1])

    rows = []
    for line in lines[cust_idx + 2 :]:
        parts = line.split()
        if len(parts) == 7:
            rows.append([float(x) for x in parts])

    if max_customers is not None:
        rows = rows[: max_customers + 1]

    arr = np.array(rows, dtype=np.float64)
    orig_ids = [int(x) for x in arr[:, 0]]
    family = os.path.basename(filepath).split("_")[0].upper()

    return VRPTWInstance(
        name=name,
        family=family,
        n_customers=len(rows) - 1,
        max_vehicles=max_vehicles,
        capacity=capacity,
        speed=1.0,  # Convention standard Solomon / Homberger
        coords=arr[:, 1:3].copy(),
        demand=arr[:, 3].copy(),
        ready_time=arr[:, 4].copy(),
        due_date=arr[:, 5].copy(),
        service_time=arr[:, 6].copy(),
        orig_ids=orig_ids,
        dist_round=None,
    )


def list_homberger_instances(data_dir: str) -> List[str]:
    """Retourne les chemins triés des 60 instances Homberger (.TXT)."""
    files = [
        os.path.join(data_dir, fn)
        for fn in os.listdir(data_dir)
        if fn.lower().endswith(".txt")
    ]

    def sort_key(path: str) -> Tuple[str, int, int]:
        base = os.path.splitext(os.path.basename(path))[0]
        parts = base.split("_")
        if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit():
            return (parts[0].upper(), int(parts[1]), int(parts[2]))
        return (base.upper(), 0, 0)

    return sorted(files, key=sort_key)


def build_dataset_summary(data_dir: str) -> pd.DataFrame:
    """Construit un tableau récapitulatif des 60 instances du dataset."""
    records = []
    for path in list_homberger_instances(data_dir):
        inst = load_homberger_instance(path)
        tw_widths = inst.due_date[1:] - inst.ready_time[1:]
        records.append({
            "instance": inst.name,
            "file": os.path.basename(path),
            "family": inst.family,
            "n_customers": inst.n_customers,
            "max_vehicles": inst.max_vehicles,
            "capacity": int(inst.capacity),
            "depot_due": int(inst.depot_due),
            "total_demand": int(inst.total_demand),
            "min_veh_lb": inst.min_vehicles_capacity_lb,
            "demand_min": int(np.min(inst.demand[1:])),
            "demand_max": int(np.max(inst.demand[1:])),
            "demand_mean": round(float(np.mean(inst.demand[1:])), 2),
            "tw_width_min": int(np.min(tw_widths)),
            "tw_width_max": int(np.max(tw_widths)),
            "tw_width_mean": round(float(np.mean(tw_widths)), 2),
            "service_time_mean": round(float(np.mean(inst.service_time[1:])), 2),
        })
    return pd.DataFrame(records)


def load_pptx_example(round_dist: Optional[int] = 1) -> VRPTWInstance:
    """
    Charge exactement l'étude de cas à 8 clients présentée dans la PPTX :
    - Dépôt D en (10, 10), départ à 08:00 (t = 0 min)
    - Capacité Q = 60 colis, vitesse = 30 km/h (0.5 km/min), service = 10 min
    - Clients C1 à C8 avec leurs coordonnées, colis et créneaux en minutes depuis 08:00.
    """
    data = np.array([
        # id,  x,  y,  dem, ready, due, service
        [0,   10, 10,   0,    0,  600,   0],  # Dépôt D (08:00 -> 18:00)
        [1,    4, 16,  10,    0,   90,  10],  # C1 : 08:00 - 09:30
        [2,   16, 18,  15,   30,  150,  10],  # C2 : 08:30 - 10:30
        [3,   20,  8,  20,    0,  120,  10],  # C3 : 08:00 - 10:00
        [4,   14,  2,  10,   60,  180,  10],  # C4 : 09:00 - 11:00
        [5,    2,  4,  15,   60,  210,  10],  # C5 : 09:00 - 11:30
        [6,    6, 10,  10,    0,   60,  10],  # C6 : 08:00 - 09:00
        [7,   24, 14,  20,   60,  150,  10],  # C7 : 09:00 - 10:30
        [8,   18, 24,  15,   90,  240,  10],  # C8 : 09:30 - 12:00
    ], dtype=np.float64)

    return VRPTWInstance(
        name="PPTX_8_clients",
        family="PPTX",
        n_customers=8,
        max_vehicles=8,
        capacity=60.0,
        speed=0.5,  # 30 km/h = 0.5 km/min
        coords=data[:, 1:3].copy(),
        demand=data[:, 3].copy(),
        ready_time=data[:, 4].copy(),
        due_date=data[:, 5].copy(),
        service_time=data[:, 6].copy(),
        orig_ids=[int(x) for x in data[:, 0]],
        dist_round=round_dist,
    )


# ---------------------------------------------------------------------------
# Évaluation rapide d'une tournée et d'une solution complète
# ---------------------------------------------------------------------------

def route_distance(route: Sequence[int], dist_matrix: np.ndarray) -> float:
    """Calcule la distance totale d'une tournée [c1, c2, ..., ck] (dépôt 0 implicite)."""
    if not route:
        return 0.0
    total = float(dist_matrix[0, route[0]])
    for i in range(len(route) - 1):
        total += float(dist_matrix[route[i], route[i + 1]])
    total += float(dist_matrix[route[-1], 0])
    return total


def check_route_fast(route: Sequence[int], inst: VRPTWInstance) -> Tuple[bool, float]:
    """
    Vérification rapide de faisabilité d'une tournée.
    Retourne (est_valide, distance_totale).
    """
    if not route:
        return True, 0.0

    dm = inst.dist_matrix
    tm = inst.time_matrix
    dem = inst.demand
    rt = inst.ready_time
    dd = inst.due_date
    st = inst.service_time
    cap = inst.capacity
    depot_due = inst.depot_due

    load = 0.0
    t = 0.0
    dist = 0.0
    prev = 0

    for c in route:
        load += dem[c]
        if load > cap + 1e-9:
            return False, 0.0
        dist += dm[prev, c]
        t += tm[prev, c]
        if t < rt[c]:
            t = rt[c]
        if t > dd[c] + 1e-9:
            return False, 0.0
        t += st[c]
        prev = c

    dist += dm[prev, 0]
    t += tm[prev, 0]
    if t > depot_due + 1e-9:
        return False, 0.0

    return True, float(dist)


def check_route_details(route: Sequence[int], inst: VRPTWInstance) -> Dict:
    """
    Retourne le détail complet d'une tournée : faisabilité, distance, charge,
    durée, temps d'attente, et horaire de service pour chaque client.
    """
    if not route:
        return {
            "feasible": True,
            "distance": 0.0,
            "load": 0.0,
            "duration": 0.0,
            "wait_time": 0.0,
            "tw_violations": 0,
            "cap_violation": False,
            "depot_violation": False,
            "schedule": [],
        }

    dm = inst.dist_matrix
    tm = inst.time_matrix
    dem = inst.demand
    rt = inst.ready_time
    dd = inst.due_date
    st = inst.service_time

    load = 0.0
    t = 0.0
    dist = 0.0
    wait_total = 0.0
    tw_violations = 0
    prev = 0
    schedule = []

    for c in route:
        load += float(dem[c])
        d_leg = float(dm[prev, c])
        t_leg = float(tm[prev, c])
        dist += d_leg
        arrival = t + t_leg
        wait = max(0.0, float(rt[c]) - arrival)
        start_svc = arrival + wait
        wait_total += wait
        viol = start_svc > float(dd[c]) + 1e-9
        if viol:
            tw_violations += 1
        end_svc = start_svc + float(st[c])
        schedule.append({
            "node": c,
            "label": inst.label_node(c),
            "arrival": round(arrival, 2),
            "wait": round(wait, 2),
            "start_service": round(start_svc, 2),
            "due_date": float(dd[c]),
            "ready_time": float(rt[c]),
            "end_service": round(end_svc, 2),
            "feasible": not viol,
        })
        t = end_svc
        prev = c

    dist += float(dm[prev, 0])
    t += float(tm[prev, 0])
    cap_violation = load > inst.capacity + 1e-9
    depot_violation = t > inst.depot_due + 1e-9
    feasible = (not cap_violation) and (not depot_violation) and (tw_violations == 0)

    return {
        "feasible": feasible,
        "distance": dist,
        "load": load,
        "duration": t,
        "wait_time": wait_total,
        "tw_violations": tw_violations,
        "cap_violation": cap_violation,
        "depot_violation": depot_violation,
        "schedule": schedule,
    }


def evaluate_solution(routes: Sequence[Sequence[int]], inst: VRPTWInstance) -> Dict:
    """
    Évalue une solution complète (liste de tournées) sur l'ensemble des
    contraintes VRPTW et calcule tous les indicateurs de comparaison.
    """
    clean_routes = [list(r) for r in routes if len(r) > 0]
    total_dist = 0.0
    total_duration = 0.0
    total_wait = 0.0
    tw_violations = 0
    cap_violations = 0
    depot_violations = 0
    seen = []

    for r in clean_routes:
        det = check_route_details(r, inst)
        total_dist += det["distance"]
        total_duration += det["duration"]
        total_wait += det["wait_time"]
        tw_violations += det["tw_violations"]
        if det["cap_violation"]:
            cap_violations += 1
        if det["depot_violation"]:
            depot_violations += 1
        seen.extend(r)

    expected = set(range(1, inst.n_customers + 1))
    seen_set = set(seen)
    unvisited = len(expected - seen_set)
    duplicates = len(seen) - len(seen_set)
    vehicle_violation = len(clean_routes) > inst.max_vehicles

    feasible = (
        unvisited == 0
        and duplicates == 0
        and tw_violations == 0
        and cap_violations == 0
        and depot_violations == 0
        and (not vehicle_violation)
    )
    tw_compliance_pct = (
        100.0 * (inst.n_customers - tw_violations - unvisited) / inst.n_customers
        if inst.n_customers > 0
        else 100.0
    )

    return {
        "feasible": feasible,
        "num_vehicles": len(clean_routes),
        "total_distance": total_dist,
        "total_duration": total_duration,
        "total_wait_time": total_wait,
        "tw_compliance_pct": max(0.0, tw_compliance_pct),
        "tw_violations": tw_violations,
        "cap_violations": cap_violations,
        "depot_violations": depot_violations,
        "vehicle_violation": vehicle_violation,
        "unvisited_count": unvisited,
        "duplicate_count": duplicates,
    }


def solution_total_distance(routes: Sequence[Sequence[int]], dist_matrix: np.ndarray) -> float:
    """Somme rapide des distances de toutes les tournées."""
    return sum(route_distance(r, dist_matrix) for r in routes if r)


def clone_solution(routes: Sequence[Sequence[int]]) -> List[List[int]]:
    """Copie rapide d'une solution."""
    return [list(r) for r in routes if r]


def routes_to_string(routes: Sequence[Sequence[int]], inst: VRPTWInstance) -> str:
    """Formate les tournées en chaîne lisible : D -> C6 -> C1 -> D."""
    parts = []
    for k, r in enumerate(routes, start=1):
        if not r:
            continue
        seq = " -> ".join(["D"] + [inst.label_node(c) for c in r] + ["D"])
        parts.append(f"Camion {k}: {seq}")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Opérateurs de voisinage N(s) (cf. Cours : « LE VOISINAGE », N : S -> P(S))
# ---------------------------------------------------------------------------

def neighbor_2opt(route: List[int], i: int, j: int) -> List[int]:
    """Inverse le segment route[i:j+1] (opérateur 2-opt)."""
    return route[:i] + route[i : j + 1][::-1] + route[j + 1 :]


def neighbor_swap_intra(route: List[int], i: int, j: int) -> List[int]:
    """Échange deux clients dans la même tournée."""
    new_r = list(route)
    new_r[i], new_r[j] = new_r[j], new_r[i]
    return new_r


def neighbor_relocate_intra(route: List[int], i: int, j: int) -> List[int]:
    """Déplace le client à l'indice i vers la position j dans la même tournée."""
    new_r = list(route)
    c = new_r.pop(i)
    new_r.insert(j, c)
    return new_r


def build_candidate_lists(inst: VRPTWInstance, k: int = 25) -> List[List[int]]:
    """
    Construit, pour chaque nœud, la liste des k voisins les plus proches
    (accélère fortement la recherche locale et les Colonies de Fourmis sur n=1000).
    """
    n = inst.n_customers
    dm = inst.dist_matrix
    k_eff = min(k, n)
    cand = []
    for i in range(n + 1):
        order = np.argsort(dm[i])
        neighbors = [int(j) for j in order if j != 0 and j != i][:k_eff]
        cand.append(neighbors)
    return cand


def format_result_row(
    method: str,
    category: str,
    routes: Sequence[Sequence[int]],
    inst: VRPTWInstance,
    elapsed_s: float,
    extra: Optional[Dict] = None,
) -> Dict:
    """Formate un dictionnaire prêt à être ajouté dans un DataFrame pandas."""
    ev = evaluate_solution(routes, inst)
    row = {
        "instance": inst.name,
        "family": inst.family,
        "n_customers": inst.n_customers,
        "method": method,
        "category": category,
        "num_vehicles": ev["num_vehicles"],
        "total_distance": round(ev["total_distance"], 2),
        "total_duration": round(ev["total_duration"], 2),
        "total_wait_time": round(ev["total_wait_time"], 2),
        "tw_compliance_pct": round(ev["tw_compliance_pct"], 2),
        "feasible": ev["feasible"],
        "time_s": round(elapsed_s, 4),
    }
    if extra:
        row.update(extra)
    return row
