# -*- coding: utf-8 -*-
"""
visualization.py
================
Génération de tous les graphiques professionnels pour le rapport / la PPTX / Spyder :
1. Carte des tournées VRPTW (dépôt + clients + trajets colorés par camion)
2. Comparaison visuelle des algorithmes (Distance totale, Véhicules, Temps d'exécution)
3. Courbes de convergence des métaheuristiques (Recuit Simulé SA & Algorithme Génétique GA)
4. Explosion exponentielle du temps d'exécution des méthodes exactes vs heuristiques
5. Comparaison globale par famille Homberger (C1, C2, R1, R2, RC1, RC2) sur les 60 instances
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence

import matplotlib
# Conserver le backend graphique de Spyder quand on exécute dans Spyder ;
# utiliser 'Agg' uniquement en mode headless (sans écran).
_in_spyder = ("SPY_PYTHONPATH" in os.environ) or ("SPYDER_ARGS" in os.environ)
if not _in_spyder and not os.environ.get("DISPLAY") and os.name != "nt":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from vrptw_core import VRPTWInstance

# Style global propre et lisible pour présentation académique
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#F8FAFC",
    "axes.grid": True,
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
})

CATEGORY_COLORS = {
    "Exacte": "#1D4ED8",          # Bleu royal
    "Heuristique": "#0F766E",     # Vert sarcelle
    "Métaheuristique": "#D97706", # Orange ambre
    "Bonus": "#64748B",           # Gris ardoise
}


def plot_routes(
    inst: VRPTWInstance,
    routes: Sequence[Sequence[int]],
    title: str,
    save_path: str,
    max_legend_routes: int = 12,
    show_labels: Optional[bool] = None,
) -> str:
    """Trace les tournées de véhicules sur le plan (X, Y)."""
    fig, ax = plt.subplots(figsize=(9, 7), dpi=150)

    n_routes = len(routes)
    cmap = matplotlib.colormaps["tab20"].resampled(max(1, min(n_routes, 20)))

    if show_labels is None:
        show_labels = inst.n_customers <= 30

    # Tracer les tournées
    for idx, r in enumerate(routes):
        if not r:
            continue
        pts = np.vstack([inst.coords[0], inst.coords[r], inst.coords[0]])
        color = cmap(idx % 20)
        lw = 1.8 if inst.n_customers <= 50 else 0.7
        alpha = 0.9 if inst.n_customers <= 50 else 0.55
        lbl = f"Camion {idx + 1} ({len(r)} clients)" if idx < max_legend_routes else None
        ax.plot(pts[:, 0], pts[:, 1], "-", color=color, linewidth=lw, alpha=alpha, label=lbl, zorder=2)

    # Tracer les clients
    ax.scatter(
        inst.coords[1:, 0],
        inst.coords[1:, 1],
        s=42 if inst.n_customers <= 50 else 8,
        c="#1E293B",
        alpha=0.85,
        zorder=3,
        label=f"Clients ({inst.n_customers})",
    )

    if show_labels:
        for c in range(1, inst.n_customers + 1):
            ax.annotate(
                inst.label_node(c),
                (inst.coords[c, 0], inst.coords[c, 1]),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=8,
                fontweight="bold",
                color="#0F172A",
            )

    # Tracer le dépôt
    ax.scatter(
        inst.coords[0, 0],
        inst.coords[0, 1],
        s=190,
        c="#DC2626",
        marker="s",
        edgecolor="white",
        linewidth=1.5,
        zorder=5,
        label="Dépôt (D)",
    )

    ax.set_title(title)
    ax.set_xlabel("Coordonnée X")
    ax.set_ylabel("Coordonnée Y")
    if inst.n_customers > 50:
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            fontsize=8,
            framealpha=0.95,
            title="Aperçu tournées",
        )
    else:
        ax.legend(loc="best", fontsize=8, framealpha=0.92, ncol=2 if n_routes > 6 else 1)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_method_comparison(
    df: pd.DataFrame,
    title_prefix: str,
    save_path: str,
) -> str:
    """
    Crée une figure à 3 panneaux comparant les algorithmes :
      1) Distance totale (plus petit = mieux)
      2) Nombre de camions utilisés
      3) Temps d'exécution (secondes, échelle log si écart > 50×)
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=150)
    plot_df = df.copy()
    colors = [CATEGORY_COLORS.get(cat, "#475569") for cat in plot_df["category"]]
    labels = plot_df["method"].tolist()
    x = np.arange(len(labels))

    # 1) Distance totale
    bars1 = axes[0].bar(x, plot_df["total_distance"], color=colors, edgecolor="white", linewidth=0.8)
    axes[0].set_title(f"{title_prefix}\nDistance totale")
    axes[0].set_ylabel("Distance")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
    for bar, val in zip(bars1, plot_df["total_distance"]):
        if np.isfinite(val):
            axes[0].text(bar.get_x() + bar.get_width() / 2, val, f"{val:.1f}", ha="center", va="bottom", fontsize=7.5)

    # 2) Nombre de camions
    bars2 = axes[1].bar(x, plot_df["num_vehicles"], color=colors, edgecolor="white", linewidth=0.8)
    axes[1].set_title(f"{title_prefix}\nNombre de véhicules")
    axes[1].set_ylabel("Camions utilisés")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
    for bar, val in zip(bars2, plot_df["num_vehicles"]):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val, f"{int(val)}", ha="center", va="bottom", fontsize=8)

    # 3) Temps d'exécution
    times = np.maximum(plot_df["time_s"].to_numpy(dtype=float), 1e-5)
    bars3 = axes[2].bar(x, times, color=colors, edgecolor="white", linewidth=0.8)
    axes[2].set_title(f"{title_prefix}\nTemps d'exécution (s)")
    axes[2].set_ylabel("Secondes")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
    if times.max() / max(times.min(), 1e-6) > 30:
        axes[2].set_yscale("log")
        axes[2].set_ylabel("Secondes (échelle log)")
    for bar, raw_val in zip(bars3, plot_df["time_s"]):
        axes[2].text(bar.get_x() + bar.get_width() / 2, max(raw_val, 1e-5), f"{raw_val:.3f}s", ha="center", va="bottom", fontsize=7.2)

    # Légende commune par famille de méthode
    present_cats = list(dict.fromkeys(plot_df["category"].tolist()))
    handles = [plt.Rectangle((0, 0), 1, 1, color=CATEGORY_COLORS.get(c, "#475569")) for c in present_cats]
    fig.legend(handles, present_cats, loc="upper center", ncol=len(present_cats), frameon=True, bbox_to_anchor=(0.5, 1.02))

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_exact_scalability(df_exact: pd.DataFrame, save_path: str) -> str:
    """
    Illustre le phénomène central du cours (p. 7) :
    le temps d'exécution des méthodes exactes explose exponentiellement quand n augmente !
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)

    markers = {"Branch & Bound": "o", "Programmation Dynamique": "s", "Force Brute": "^", "MILP (HiGHS)": "D"}
    colors = {"Branch & Bound": "#1D4ED8", "Programmation Dynamique": "#7C3AED", "Force Brute": "#DC2626", "MILP (HiGHS)": "#0F766E"}

    for method, grp in df_exact.groupby("method"):
        grp_ok = grp[grp["status"] != "Ignoré"].sort_values("n_customers")
        if grp_ok.empty:
            continue
        m = markers.get(method, "o")
        c = colors.get(method, "#334155")
        axes[0].plot(grp_ok["n_customers"], np.maximum(grp_ok["time_s"], 1e-5), marker=m, color=c, linewidth=2, label=method)
        axes[1].plot(grp_ok["n_customers"], grp_ok["explored"], marker=m, color=c, linewidth=2, label=method)

    axes[0].set_yscale("log")
    axes[0].set_title("Explosion du temps d'exécution (échelle log)")
    axes[0].set_xlabel("Nombre de clients (n)")
    axes[0].set_ylabel("Temps (secondes)")
    axes[0].legend(fontsize=8.5)

    axes[1].set_yscale("log")
    axes[1].set_title("Espace exploré (nœuds / états / permutations)")
    axes[1].set_xlabel("Nombre de clients (n)")
    axes[1].set_ylabel("Nombre d'états / nœuds explorés")
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_metaheuristic_convergence(
    sa_history: Dict,
    ga_history: Dict,
    instance_name: str,
    save_path: str,
    aco_history: Optional[Dict] = None,
) -> str:
    """Trace les courbes de convergence de SA, GA (et ACO optionnel)."""
    n_cols = 3 if aco_history else 2
    fig, axes = plt.subplots(1, n_cols, figsize=(6 * n_cols, 4.6), dpi=150)
    if n_cols == 1:
        axes = [axes]

    # 1) Recuit Simulé (SA)
    ax_sa = axes[0]
    ax_sa.plot(sa_history["iteration"], sa_history["current"], color="#93C5FD", alpha=0.7, linewidth=1.0, label="Solution courante")
    ax_sa.plot(sa_history["iteration"], sa_history["best"], color="#1D4ED8", linewidth=2.2, label="Meilleure solution")
    ax_sa.set_title(f"Recuit Simulé (SA)\n{instance_name}")
    ax_sa.set_xlabel("Itérations")
    ax_sa.set_ylabel("Distance totale")
    ax_sa.legend(loc="upper right", fontsize=8.5)

    ax_t = ax_sa.twinx()
    ax_t.plot(sa_history["iteration"], sa_history["temperature"], color="#DC2626", linestyle=":", linewidth=1.3, alpha=0.75, label="Température T")
    ax_t.set_ylabel("Température (T)", color="#DC2626")
    ax_t.tick_params(axis="y", labelcolor="#DC2626")
    ax_t.grid(False)

    # 2) Algorithme Génétique (GA)
    ax_ga = axes[1]
    ax_ga.plot(ga_history["generation"], ga_history["average"], color="#FCD34D", linewidth=1.5, linestyle="--", label="Moyenne population")
    ax_ga.plot(ga_history["generation"], ga_history["best"], color="#D97706", linewidth=2.2, label="Meilleur individu")
    ax_ga.set_title(f"Algorithme Génétique (GA)\n{instance_name}")
    ax_ga.set_xlabel("Générations")
    ax_ga.set_ylabel("Distance totale")
    ax_ga.legend(loc="upper right", fontsize=8.5)

    # 3) Optionnel : Colonies de Fourmis (ACO)
    if aco_history is not None:
        ax_aco = axes[2]
        ax_aco.plot(aco_history["iteration"], aco_history["iter_best"], color="#5EEAD4", linewidth=1.2, linestyle="--", label="Meilleure de l'itération")
        ax_aco.plot(aco_history["iteration"], aco_history["best"], color="#0F766E", linewidth=2.2, label="Meilleure globale")
        ax_aco.set_title(f"Colonies de Fourmis (ACO) [Bonus]\n{instance_name}")
        ax_aco.set_xlabel("Itérations")
        ax_aco.set_ylabel("Distance totale")
        ax_aco.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_family_summary(df_all: pd.DataFrame, save_path: str) -> str:
    """
    Compare la distance moyenne, le nombre moyen de véhicules et le temps moyen
    par famille Homberger (C1, C2, R1, R2, RC1, RC2) sur TOUTES les 60 instances !
    """
    families = ["C1", "C2", "R1", "R2", "RC1", "RC2"]
    df_f = df_all[df_all["family"].isin(families)].copy()
    methods = list(dict.fromkeys(df_f["method"].tolist()))

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), dpi=150)
    width = 0.8 / max(1, len(methods))
    x = np.arange(len(families))
    palette = ["#0F766E", "#14B8A6", "#D97706", "#F59E0B", "#1D4ED8", "#64748B"]

    for i, method in enumerate(methods):
        sub = df_f[df_f["method"] == method].groupby("family")[["total_distance", "num_vehicles", "time_s"]].mean()
        dist_vals = [sub.loc[f, "total_distance"] if f in sub.index else np.nan for f in families]
        veh_vals = [sub.loc[f, "num_vehicles"] if f in sub.index else np.nan for f in families]
        time_vals = [sub.loc[f, "time_s"] if f in sub.index else np.nan for f in families]
        offset = (i - (len(methods) - 1) / 2) * width
        col = palette[i % len(palette)]

        axes[0].bar(x + offset, dist_vals, width=width, color=col, label=method)
        axes[1].bar(x + offset, veh_vals, width=width, color=col, label=method)
        axes[2].bar(x + offset, time_vals, width=width, color=col, label=method)

    axes[0].set_title("Distance moyenne par famille (60 instances)")
    axes[0].set_ylabel("Distance totale moyenne")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(families)

    axes[1].set_title("Véhicules moyens par famille (60 instances)")
    axes[1].set_ylabel("Camions moyens")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(families)

    axes[2].set_title("Temps moyen par famille (s)")
    axes[2].set_ylabel("Temps d'exécution (s)")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(families)

    handles, lbls = axes[0].get_legend_handles_labels()
    fig.legend(handles, lbls, loc="upper center", ncol=min(4, len(methods)), frameon=True, bbox_to_anchor=(0.5, 1.02))
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path
