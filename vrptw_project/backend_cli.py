# -*- coding: utf-8 -*-
"""
backend_cli.py  -  VERSION FINALE - pont entre vrptw_project et l'interface R Shiny (app.R)
A placer dans le dossier vrptw_project (a cote de vrptw_core.py, heuristics.py, ...).

Deux modes :
  --mode run    : UNE instance, plusieurs tailles (ex 10,500,1000) et plusieurs algorithmes
  --mode multi  : PLUSIEURS instances d'un dossier (6 familles ou les 60), reprenable

Codes des algorithmes :
  exactes        : bb, dp, bf, milp
  heuristiques   : nn, edd, ls2, ls
  metaheuristiques : sa, ga, aco
"""
import os, sys, csv, argparse, traceback
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vrptw_core import load_homberger_instance, format_result_row
from exact_methods import solve_branch_and_bound, solve_dynamic_programming, solve_brute_force, solve_milp
from heuristics import solve_greedy_edd, solve_nearest_neighbor, solve_local_search_2opt, solve_local_search_full
from metaheuristics import solve_simulated_annealing, solve_genetic_algorithm, solve_ant_colony

ORDRE = ["bf", "bb", "dp", "milp", "nn", "edd", "ls2", "ls", "sa", "ga", "aco"]
LABEL = {"bf": ("Force Brute", "Exacte"), "bb": ("Branch & Bound", "Exacte"),
         "dp": ("Programmation Dynamique", "Exacte"), "milp": ("MILP (HiGHS)", "Exacte"),
         "nn": ("Nearest Neighbor (NN)", "Heuristique"), "edd": ("Greedy (EDD)", "Heuristique"),
         "ls2": ("NN + 2-opt", "Heuristique"), "ls": ("Recherche locale complete", "Heuristique"),
         "sa": ("Recuit Simule (SA)", "Metaheuristique"), "ga": ("Algorithme Genetique (GA)", "Metaheuristique"),
         "aco": ("Colonies de Fourmis (ACO)", "Metaheuristique")}
# taille maximale (nb de clients) au-dela de laquelle l'algorithme exact est saute
LIMITE = {"bf": 8, "dp": 12, "bb": 20, "milp": 15}


def appeler(code, inst, a, cache):
    def nn():
        if "nn" not in cache:
            cache["nn"] = solve_nearest_neighbor(inst)
        return cache["nn"]

    def edd():
        if "edd" not in cache:
            cache["edd"] = solve_greedy_edd(inst)
        return cache["edd"]

    if code == "bf":
        return solve_brute_force(inst, max_n=8, time_limit_s=a.temps_exact)
    if code == "bb":
        return solve_branch_and_bound(inst, time_limit_s=a.temps_exact)
    if code == "dp":
        return solve_dynamic_programming(inst, max_n=12, time_limit_s=a.temps_exact)
    if code == "milp":
        return solve_milp(inst, time_limit_s=a.temps_exact)
    if code == "nn":
        return nn()
    if code == "edd":
        return edd()
    if code == "ls2":
        return solve_local_search_2opt(inst, initial_routes=nn()["routes"], method_name="NN + 2-opt")
    if code == "ls":
        return solve_local_search_full(inst, initial_routes=edd()["routes"], time_limit_s=a.temps_ls,
                                       method_name="Recherche locale complete")
    if code == "sa":
        return solve_simulated_annealing(inst, initial_routes=None, initial_temp=350.0, min_temp=0.1,
                                         alpha=0.9992, max_iterations=30000, time_limit_s=a.temps_meta, seed=42)
    if code == "ga":
        return solve_genetic_algorithm(inst, pop_size=24, generations=40, time_limit_s=a.temps_meta,
                                       polish_best_2opt=True, seed=42)
    if code == "aco":
        return solve_ant_colony(inst, n_ants=8, n_iterations=15, candidate_k=25, time_limit_s=a.temps_meta, seed=42)
    raise ValueError(code)


def hist_series(h):
    """Convertit res["history"] (dict de listes) en lignes (serie, x, y)."""
    out = []

    def ajouter(nom, xs, ys):
        m = min(len(xs), len(ys))
        if m == 0:
            return
        step = max(1, m // 300)
        idx = list(range(0, m, step))
        if idx[-1] != m - 1:
            idx.append(m - 1)
        for i in idx:
            try:
                x = float(xs[i]); y = float(ys[i])
            except Exception:
                continue
            if y == y and abs(y) != float("inf"):
                out.append((nom, x, y))

    if isinstance(h, dict):
        xk = next((k for k in ("iteration", "generation") if k in h), None)
        for nom, ys in h.items():
            if nom == xk or not hasattr(ys, "__len__"):
                continue
            xs = list(h[xk]) if xk else list(range(len(ys)))
            ajouter(nom, xs, list(ys))
    elif h:
        ys = []
        for e in h:
            ys.append(e[1] if hasattr(e, "__len__") and len(e) >= 2 else e)
        ajouter("best", list(range(len(ys))), ys)
    return out


def est_instance(chemin):
    try:
        with open(chemin, "r", errors="ignore") as f:
            txt = f.read(2000)
        return "CAPACITY" in txt and "XCOORD" in txt
    except OSError:
        return False


def famille(nom):
    n = os.path.splitext(os.path.basename(nom))[0].upper()
    if "_" in n:
        return n.split("_")[0]
    return n[:3] if n.startswith("RC") else n[:2]


def liste_algos(txt):
    voulus = [x.strip() for x in txt.split(",")]
    return [c for c in ORDRE if c in voulus]


# ==========================================================
# MODE RUN : une instance, plusieurs tailles
# ==========================================================
def mode_run(a):
    os.makedirs(a.out, exist_ok=True)
    algos = liste_algos(a.algos)
    full = load_homberger_instance(a.fichier)
    nmax = full.n_customers
    tailles = sorted({min(int(x), nmax) for x in a.tailles.replace(" ", ",").split(",") if x.strip()}) or [nmax]
    print("Instance : %s | clients : %d | tailles : %s | algorithmes : %s" %
          (full.name, nmax, tailles, ", ".join(LABEL[c][0] for c in algos)), flush=True)

    rows = []
    f_rou = open(os.path.join(a.out, "routes.csv"), "w", newline="", encoding="utf-8")
    f_con = open(os.path.join(a.out, "convergence.csv"), "w", newline="", encoding="utf-8")
    w_rou = csv.writer(f_rou); w_con = csv.writer(f_con)
    w_rou.writerow(["Taille", "Algorithme", "Route", "Ordre", "Client"])
    w_con.writerow(["Taille", "Algorithme", "Serie", "X", "Y"])

    for k in tailles:
        inst = full if k == nmax else full.subset(list(range(1, k + 1)), suffix="n%d" % k)
        print("\n===== %d clients =====" % k, flush=True)
        cache = {}
        for code in algos:
            label, cat = LABEL[code]
            if code in LIMITE and k > LIMITE[code]:
                print("%-28s saute (n=%d > %d : explosion combinatoire)" % (label, k, LIMITE[code]), flush=True)
                continue
            try:
                res = appeler(code, inst, a, cache)
                routes = res.get("routes") or []
                if not routes:
                    print("%-28s aucune solution (%s)" % (label, res.get("status", "?")), flush=True)
                    continue
                if "status" in res:
                    row = format_result_row(label, cat, routes, inst, res["time_s"], {"status": res["status"]})
                else:
                    row = format_result_row(label, cat, routes, inst, res["time_s"])
                row = dict(row); row["Taille"] = k; row["method"] = label; row["category"] = cat
                rows.append(row)
                pd.DataFrame(rows).to_csv(os.path.join(a.out, "resultats.csv"), index=False, encoding="utf-8")
                for ri, r in enumerate(routes, 1):
                    for o, c in enumerate([0] + list(r) + [0]):
                        w_rou.writerow([k, label, ri, o, c])
                f_rou.flush()
                for serie, x, y in hist_series(res.get("history")):
                    w_con.writerow([k, label, serie, x, y])
                f_con.flush()
                print("%-28s veh=%3d  dist=%10.2f  temps=%8.2fs  %s" %
                      (label, len(routes), res.get("distance", float("nan")), res["time_s"], res.get("status", "")), flush=True)
            except Exception as ex:
                print("ERREUR %s : %s" % (label, ex), flush=True)
                traceback.print_exc()
    f_rou.close(); f_con.close()
    print("\nTERMINE", flush=True)
    open(os.path.join(a.out, "done.txt"), "w").write("ok")


# ==========================================================
# MODE MULTI : plusieurs instances (6 familles ou toutes), reprenable
# ==========================================================
def mode_multi(a):
    os.makedirs(a.out, exist_ok=True)
    algos = [c for c in liste_algos(a.algos) if c not in LIMITE]   # pas d'exact sur 1000 clients
    fichiers = []
    for root, _, files in os.walk(a.dossier):
        for f in files:
            if f.lower().endswith(".txt") and est_instance(os.path.join(root, f)):
                fichiers.append(os.path.join(root, f))
    fichiers.sort()
    filtre = [x.strip().lower() for x in (a.filtre or "").split(",") if x.strip()]
    if filtre:
        fichiers = [f for f in fichiers if os.path.splitext(os.path.basename(f))[0].lower() in filtre]
    chemin_csv = os.path.join(a.out, "multi.csv")
    df = pd.read_csv(chemin_csv) if os.path.exists(chemin_csv) else pd.DataFrame()
    faites = set(df["Instance"].unique()) if len(df) else set()
    print("Dossier : %s | instances : %d | deja faites : %d | algorithmes : %s" %
          (a.dossier, len(fichiers), len(faites), ", ".join(LABEL[c][0] for c in algos)), flush=True)

    for i, chemin in enumerate(fichiers, 1):
        nom = os.path.splitext(os.path.basename(chemin))[0].upper()
        if nom in faites:
            continue
        print("\n[%d/%d] %s" % (i, len(fichiers), nom), flush=True)
        try:
            inst = load_homberger_instance(chemin)
        except Exception as ex:
            print("ERREUR lecture %s : %s" % (nom, ex), flush=True)
            continue
        cache = {}; lignes = []
        for code in algos:
            label, cat = LABEL[code]
            try:
                res = appeler(code, inst, a, cache)
                routes = res.get("routes") or []
                if not routes:
                    continue
                row = dict(format_result_row(label, cat, routes, inst, res["time_s"]))
                row["Instance"] = nom; row["Famille"] = famille(nom); row["method"] = label; row["category"] = cat
                row["Taille"] = inst.n_customers
                lignes.append(row)
                print("   %-28s veh=%3d  dist=%10.2f  temps=%7.2fs" %
                      (label, len(routes), res.get("distance", float("nan")), res["time_s"]), flush=True)
            except Exception as ex:
                print("   ERREUR %s : %s" % (label, ex), flush=True)
                traceback.print_exc()
        if lignes:
            df = pd.concat([df, pd.DataFrame(lignes)], ignore_index=True)
            df.to_csv(chemin_csv, index=False, encoding="utf-8")
    print("\nTERMINE", flush=True)
    open(os.path.join(a.out, "done.txt"), "w").write("ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="run", choices=["run", "multi"])
    ap.add_argument("--fichier", default="")
    ap.add_argument("--tailles", default="")
    ap.add_argument("--dossier", default="")
    ap.add_argument("--filtre", default="")
    ap.add_argument("--algos", default="nn,edd,sa,ga")
    ap.add_argument("--temps-exact", dest="temps_exact", type=float, default=15)
    ap.add_argument("--temps-ls", dest="temps_ls", type=float, default=10)
    ap.add_argument("--temps-meta", dest="temps_meta", type=float, default=30)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.mode == "run":
        mode_run(a)
    else:
        mode_multi(a)


if __name__ == "__main__":
    main()
