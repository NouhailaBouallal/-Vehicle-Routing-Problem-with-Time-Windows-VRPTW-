# -*- coding: utf-8 -*-
"""
START_ICI_SPYDER.py
===================
Ouvrez CE FICHIER dans Spyder et appuyez sur F5 (ou Ctrl+Entrée cellule par cellule) !

Ce script vérifie automatiquement l'installation des bibliothèques puis lance
les 3 scripts du projet dans l'ordre :
  1. main_spyder.py                   -> PPTX (8 clients) + Exact (n=5..10) + C1_10_1 (1000 clients) + 6 familles
  2. run_all_60_exact_subinstances.py -> 3 méthodes × 2 algorithmes sur TOUS les 60 fichiers (n=8)
  3. run_all_60_instances.py          -> Heuristiques & Métaheuristiques sur TOUS les 60 fichiers (1000 clients = 60 000 clients)

Note : mettez RUN_FULL_60 = False si vous voulez seulement un test rapide (~30 s).
"""

# %% [0] Vérification de l'environnement Spyder
import os
import runpy
import sys

try:
    PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    PROJECT_DIR = os.getcwd()

os.chdir(PROJECT_DIR)
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

for pkg in ["numpy", "pandas", "matplotlib", "scipy"]:
    try:
        __import__(pkg)
    except ImportError as exc:
        raise ImportError(
            f"Le module '{pkg}' n'est pas installé. "
            "Exécutez dans Anaconda Prompt : pip install -r requirements.txt"
        ) from exc

RUN_MAIN = True
RUN_ALL_60_EXACT_N8 = True
RUN_ALL_60_FULL_1000 = True

print("=" * 75)
print("  LANCEMENT COMPLET DU PROJET VRPTW POUR SPYDER")
print(f"  Dossier : {PROJECT_DIR}")
print("=" * 75)

# %% [1] Exécution principale (PPTX + Exact n=5..10 + C1_10_1 1000 + 6 familles)
if RUN_MAIN:
    runpy.run_path(os.path.join(PROJECT_DIR, "main_spyder.py"), run_name="__main__")

# %% [2] Comparaison Exacte vs Approchée des 6 algorithmes sur les 60 fichiers (n=8)
if RUN_ALL_60_EXACT_N8:
    runpy.run_path(os.path.join(PROJECT_DIR, "run_all_60_exact_subinstances.py"), run_name="__main__")

# %% [3] Benchmark complet sur les 60 fichiers à 1000 clients (60 000 clients au total)
if RUN_ALL_60_FULL_1000:
    runpy.run_path(os.path.join(PROJECT_DIR, "run_all_60_instances.py"), run_name="__main__")

print("\nTOUT EST TERMINÉ ! Consultez results/tables/ et results/plots/.")
