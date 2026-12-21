# Guide Détaillé — Projet VRPTW sous Spyder (3 Méthodes × 2 Algorithmes)

Ce guide explique **étape par étape** comment ouvrir, exécuter, comprendre et présenter le projet VRPTW réalisé sur **les données réelles Gehring & Homberger (60 instances × 1 000 clients = 60 000 clients)** ainsi que sur **l'étude de cas PPTX (8 clients)**.

---

## 1. Est-ce que les données Homberger (ZIP) sont bonnes pour ce sujet ?

**Oui — ce sont d'excellentes données académiques**, parmi les plus célèbres au monde pour le problème VRPTW (*Vehicle Routing Problem with Time Windows*, Gehring & Homberger 1999, extension du benchmark de Solomon 1987).

| Famille | Nb fichiers | Clients / fichier | Capacité `Q` | Service | Fenêtres horaires | Répartition géographique |
|---|---|---|---|---|---|---|
| **C1** | 10 | 1 000 | 200 | 90 | Étroites (courtes) | Groupés (*Clustered*) |
| **C2** | 10 | 1 000 | 700 | 90 | Larges | Groupés (*Clustered*) |
| **R1** | 10 | 1 000 | 200 | 10 | Très étroites | Aléatoires (*Random*) |
| **R2** | 10 | 1 000 | 1 000 | 10 | Larges | Aléatoires (*Random*) |
| **RC1** | 10 | 1 000 | 200 | 10 | Étroites | Mixtes (*Random + Clustered*) |
| **RC2** | 10 | 1 000 | 1 000 | 10 | Larges | Mixtes (*Random + Clustered*) |

**Point scientifique clé à expliquer au jury / à la prof :**
- Les 60 fichiers sont **100 % propres** (aucune donnée manquante, chaque client pris seul est faisable depuis le dépôt).
- Ils correspondent exactement aux colonnes du VRPTW dans votre PPTX (`XCOORD`, `YCOORD`, `DEMAND`, `READY TIME`, `DUE DATE`, `SERVICE TIME`, `CAPACITY`).
- Comme l'explique le cours (page 7) : *« Quand le problème est trop grand, les algorithmes exacts mettent des années. »*
  - Donc la **bonne démarche scientifique** est :
    1. Appliquer la **Méthode Exacte** sur des **sous-instances réelles** extraites du dataset (`n = 5..10`) et sur l'exemple PPTX (`n = 8`) pour garantir l'optimum global et montrer l'explosion exponentielle du temps.
    2. Appliquer les **Heuristiques** et **Métaheuristiques** sur les **instances complètes de 1 000 clients** (et sur les **60 fichiers** via `run_all_60_instances.py`).

---

## 2. Structure des 3 Méthodes × 2 Algorithmes (demandée par la prof)

| Méthode | Algorithme 1 | Algorithme 2 | Rôle dans le cours (`106677_(2).pdf`) |
|---|---|---|---|
| **1. Méthode Exacte** | **Branch & Bound** (Séparation & Évaluation) | **Programmation Dynamique** (Held-Karp + partition DP) | Garantit l'optimum global (pages 9–12). *Bonus inclus : Force Brute & MILP (HiGHS).* |
| **2. Méthode Heuristique** | **Plus Proche Voisin (NN)** | **Algorithme Glouton par échéance (Greedy EDD)** | Rapide, suit le modèle `glouton(elements)` du cours (page 20) et la PPTX. *Bonus inclus : `2-opt`.* |
| **3. Méthode Métaheuristique** | **Recuit Simulé (SA)** | **Algorithme Génétique (GA)** | Échappe aux optima locaux (page 13). *Bonus inclus : Colonies de Fourmis (ACO).* |

> **Remarque transparence sur le PDF du cours (`106677_(2).pdf`) :**
> Toutes les notions VRPTW / optimisation combinatoire (pages 1–15, 17, 19–20) sont implémentées. Les pages 16 et 18 du PDF sont des photos d'un tableau blanc de code **R Shiny** (un autre cours).

---

## 3. Architecture des fichiers du projet

```text
vrptw_project/
├── data/
│   ├── homberger_1000/         # Les 60 fichiers .TXT extraits du ZIP
│   └── dataset_summary.csv     # Résumé statistique complet des 60 instances
├── results/
│   ├── tables/                 # Tous les résultats comparatifs en CSV
│   └── plots/                  # Tous les graphiques haute résolution en PNG
├── vrptw_core.py               # Données, distances, contraintes, voisinages N(s)
├── exact_methods.py            # Branch & Bound, DP, Force Brute, MILP (HiGHS)
├── heuristics.py               # Nearest Neighbor, Greedy EDD, 2-opt, LS complète
├── metaheuristics.py           # Recuit Simulé (SA), GA, ACO
├── visualization.py            # Génération des cartes de tournées et graphiques
├── main_spyder.py                   # Script principal découpé en cellules # %% pour Spyder
├── run_all_60_exact_subinstances.py # 3 méthodes × 2 algorithmes sur TOUS les 60 fichiers (n=8)
├── run_all_60_instances.py          # Heuristiques & Métaheuristiques sur les 60 fichiers (1000 clients)
├── START_ICI_SPYDER.py              # Lanceur tout-en-un : ouvrez et appuyez sur F5 !
├── test_verify.py                   # Tests automatisés (optimum exact & faisabilité 100%)
├── requirements.txt                 # Dépendances Python (déjà incluses dans Anaconda/Spyder)
└── GUIDE_SPYDER_DETAILLE.md         # Ce guide complet
```

---

## 4. Comment exécuter le projet dans Spyder (pas à pas)

1. **Installer / vérifier les bibliothèques** (normalement déjà incluses dans Anaconda/Spyder) :
   Ouvrir *Anaconda Prompt* (ou le terminal) et exécuter si besoin :
   ```bash
   pip install -r requirements.txt
   ```
2. **Ouvrir le dossier dans Spyder** :
   - Lancer **Spyder**.
   - Dans la barre en haut à droite (*Working directory*), sélectionner le dossier `vrptw_project/`.
   - **Option rapide tout-en-un** : ouvrir **`START_ICI_SPYDER.py`** et appuyer sur **`F5`**.
3. **Ou exécuter `main_spyder.py` cellule par cellule (`Ctrl + Entrée`)** :
   - **Cellule `[0]`** : Imports et configuration automatique des dossiers.
   - **Cellule `[1]`** : Exploration et résumé statistique des 60 fichiers Homberger.
   - **Cellule `[2]`** : Validation sur l'exemple PPTX (8 clients) — reproduit NN (`110.3 km`), Greedy (`133.1 km`), améliore avec SA/GA (`105.5 km`), et prouve l'optimum global (`100.3 km`).
   - **Cellule `[3]`** : Méthode Exacte (B&B vs DP vs Force Brute) sur sous-instances réelles `C1_10_1` (`n = 5..10`) + graphique d'explosion exponentielle.
   - **Cellule `[4]`** : Comparaison complète sur l'instance réelle `C1_10_1` à **1 000 clients** + carte des tournées + courbes de convergence SA / GA / ACO.
   - **Cellule `[5]`** : Comparaison sur les **6 familles** Homberger (`C1, C2, R1, R2, RC1, RC2`).
4. **Pour les résultats exacts sur TOUS les 60 fichiers (`n = 8`)** :
   - Ouvrir **`run_all_60_exact_subinstances.py`** et appuyer sur **`F5`** (~14 s).
   - Prouve `B&B == DP` sur **60/60 fichiers** et calcule l'écart moyen exact : `NN +30.79%`, `EDD +34.90%`, `SA +5.83%`, `GA +1.79%`.
5. **Pour lancer TOUTES les 60 instances à 1 000 clients (60 000 clients)** :
   - Ouvrir **`run_all_60_instances.py`** dans Spyder et appuyer sur **`F5`** (~3 min).
   - Les fichiers finaux sont enregistrés dans `results/tables/` et `results/plots/`.
6. **Pour lancer la vérification automatique** :
   - Ouvrir **`test_verify.py`** et appuyer sur **`F5`**.

---

## 5. Paramètres clés et indicateurs mesurés

Chaque algorithme est évalué sur :
- **`total_distance`** : distance totale parcourue (à minimiser)
- **`num_vehicles`** : nombre de camions utilisés
- **`total_duration`** : durée totale des tournées (trajet + attente + service)
- **`total_wait_time`** : temps d'attente avant l'ouverture `a_i`
- **`tw_compliance_pct`** : pourcentage des fenêtres horaires respectées (**100 % requis**)
- **`feasible`** : respect total de la capacité, des créneaux horaires, du retour au dépôt et unicité des visites
- **`time_s`** : temps d'exécution en secondes (`time.perf_counter()`)
- **`gap_vs_best_pct`** : écart en % par rapport à la meilleure solution trouvée

---

## 6. Idées fortes pour votre présentation orale / PPTX

1. **Comparaison réelle vs fictive** : sur l'étude de cas PPTX (8 clients), `NN + 2-opt` donnait `107.9–108.1 km` (un *minimum local*), alors que la méthode exacte prouve que le vrai *minimum global* est **`100.3 km`** (`Camion 1: D -> C1 -> C2 -> C8 -> C7 -> D`, `Camion 2: D -> C6 -> C5 -> C3 -> C4 -> D`) — soit **-7.2 % de distance en moins** !
2. **Pourquoi les méthodes exactes ne passent pas à `n = 1 000`** : montrez le graphique `02_exact_scalability.png` — le temps grimpe exponentiellement dès `n = 10` !
3. **Complémentarité des heuristiques selon la structure des données** :
   - Quand les clients sont **groupés / créneaux serrés** (`C1`, `C2`, `R1`, `RC1`), **Greedy (EDD)** bat largement NN (jusqu'à **3× plus court** sur `C2_10_1` !).
   - Quand les créneaux sont **larges** (`R2`, `RC2`), **Nearest Neighbor (NN)** bat Greedy (EDD).
4. **Supériorité des métaheuristiques** : **Recuit Simulé (SA)** et **Algorithme Génétique (GA)** améliorent les solutions heuristiques sur les grandes instances réelles de 1 000 clients en quelques secondes tout en respectant **100 % des contraintes**.
