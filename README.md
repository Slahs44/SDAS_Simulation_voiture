# SDAS - Simulation de la vitesse v(x) sur un tronçon

Les vitesses sont en **km/h**, les positions en **mètres**.

On **génère des données simulées** = polynôme de vitesse (qui part de V0 et arrive à VL) + bruit, avec un point par
voiture et un écart-type σᵢ propre à chaque voiture (99,7 % des σᵢ entre α1 et α2). Puis on **retrouve** v(x)
à partir des seuls points, par maximum de vraisemblance (méthode du TP2 : ĉ = M⁻¹·w, borne de Cramér-Rao).
Explication détaillée : [docs/explications.md](docs/explications.md)
Formulation et questions pour le professeur : [docs/formulation.md](docs/formulation.md)

## Installation
```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## Le code (dossier src/vitesse/)
| Fichier | Contenu |
|---|---|
| `noise.py` | classe `Noise` : tire du bruit selon une loi choisie (pour l'instant : "normale"), avec un écart-type fixe (`sigma`) ou un écart-type σᵢ propre à chaque voiture (`sigma_range=(alpha1, alpha2)`) |
| `polynomial.py` | classe `SpeedPolynomial` : calcule c0..cd pour que v(0) = V0 et v(L) = VL. Si on ne donne pas les coefficients libres, ils sont choisis automatiquement (polynôme le plus proche de la limite de vitesse, sans la dépasser, accélération bornée) |
| `polynomial_tools.py` | fonctions utilisées par `SpeedPolynomial` : calcul des coefficients, vitesse, accélération (a = v·dv/dx), et recherche automatique des coefficients libres |
| `measurements.py` | 2 fonctions : `generate_positions` (positions au hasard) et `simulate_speeds` (vitesse + bruit) |
| `maximum_likelihood.py` | classe `MaximumLikelihood` : estime c0..cd (base `"canonique"` ou `"legendre"`) à partir des mesures par la méthode du TP2 (ĉ = M⁻¹·w), avec deux estimateurs : `"sigma_constant"` (un seul σ, non estimé) ou `"sigma_variable"` (σ_i connus, moindres carrés pondérés par 1/σ_i²) ; donne aussi l'information de Fisher et la borne de Cramér-Rao |

## Utilisation
```bash
pytest                                      # tests unitaires
python tests/mains/main_01_polynome.py      # le polynôme seul
python tests/mains/main_02_bruit.py         # le bruit seul : histogramme des sigma_i par voiture + histogramme du bruit
python tests/mains/main_03_simulation.py    # polynôme + bruit = points mesurés (couleur = sigma_i de la voiture)
python tests/mains/main_04_maximum_vraisemblance.py   # retrouver v(x) par maximum de vraisemblance
python tests/mains/main_05_comparaison_estimateurs.py # les 2 estimateurs (sigma constant / sigma_i connus) sur un même graphe
python tests/mains/main_06_etude_base.py           # base canonique vs Legendre : nuages des coefficients estimés (c_i, c_j), ellipses de la BCR, corrélations
python tests/mains/main_07_monte_carlo_estimateurs.py # main 5 répété N_C fois (une graine par nuage) : moyenne, variance des 2 estimateurs vs BCR
python tests/mains/main_08_bcr_selon_degre.py      # pour chaque degré d de 2 à D_MAX : N_C nuages, variance des 2 estimateurs vs BCR en fonction de d
python tests/mains/main_09_robustesse.py          # robustesse : erreur des 2 estimateurs en fonction de la proportion epsilon de voitures aberrantes
python tests/mains/main_10_ransac.py              # TP6 : RANSAC vs moindres carrés (histogrammes, biais/variance/EQM vs BCR, nombre de tirages)
python tests/mains/main_11_comparaison_robustes.py # TP6 : moindres carrés, détection itérative et RANSAC, puis erreur en fonction de epsilon
python tests/mains/main_12_selection_automatique.py # choix automatique itérative / RANSAC : le plus de voitures dans le tube ± X sigma_i
python tests/mains/main_13_ransac_iteratif.py      # RANSAC pour initialiser la détection itérative, et choix automatique entre les 3 méthodes
python tests/mains/main_14_polynome_creux.py       # même étude que le main 13 avec une vitesse à creux : V0 -> V_LIMITE -> V_MIN_LOCAL -> V_LIMITE -> VL
python src/vitesse/noise.py                 # vérification du sigma variable par voiture (règle des 3 sigma)
```
Chaque main (et chaque test) commence par une section **PARAMETRES** : c'est là qu'on change les valeurs.
Les figures sont sauvegardées dans `figures/` (à ajouter au `.gitignore`).
