"""Main 9 - Robustesse : que devient l'estimation quand une proportion epsilon de voitures est aberrante ?
(une voiture aberrante a une vitesse quelconque entre 0 et 1,5 · V_LIMITE ; voir src/vitesse/outliers.py)

Deux graphiques :
  - en haut : UNE simulation avec EPSILON % de voitures aberrantes. On trace l'estimation faite sur les données
    propres (même graine, epsilon = 0) et celle faite sur les données contaminées.
  - en bas : Monte-Carlo. Pour chaque epsilon de LISTE_EPSILON, on refait N_SIMULATIONS simulations et on trace
    l'erreur quadratique moyenne (racine) de la courbe estimée, pour chaque estimateur de ESTIMATEURS_MC
    (appliqués aux MEMES données). La ligne pointillée de même couleur est son niveau sans valeurs aberrantes
    (epsilon = 0) : un estimateur robuste devrait rester près de cette ligne quand epsilon augmente.

EPSILON = 0 redonne exactement les données de main_04 (l'interrupteur)."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vitesse.outliers import FACTEUR_MAX
from vitesse import MaximumLikelihood, Noise, Outliers, SpeedPolynomial, create_rng, generate_positions, simulate_speeds

# ----------------------------------------------------------------------
# 1. PARAMETRES  (modifie ici, pas dans le reste du script)
# ----------------------------------------------------------------------
LONGUEUR = 1500.0                       # longueur du tronçon [m]
V0 = 40.0                               # vitesse au début du tronçon [km/h]
VL = 35.0                               # vitesse à la fin du tronçon [km/h] (doit être <= V_LIMITE)
V_LIMITE = 90.0                         # limite de vitesse du tronçon [km/h] (aberrantes : entre 0 et 1,5 · V_LIMITE)
D = 4                                   # degré du polynôme
COEFS_LIBRES = None                     # None = calcul automatique ; ou une liste [c2, ..., cd]
ALPHA1, ALPHA2 = 2.0, 8.0               # plage des sigma_i [km/h] : 99,7 % des sigma_i entre ALPHA1 et ALPHA2
N_POINTS = 10000                         # nombre de points mesurés (= de voitures)
BASE = "canonique"                      # base des polynômes pour l'estimation : "canonique" ou "legendre"
ESTIMATEUR = "sigma_variable"           # estimateur du graphique du haut (voir maximum_likelihood.py)

EPSILON = 0.9                           # proportion de voitures aberrantes (0 = l'interrupteur : aucune, données inchangées)

# --- l'étude Monte-Carlo (graphique du bas) ---
ESTIMATEURS_MC = {                      # nom -> (couleur, marqueur, légende)   (mêmes couleurs que le main 7)
    "sigma_constant": ("tab:green", "s", "$\\sigma$ constant (TP2)"),
    "sigma_variable": ("tab:orange", "D", "$\\sigma_i$ connus (pondéré $1/\\sigma_i^2$)"),
}
LISTE_EPSILON = [0.0, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50]
N_SIMULATIONS = 100                     # simulations par point de la courbe

GRAINE = None                           # None = aléatoire (graine affichée) ; un entier = reproductible
AFFICHER = True                         # True : ouvre la fenêtre du graphique ; False : sauvegarde seulement


def simuler(vrai, epsilon, graine):
    """Une simulation complète : renvoie (x, v, sigmas, aberrants). Même graine -> mêmes données propres."""
    rng, _ = create_rng(graine)
    x = generate_positions(N_POINTS, LONGUEUR, rng)
    bruit = Noise("normale", rng=rng, sigma_range=(ALPHA1, ALPHA2))
    aberrants = Outliers(epsilon, V_LIMITE, rng)
    v = simulate_speeds(vrai, bruit, x, outliers=aberrants)
    return x, v, bruit.last_sigmas, aberrants


def erreur_courbe(vrai, x, v, sigmas, grille, estimateur):
    """Racine de l'erreur quadratique moyenne de la courbe estimée (sur la grille) [km/h], et l'estimation."""
    estimation = MaximumLikelihood(LONGUEUR, D, BASE, estimateur).fit(x, v, sigmas=sigmas)
    return np.sqrt(np.mean((estimation.speed(grille) - vrai.speed(grille)) ** 2)), estimation


def main():
    _, graine = create_rng(GRAINE)
    vrai = SpeedPolynomial(LONGUEUR, V0, VL, D, COEFS_LIBRES, speed_limit=V_LIMITE)
    grille = np.linspace(0, LONGUEUR, 300)

    # 1) Une simulation : données propres (epsilon = 0) et contaminées, avec la MÊME graine
    x, v_propre, sigmas, _ = simuler(vrai, 0.0, graine)
    _, v, _, aberrants = simuler(vrai, EPSILON, graine)
    rmse_propre, est_propre = erreur_courbe(vrai, x, v_propre, sigmas, grille, ESTIMATEUR)
    rmse_contamine, est_contamine = erreur_courbe(vrai, x, v, sigmas, grille, ESTIMATEUR)
    print(f"{aberrants.last_mask.sum()} voitures aberrantes sur {N_POINTS}")
    print(f"RMSE de la courbe : donnees propres {rmse_propre:.2f} km/h, contaminees {rmse_contamine:.2f} km/h")

    # 2) Monte-Carlo : RMSE moyenne en fonction de epsilon.
    #    Les mêmes graines sont utilisées pour chaque epsilon (seules les voitures aberrantes changent).
    graines = np.random.default_rng(graine).integers(0, 2**32, N_SIMULATIONS)
    #    Chaque jeu de données est donné à tous les estimateurs : la comparaison est faite à données égales.
    rmse = {nom: [] for nom in ESTIMATEURS_MC}
    for eps in LISTE_EPSILON:
        erreurs = {nom: [] for nom in ESTIMATEURS_MC}
        for g in graines:
            x_g, v_g, sigmas_g, _ = simuler(vrai, eps, int(g))
            for nom in ESTIMATEURS_MC:
                erreurs[nom].append(erreur_courbe(vrai, x_g, v_g, sigmas_g, grille, nom)[0])
        for nom in ESTIMATEURS_MC:
            rmse[nom].append(np.sqrt(np.mean(np.square(erreurs[nom]))))
    print("epsilon (RMSE en km/h) : " + "  ".join(f"{e:6.0%}" for e in LISTE_EPSILON))
    for nom in ESTIMATEURS_MC:
        print(f"{nom:<22} : " + "  ".join(f"{r:6.2f}" for r in rmse[nom]))
    print(f"graine utilisee : {graine}   (pour regenerer : GRAINE = {graine})")

    # 3) Tracer
    fig, (haut, bas) = plt.subplots(2, 1, figsize=(10, 9), layout="constrained",
                                    gridspec_kw={"height_ratios": [3, 2]})

    normaux = ~aberrants.last_mask
    haut.scatter(x[normaux], v[normaux], s=18, c="tab:gray", marker="+", linewidths=0.7, alpha=0.6,
                 label="voitures normales")
    haut.scatter(x[aberrants.last_mask], v[aberrants.last_mask], s=18, c="tab:red", marker="x", linewidths=0.8,
                 alpha=0.7, label=f"voitures aberrantes ({aberrants.last_mask.sum()})")
    haut.plot(grille, vrai.speed(grille), "b-", lw=2.2, label="vraie vitesse $v(x)$")
    haut.plot(grille, est_propre.speed(grille), "g--", lw=2,
              label=f"estimation, données propres : RMSE {rmse_propre:.2f} km/h")
    haut.plot(grille, est_contamine.speed(grille), color="tab:orange", ls="-.", lw=2,
              label=f"estimation, données contaminées : RMSE {rmse_contamine:.2f} km/h")
    haut.set_xlabel("position $x$ [m]")
    haut.set_ylabel("vitesse [km/h]")
    haut.set_title(f"Robustesse ({ESTIMATEUR}) : $\\varepsilon$ = {EPSILON:.0%}, aberrantes entre 0 et "
                   f"{FACTEUR_MAX * V_LIMITE:g} km/h (graine {graine})")
    haut.grid(alpha=0.3)
    haut.set_ylim(top=1.9 * V_LIMITE)                     # de la place en haut pour la légende
    haut.legend(fontsize=8, loc="upper center", ncols=2)

    tailles = {"sigma_constant": (10, "-", 4), "sigma_variable": (5, "--", 1.8)}   # les courbes se superposent
    for nom, (couleur, marqueur, legende) in ESTIMATEURS_MC.items():
        taille, style, trait = tailles[nom]
        bas.plot([100 * e for e in LISTE_EPSILON], rmse[nom], marker=marqueur, ms=taille, ls=style, lw=trait,
                 color=couleur, label=legende)
        bas.axhline(rmse[nom][LISTE_EPSILON.index(0.0)], color=couleur, ls=":", alpha=0.7,
                    label=f"{legende}, sans aberrantes ($\\varepsilon = 0$)")
    bas.set_xlabel("$\\varepsilon$ : proportion de voitures aberrantes [%]")
    bas.set_ylabel("RMSE de la courbe [km/h]")
    bas.set_title(f"Monte-Carlo : {N_SIMULATIONS} simulations par point")
    bas.grid(alpha=0.3)
    bas.legend(fontsize=9)

    dossier = Path(__file__).resolve().parents[2] / "figures"
    dossier.mkdir(exist_ok=True)
    fig.savefig(dossier / "09_robustesse.png", dpi=150)
    if AFFICHER:
        plt.show()


if __name__ == "__main__":
    main()
