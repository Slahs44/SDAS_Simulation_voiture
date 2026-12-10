"""Main 5 - Comparer les deux estimateurs du maximum de vraisemblance sur les MEMES mesures.
On simule des mesures (polynôme + bruit normal, un sigma_i par voiture), puis on estime le polynôme avec :
  - "sigma_constant" : TP2, on suppose le même sigma pour toutes les voitures (moindres carrés ordinaires) ;
  - "sigma_variable" : chaque voiture a son sigma_i, supposé connu (moindres carrés pondérés par 1 / sigma_i²).
Les deux estimations sont tracées sur le même graphe, avec en dessous leur erreur par rapport à la vraie courbe.

Une seule simulation ne suffit pas pour dire quel estimateur est le meilleur (le hasard peut favoriser l'un ou
l'autre). Une seconde figure fait donc un Monte-Carlo : pour chaque ALPHA2 de LISTE_ALPHA2, N_SIMULATIONS
simulations, et on trace la MSE moyenne de chaque courbe :

    MSE = moyenne sur les simulations de [ (1/L) · intégrale de 0 à L de (v_chapeau(x) - v(x))² dx ]

ainsi que le rapport MSE(sigma constant) / MSE(sigma_i connus), comparé au rapport théorique
moyenne(sigma_i²) · moyenne(1/sigma_i²) (le gain du pondéré pour estimer une constante)."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vitesse import MaximumLikelihood, Noise, SpeedPolynomial, create_rng, generate_positions, simulate_speeds

# ----------------------------------------------------------------------
# 1. PARAMETRES  (modifie ici, pas dans le reste du script)
# ----------------------------------------------------------------------
LONGUEUR = 1500.0                       # longueur du tronçon [m]
V0 = 40.0                               # vitesse au début du tronçon [km/h]
VL = 35.0                               # vitesse à la fin du tronçon [km/h] (doit être <= V_LIMITE)
V_LIMITE = 90.0                         # limite de vitesse du tronçon [km/h]
D = 6                                   # degré du polynôme
COEFS_LIBRES = None                     # None = calcul automatique ; ou une liste [c2, ..., cd]
ALPHA1, ALPHA2 = 2.0, 45.0               # plage des sigma_i [km/h] : 99,7 % des sigma_i entre ALPHA1 et ALPHA2
N_POINTS = 10000                          # nombre de points mesurés (= de voitures)
BASE = "canonique"                      # base des polynômes pour l'estimation : "canonique" ou "legendre"
D_ESTIME = D                            # degré utilisé pour l'estimation (en vrai il est « connu » : = D ; essaie D+1 ou D-1)
GRAINE = None                           # None = aléatoire (graine affichée) ; un entier = reproductible
AFFICHER = True                         # True : ouvre la fenêtre du graphique ; False : sauvegarde seulement

# --- Monte-Carlo : MSE moyenne des deux estimateurs en fonction de ALPHA2 (ALPHA1 et le reste inchangés) ---
LISTE_ALPHA2 = [4.0, 8.0, 15.0, 25.0, 35.0, 50.0]
N_SIMULATIONS = 200                     # simulations par valeur de ALPHA2

ESTIMATEURS = {                         # nom -> (couleur, style de trait, légende)
    "sigma_constant": ("tab:green", "--", "sigma constant (TP2)"),
    "sigma_variable": ("tab:orange", "-.", "sigma_i connus (pondéré 1/sigma_i²)"),
}


def mse_monte_carlo(vrai, alpha2, graines, grille):
    """MSE moyenne de la courbe pour chaque estimateur, et rapport théorique moyenne(sigma²)·moyenne(1/sigma²),
    sur des simulations avec sigma_i dans [ALPHA1, alpha2]."""
    mse = {nom: [] for nom in ESTIMATEURS}
    tous_sigmas = []
    for g in graines:
        rng, _ = create_rng(int(g))
        x = generate_positions(N_POINTS, LONGUEUR, rng)
        bruit = Noise("normale", rng=rng, sigma_range=(ALPHA1, alpha2))
        v = simulate_speeds(vrai, bruit, x)
        tous_sigmas.append(bruit.last_sigmas)
        for nom in ESTIMATEURS:
            est = MaximumLikelihood(LONGUEUR, D_ESTIME, BASE, nom).fit(x, v, sigmas=bruit.last_sigmas)
            mse[nom].append(np.mean((est.speed(grille) - vrai.speed(grille)) ** 2))
    s = np.concatenate(tous_sigmas)
    return {nom: np.mean(m) for nom, m in mse.items()}, np.mean(s ** 2) * np.mean(1 / s ** 2)


def figure_monte_carlo(vrai, graine, grille):
    """Seconde figure : MSE moyenne des deux estimateurs, et leur rapport, en fonction de ALPHA2."""
    graines = np.random.default_rng(graine).integers(0, 2**32, N_SIMULATIONS)   # mêmes graines pour chaque ALPHA2
    resultats = [mse_monte_carlo(vrai, a2, graines, grille) for a2 in LISTE_ALPHA2]
    mse = {nom: np.array([r[0][nom] for r in resultats]) for nom in ESTIMATEURS}
    rapport = mse["sigma_constant"] / mse["sigma_variable"]
    theorique = np.array([r[1] for r in resultats])

    print(f"\nMonte-Carlo ({N_SIMULATIONS} simulations par valeur, sigma_i dans [{ALPHA1}, ALPHA2]) :")
    print(f"{'ALPHA2':>7s} {'MSE sigma constant':>19s} {'MSE sigma_i connus':>19s} {'rapport':>8s} {'theorique':>10s}")
    for a2, mc, mv, r, t in zip(LISTE_ALPHA2, mse["sigma_constant"], mse["sigma_variable"], rapport, theorique):
        print(f"{a2:7.1f} {mc:15.3f} km²/h² {mv:15.3f} km²/h² {r:8.2f} {t:10.2f}")

    fig, (gauche, droite) = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    for nom, (couleur, style, legende) in ESTIMATEURS.items():
        gauche.plot(LISTE_ALPHA2, mse[nom], "o", color=couleur, ls=style, lw=2, label=legende)
    gauche.set_yscale("log")
    gauche.set_xlabel("ALPHA2 [km/h]  (sigma_i dans [ALPHA1, ALPHA2])")
    gauche.set_ylabel("MSE moyenne de la courbe [km²/h²] (échelle log)")
    gauche.set_title("Les deux estimateurs se dégradent quand le bruit augmente")
    gauche.grid(alpha=0.3, which="both")
    gauche.legend(fontsize=9)

    droite.plot(LISTE_ALPHA2, rapport, "o-", color="tab:red", lw=2, label="MSE(sigma constant) / MSE(sigma_i connus)")
    droite.plot(LISTE_ALPHA2, theorique, "s--", color="gray", label="théorique : moy(sigma²) · moy(1/sigma²)")
    droite.axhline(1.0, color="k", lw=1, ls=":", label="1 = les deux estimateurs se valent")
    droite.set_xlabel("ALPHA2 [km/h]  (sigma_i dans [ALPHA1, ALPHA2])")
    droite.set_ylabel("rapport des MSE")
    droite.set_title("Combien de fois le pondéré est meilleur")
    droite.set_ylim(bottom=0.9)
    droite.grid(alpha=0.3)
    droite.legend(fontsize=9)

    fig.suptitle(f"Monte-Carlo : {N_SIMULATIONS} simulations par point, {N_POINTS} voitures, degré {D_ESTIME}, "
                 f"ALPHA1 = {ALPHA1} km/h (graine {graine})")
    return fig


def main():
    rng, graine = create_rng(GRAINE)

    # 1) Simuler les mesures à partir du vrai polynôme
    vrai = SpeedPolynomial(LONGUEUR, V0, VL, D, COEFS_LIBRES, speed_limit=V_LIMITE)
    x = generate_positions(N_POINTS, LONGUEUR, rng)
    bruit = Noise("normale", rng=rng, sigma_range=(ALPHA1, ALPHA2))
    v = simulate_speeds(vrai, bruit, x)
    sigmas = bruit.last_sigmas
    sigma_global_vrai = np.sqrt(np.mean(sigmas ** 2))              # écart-type global du bruit simulé

    # 2) Estimer avec les deux estimateurs, sur les mêmes mesures (sigmas ne sert qu'à "sigma_variable")
    estimations = {nom: MaximumLikelihood(LONGUEUR, D_ESTIME, BASE, nom).fit(x, v, sigmas=sigmas)
                   for nom in ESTIMATEURS}

    # 3) Comparer à la vérité
    grille = np.linspace(0, LONGUEUR, 300)
    vraie_courbe = vrai.speed(grille)
    print(f"sigma_i : de {sigmas.min():.2f} a {sigmas.max():.2f} km/h (sigma global {sigma_global_vrai:.2f} km/h)")
    print("coefficients vrais                       :", np.round(vrai.coefficients, 2))
    erreurs = {}
    for nom, est in estimations.items():
        erreurs[nom] = est.speed(grille) - vraie_courbe
        print(f"coefficients estimes ({nom:22s}) :", np.round(est.canonical_coefficients, 2))
    print()
    print(f"{'estimateur':22s} {'RMSE courbe':>12s} {'erreur max':>11s}   ecarts-types de la BCR")
    for nom, est in estimations.items():
        e = erreurs[nom]
        print(f"{nom:22s} {np.sqrt(np.mean(e ** 2)):9.2f} km/h {np.abs(e).max():7.2f} km/h   "
              f"{np.round(np.sqrt(np.diag(est.crb(sigma=sigma_global_vrai))), 2)}")   # sigma : pour "sigma_constant"
    print(f"graine utilisee : {graine}   (pour regenerer : GRAINE = {graine})")

    # 4) Tracer : en haut les mesures et les deux estimations, en bas l'erreur de chaque estimation
    fig, (haut, bas) = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True, layout="constrained",
                                    gridspec_kw={"height_ratios": [3, 1.3]})

    # Les mesures sont colorées selon leur sigma_i : les voitures précises (foncées) pèsent plus pour "sigma_variable"
    nuage = haut.scatter(x, v, c=sigmas, cmap="viridis_r", marker="+", linewidths=0.8, vmin=ALPHA1, vmax=ALPHA2, s=22, alpha=0.8,
                         label=f"mesures ({N_POINTS} voitures)")
    fig.colorbar(nuage, ax=[haut, bas], pad=0.01, label="sigma_i de la voiture [km/h]")
    haut.plot(grille, vraie_courbe, "b-", lw=2.2, label="vraie vitesse v(x)")
    for nom, (couleur, style, legende) in ESTIMATEURS.items():
        rmse = np.sqrt(np.mean(erreurs[nom] ** 2))
        haut.plot(grille, estimations[nom].speed(grille), color=couleur, ls=style, lw=2,
                  label=f"{legende} : RMSE {rmse:.2f} km/h")
    haut.set_ylabel("vitesse [km/h]")
    haut.set_title(f"Deux estimateurs du maximum de vraisemblance (degré {D_ESTIME}, base {BASE})\n"
                   f"sigma_i dans [{ALPHA1}, {ALPHA2}] km/h, graine {graine}")
    haut.grid(alpha=0.3)
    haut.legend(fontsize=9)

    bas.axhline(0.0, color="b", lw=1)
    for nom, (couleur, style, legende) in ESTIMATEURS.items():
        bas.plot(grille, erreurs[nom], color=couleur, ls=style, lw=2, label=legende)
    bas.set_xlabel("position x [m]")
    bas.set_ylabel("estimation - vraie [km/h]")
    bas.grid(alpha=0.3)

    dossier = Path(__file__).resolve().parents[2] / "figures"
    dossier.mkdir(exist_ok=True)
    fig.savefig(dossier / "05_comparaison_estimateurs.png", dpi=150)

    # 5) Monte-Carlo : MSE moyenne des deux estimateurs en fonction de ALPHA2
    figure_monte_carlo(vrai, graine, grille).savefig(dossier / "05_comparaison_mse.png", dpi=150)
    if AFFICHER:
        plt.show()


if __name__ == "__main__":
    main()
