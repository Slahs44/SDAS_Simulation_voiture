"""Main 11 - Les estimateurs face aux voitures aberrantes : les trois du TP6, moindres carrés (LMS), détection
itérative, RANSAC, et la méthode convolution (régression de Welsch, explications.md section 7.10).
Voir src/vitesse/robust.py.

Partie 1, comme EtudeRobustesse.m avec choix_estimateur = 4 : pour EPSILON % de voitures aberrantes, le plan
d'expérience est FIXE (positions, sigma_i, voitures aberrantes et leurs vitesses) et on retire N_TIRAGES fois le bruit
des voitures normales. Terminal : biais, variance, EQM (± précision) comparés à la BCR du TP6 (éq. 6, calculée sur
les voitures non aberrantes). Figures : une réalisation, histogrammes des ĉ_n.

Partie 2, « en fonction de eta » (questions 5, 8 et 11 du TP) : pour chaque epsilon de LISTE_EPSILON, même chose avec
N_TIRAGES_BALAYAGE tirages, et on trace la racine de l'erreur quadratique moyenne de la COURBE estimée [km/h].
La ligne noire est la même grandeur calculée avec la BCR : la meilleure précision possible sur la courbe.
Même graine pour tous les epsilon : mêmes positions et mêmes sigma_i, et les voitures aberrantes d'un epsilon
restent aberrantes pour les epsilon plus grands.

Pour ajouter ou enlever un estimateur des graphes (par exemple la détection itérative après UNE itération, ou RANSAC
sans l'étape (C)), commenter ou décommenter sa ligne dans ESTIMATEURS."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vitesse import (IterativeRejection, MaximumLikelihood, Noise, Outliers, Ransac, SpeedPolynomial,
                     convolution_welsch, create_rng, generate_positions)
from vitesse.maximum_likelihood import basis_matrix, normal_matrix

# ----------------------------------------------------------------------
# 1. PARAMETRES  (modifie ici, pas dans le reste du script)
# ----------------------------------------------------------------------
LONGUEUR = 1500.0                       # longueur du tronçon [m]
V0 = 40.0                               # vitesse au début du tronçon [km/h]
VL = 35.0                               # vitesse à la fin du tronçon [km/h] (doit être <= V_LIMITE)
V_LIMITE = 90.0                         # limite de vitesse [km/h] (aberrantes : entre 0 et 1,5 · V_LIMITE)
D = 4                                   # degré du polynôme (RANSAC tire D + 1 voitures)
COEFS_LIBRES = None                     # None = calcul automatique ; ou une liste [c2, ..., cd]
ALPHA1, ALPHA2 = 2.0, 8.0               # plage des sigma_i [km/h] : 99,7 % des sigma_i entre ALPHA1 et ALPHA2
N_POINTS = 1000                         # nombre de voitures
BASE = "canonique"                      # base des polynômes pour l'estimation : "canonique" ou "legendre"
MOINDRES_CARRES = "sigma_variable"      # "sigma_variable" (pondérés 1/sigma_i²) ou "sigma_constant" (TP2)

EPSILON = 0.3                           # partie 1 : proportion de voitures aberrantes (TP6 : p_ab)
N_TIRAGES = 1000                        # partie 1 : nombre de tirages du bruit (TP6 : nb_tirages)

# --- réglages des estimateurs robustes (mêmes paramètres que EtudeRobustesse.m) ---
SEUIL = 3.0                             # seuil de détection T_i = SEUIL · sigma_i (TP6 : seuil = 3*sigma)
NB_IT_MAX_ITERATIF = 2000                # détection itérative : nombre maximal d'itérations (TP6 : nb_it_max)
NB_IT_RANSAC = 2000                     # RANSAC : nombre MAXIMAL de tirages de D + 1 voitures (TP6 : nb_it_RANSAC)
P_RANSAC = 0.999                        # RANSAC : proba d'avoir tiré au moins une fois D + 1 bonnes voitures
                                        # (TP6 : p_ransac) ; None : exactement NB_IT_RANSAC tirages
H_WELSCH = 2.9846                       # convolution (Welsch) : largeur de la gaussienne, en unités de sigma_i
                                        # (95 % d'efficacité sur bruit gaussien) ; toujours pondérée par 1/sigma_i²

# --- partie 2 : balayage en epsilon ---
LISTE_EPSILON = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
N_TIRAGES_BALAYAGE = 200                # tirages du bruit pour chaque epsilon

GRAINE = None                           # None = aléatoire (graine affichée) ; un entier = reproductible
AFFICHER = True                         # True : ouvre les fenêtres des graphiques ; False : sauvegarde seulement

NOM_LMS = "moindres carrés (LMS" + (", pondérés 1/sigma_i²)" if MOINDRES_CARRES == "sigma_variable" else ")")
ESTIMATEURS = {                         # nom -> (couleur, style de trait, légende)
    "lms": ("tab:blue", "-", NOM_LMS),
    # "iteratif_1": ("tab:olive", "--", "détection itérative, 1 itération"),
    "iteratif": ("tab:orange", "-", "détection itérative (après convergence)"),
    # "ransac_sans_C": ("tab:pink", "--", "RANSAC sans l'étape (C)"),
    "ransac": ("tab:purple", "-", "RANSAC avec l'étape (C)"),
    "welsch": ("tab:green", "-", f"convolution (Welsch, h = {H_WELSCH:.2f})"),
}


def plan_experience(vrai, epsilon, graine):
    """Le plan FIXE : positions, sigma_i, voitures aberrantes et leurs vitesses U_i.
    Renvoie (x, sigmas, aberrants, v_sans_bruit, rng) ; v_sans_bruit = P(x_i) (normales) ou U_i (aberrantes)."""
    rng, _ = create_rng(graine)
    x = np.sort(generate_positions(N_POINTS, LONGUEUR, rng))
    sigmas = Noise("normale", rng=rng, sigma_range=(ALPHA1, ALPHA2)).sample_sigmas(N_POINTS)
    outliers = Outliers(epsilon, V_LIMITE, rng)
    v_sans_bruit = outliers.apply(vrai.speed(x), np.zeros(N_POINTS))
    return x, sigmas, outliers.last_mask, v_sans_bruit, rng


def bcr_matrice(x, sigmas, aberrants):
    """BCR du TP6 (éq. 6) : inverse de I_F = somme sur les voitures NON aberrantes de P_n P_m / sigma_i²."""
    return np.linalg.inv(normal_matrix(x[~aberrants], LONGUEUR, D, BASE, sigmas[~aberrants]))


def estimer_tout(x, v, sigmas, rng):
    """Les six estimations d'un échantillon : {nom: coefficients dans la base BASE}."""
    iteratif = IterativeRejection(LONGUEUR, D, BASE, MOINDRES_CARRES, SEUIL, NB_IT_MAX_ITERATIF).fit(x, v, sigmas)
    ransac = Ransac(LONGUEUR, D, BASE, MOINDRES_CARRES, SEUIL, NB_IT_RANSAC, P_RANSAC, rng=rng).fit(x, v, sigmas)
    welsch = convolution_welsch(x, v, sigmas, LONGUEUR, D, BASE, H_WELSCH)[-1].estimator   # dernière itération
    return {"lms": iteratif.coefficients_lms,                     # l'étape (A) de la détection itérative = LMS
            "iteratif_1": iteratif.coefficients_one_iteration,
            "iteratif": iteratif.coefficients,
            "ransac_sans_C": ransac.coefficients_without_refit,
            "ransac": ransac.coefficients,
            "welsch": welsch.coefficients}


def simuler(epsilon, n_tirages, vrai, graine):
    """n_tirages tirages du bruit sur le plan de l'epsilon donné.
    Renvoie (estimes {nom: tableau (n_tirages, D+1)}, x, sigmas, aberrants, premier v)."""
    x, sigmas, aberrants, v_sans_bruit, rng = plan_experience(vrai, epsilon, graine)
    estimes = {nom: np.zeros((n_tirages, D + 1)) for nom in ESTIMATEURS}
    premier_v = None
    for k in range(n_tirages):
        v = v_sans_bruit + np.where(aberrants, 0.0, rng.normal(0.0, sigmas))   # bruit sur les voitures normales
        tout = estimer_tout(x, v, sigmas, rng)
        for nom in ESTIMATEURS:
            estimes[nom][k] = tout[nom]
        if k == 0:
            premier_v = v
    return estimes, x, sigmas, aberrants, premier_v


def statistiques(c_est, c_vrai):
    """Biais, variance, EQM de chaque coefficient et leurs précisions (1 écart-type), comme affiche_StatEstim.m."""
    n = len(c_est)
    moyenne = c_est.mean(axis=0)
    ecarts2 = (c_est - moyenne) ** 2
    erreurs2 = (c_est - c_vrai) ** 2
    return {"biais": moyenne - c_vrai, "prec_biais": np.sqrt(c_est.var(axis=0, ddof=1) / n),
            "var": c_est.var(axis=0, ddof=1), "prec_var": ecarts2.std(axis=0, ddof=1) / np.sqrt(n),
            "eqm": erreurs2.mean(axis=0), "prec_eqm": erreurs2.std(axis=0, ddof=1) / np.sqrt(n)}


def afficher_statistiques(legende, s, bcr):
    print("-" * 110)
    print(f"{legende} :")
    for n in range(len(bcr)):
        print(f"  c_{n} : biais {s['biais'][n]:+.3e} ± {s['prec_biais'][n]:.1e}   "
              f"var {s['var'][n]:.3e} ± {s['prec_var'][n]:.1e} (var/BCR {s['var'][n] / bcr[n]:6.2f})   "
              f"EQM {s['eqm'][n]:.3e} ± {s['prec_eqm'][n]:.1e} (EQM/BCR {s['eqm'][n] / bcr[n]:6.2f})")


def main():
    _, graine = create_rng(GRAINE)
    vrai = SpeedPolynomial(LONGUEUR, V0, VL, D, COEFS_LIBRES, speed_limit=V_LIMITE)
    grille = np.linspace(0, LONGUEUR, 300)
    P_grille = basis_matrix(grille, LONGUEUR, D, BASE)                # vitesse sur la grille = P_grille · c

    # 1) Partie 1 : EPSILON fixé, N_TIRAGES tirages du bruit
    estimes, x, sigmas, aberrants, premier_v = simuler(EPSILON, N_TIRAGES, vrai, graine)
    c_vrai = MaximumLikelihood(LONGUEUR, D, BASE).fit(x, vrai.speed(x)).coefficients
    bcr = np.diag(bcr_matrice(x, sigmas, aberrants))
    print(f"PARTIE 1 : {N_POINTS} voitures dont {aberrants.sum()} aberrantes ({aberrants.mean():.1%}), degre {D}, "
          f"base {BASE}, {N_TIRAGES} tirages du bruit")
    print(f"seuil {SEUIL:g} sigma_i ; RANSAC : au plus {NB_IT_RANSAC} tirages de {D + 1} voitures, p_ransac {P_RANSAC} ; "
          f"Welsch : h = {H_WELSCH:g}")
    print("BCR (TP6, voitures non aberrantes) :", "  ".join(f"c_{n} {b:.3e}" for n, b in enumerate(bcr)))
    for nom, (_, _, legende) in ESTIMATEURS.items():
        afficher_statistiques(legende, statistiques(estimes[nom], c_vrai), bcr)
    print("-" * 110)

    # 2) Partie 2 : erreur sur la courbe en fonction de epsilon (mêmes x : c_vrai ne change pas)
    rmse = {nom: [] for nom in ESTIMATEURS}
    rmse_bcr = []
    for eps in LISTE_EPSILON:
        est_eps, _, sig_eps, ab_eps, _ = simuler(eps, N_TIRAGES_BALAYAGE, vrai, graine)
        B = bcr_matrice(x, sig_eps, ab_eps)
        rmse_bcr.append(np.sqrt(np.mean(np.sum(np.dot(P_grille, B) * P_grille, axis=1))))   # moyenne de p(g)ᵀ·BCR·p(g)
        for nom in ESTIMATEURS:
            erreurs2 = np.dot(est_eps[nom] - c_vrai, P_grille.T) ** 2                         # (tirage, point de grille)
            rmse[nom].append(np.sqrt(erreurs2.mean()))
    print(f"PARTIE 2 : RMSE de la courbe [km/h], {N_TIRAGES_BALAYAGE} tirages par epsilon")
    print(f"{'epsilon':<42}" + "".join(f"{e:8.0%}" for e in LISTE_EPSILON))
    print(f"{'BCR (meilleure precision possible)':<42}" + "".join(f"{r:8.2f}" for r in rmse_bcr))
    for nom, (_, _, legende) in ESTIMATEURS.items():
        print(f"{legende:<42}" + "".join(f"{r:8.2f}" for r in rmse[nom]))
    print(f"graine utilisee : {graine}   (pour regenerer : GRAINE = {graine})")

    # 3) Figures
    dossier = Path(__file__).resolve().parents[2] / "figures"
    dossier.mkdir(exist_ok=True)
    reglages = (f"seuil {SEUIL:g} sigma_i, p_ransac {P_RANSAC}, au plus {NB_IT_RANSAC} tirages RANSAC, "
                f"Welsch h = {H_WELSCH:g} (graine {graine})")
    titre = f"{EPSILON:.0%} de voitures aberrantes, {reglages}"
    tracer_realisation(vrai, x, aberrants, premier_v, estimes, titre).savefig(
        dossier / "11_robustes_realisation.png", dpi=150)
    tracer_histogrammes(estimes, c_vrai, bcr, titre).savefig(dossier / "11_robustes_histogrammes.png", dpi=150)
    tracer_balayage(rmse, rmse_bcr, reglages).savefig(dossier / "11_robustes_selon_epsilon.png", dpi=150)
    if AFFICHER:
        plt.show()


def tracer_realisation(vrai, x, aberrants, v, estimes, titre):
    """Une réalisation (le premier tirage) : les voitures, la vraie courbe et les estimations."""
    grille = np.linspace(0, LONGUEUR, 300)
    P_grille = basis_matrix(grille, LONGUEUR, D, BASE)
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    ax.scatter(x[~aberrants], v[~aberrants], s=18, c="tab:gray", marker="+", linewidths=0.7, alpha=0.6,
               label="voitures normales")
    ax.scatter(x[aberrants], v[aberrants], s=18, c="tab:red", marker="x", linewidths=0.8, alpha=0.7,
               label=f"voitures aberrantes ({aberrants.sum()})")
    ax.plot(grille, vrai.speed(grille), "k-", lw=2.5, label="vraie vitesse v(x)")
    for nom, (couleur, style, legende) in ESTIMATEURS.items():
        ax.plot(grille, np.dot(P_grille, estimes[nom][0]), color=couleur, ls=style, lw=2, label=legende)
    ax.set_xlabel("position x [m]")
    ax.set_ylabel("vitesse [km/h]")
    ax.set_title(f"Une réalisation : {titre}", fontsize=10)
    ax.set_ylim(top=1.9 * V_LIMITE)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper center", ncols=3)
    return fig


def tracer_histogrammes(estimes, c_vrai, bcr, titre):
    """Un histogramme par coefficient (comme la figure 3 de EtudeRobustesse.m), plus la loi Normale(c_n, BCR_n)."""
    fig, axes = plt.subplots(1, D + 1, figsize=(3.6 * (D + 1), 4.2), layout="constrained", squeeze=False)
    for n, ax in enumerate(axes[0]):
        for nom, (couleur, style, legende) in ESTIMATEURS.items():
            ax.hist(estimes[nom][:, n], bins=40, density=True, histtype="step", lw=2, ls=style, color=couleur,
                    label=legende)
        ecart = np.sqrt(bcr[n])
        t = np.linspace(c_vrai[n] - 4 * ecart, c_vrai[n] + 4 * ecart, 200)
        ax.plot(t, np.exp(-0.5 * ((t - c_vrai[n]) / ecart) ** 2) / (ecart * np.sqrt(2 * np.pi)), "k:", lw=1.5,
                label="Normale(c_n, BCR) : la meilleure précision possible")
        ax.axvline(c_vrai[n], color="k", ls="--", lw=1.5, label="vraie valeur c_n")
        ax.set_title(f"c_{n} = {c_vrai[n]:.4g}")
        ax.set_xlabel(f"ĉ_{n}")
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("densité")
    poignees, legendes = axes[0, 0].get_legend_handles_labels()
    fig.legend(poignees, legendes, loc="outside lower center", ncols=3, fontsize=9)
    fig.suptitle(f"Histogrammes des coefficients estimés ({N_TIRAGES} tirages, base {BASE})\n{titre}", fontsize=11)
    return fig


def tracer_balayage(rmse, rmse_bcr, reglages):
    """RMSE de la courbe en fonction de epsilon, pour chaque estimateur, et le niveau de la BCR."""
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    pourcents = [100 * e for e in LISTE_EPSILON]
    ax.plot(pourcents, rmse_bcr, "k--", marker="o", ms=4, lw=1.5, label="BCR : meilleure précision possible")
    for nom, (couleur, style, legende) in ESTIMATEURS.items():
        ax.plot(pourcents, rmse[nom], color=couleur, ls=style, marker="o", lw=2, label=legende)
    ax.set_yscale("log")
    ax.set_xlabel("epsilon : proportion de voitures aberrantes [%]")
    ax.set_ylabel("RMSE de la courbe estimée [km/h]")
    ax.set_title(f"Erreur sur la courbe selon la proportion de voitures aberrantes "
                 f"({N_TIRAGES_BALAYAGE} tirages par point)\n{reglages}", fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=9)
    return fig


if __name__ == "__main__":
    main()
