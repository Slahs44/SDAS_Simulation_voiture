"""Main 10 - L'estimateur RANSAC (TP6, partie 3) face aux moindres carrés, avec EPSILON % de voitures aberrantes.

Comme dans le TP (EtudeRobustesse.m) : le plan d'expérience est FIXE (positions x_i, précisions sigma_i, ensemble A
des voitures aberrantes et leurs vitesses U_i). Seul le bruit des voitures normales est retiré N_TIRAGES fois.
Sur chaque tirage on calcule trois estimations (voir src/vitesse/robust.py) :
  - LMS : les moindres carrés sur toutes les voitures (MOINDRES_CARRES : pondérés par 1/sigma_i² ou non) ;
  - RANSAC sans l'étape (C) : le meilleur polynôme passant par D + 1 voitures tirées au hasard ;
  - RANSAC avec l'étape (C) : les moindres carrés sur les voitures gardées par ce polynôme.
RANSAC se règle comme dans le TP : SEUIL (T = SEUIL · sigma_i), NB_IT_RANSAC (nombre maximal de tirages) et P_RANSAC
(probabilité voulue d'avoir tiré au moins une fois D + 1 bonnes voitures : le nombre de tirages est calculé tout seul).

Terminal : biais, variance et EQM (± précision) de chaque coefficient, comparés à la BCR du TP6 (éq. 6) :
I_F = somme sur les voitures NON aberrantes de P_n(x_i) P_m(x_i) / sigma_i²   (c'est la BCR quand on sait lesquelles
sont aberrantes : aucun estimateur sans biais ne peut faire mieux).
Figures : une réalisation ; histogrammes des ĉ_n ; nombre de tirages RANSAC pour chaque échantillon."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vitesse import MaximumLikelihood, Noise, Outliers, Ransac, SpeedPolynomial, create_rng, generate_positions
from vitesse.couleurs import COULEURS, sans_latex
from vitesse.maximum_likelihood import normal_matrix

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

EPSILON = 0.7                           # proportion de voitures aberrantes (TP6 : p_ab)
N_TIRAGES = 1000                        # nombre de tirages du bruit (TP6 : nb_tirages)

# --- réglages de RANSAC (mêmes paramètres que EtudeRobustesse.m) ---
SEUIL = 3.0                             # seuil de détection T_i = SEUIL · sigma_i (TP6 : seuil = 3*sigma)
NB_IT_RANSAC = 3000                     # nombre MAXIMAL de tirages de D + 1 voitures (TP6 : nb_it_RANSAC)
P_RANSAC = 0.99                         # proba d'avoir tiré au moins une fois D + 1 bonnes voitures (TP6 : p_ransac)
                                        # None : on fait exactement NB_IT_RANSAC tirages (TP6 : p_ransac = [])

GRAINE = None                           # None = aléatoire (graine affichée) ; un entier = reproductible
AFFICHER = True                         # True : ouvre les fenêtres des graphiques ; False : sauvegarde seulement

NOM_LMS = "moindres carrés (LMS" + (", pondérés $1/\\sigma_i^2$)" if MOINDRES_CARRES == "sigma_variable" else ")")
ESTIMATEURS = {                         # nom -> (couleur, légende)
    "lms": (COULEURS[MOINDRES_CARRES], NOM_LMS),
    "ransac_sans_C": (COULEURS["ransac_sans_C"], "RANSAC sans l'étape (C)"),
    "ransac": (COULEURS["ransac"], "RANSAC avec l'étape (C)"),
}


def plan_experience(vrai, graine):
    """Le plan FIXE : positions, sigma_i, voitures aberrantes et leurs vitesses U_i.
    Renvoie (x, sigmas, aberrants, v_sans_bruit, rng) ; v_sans_bruit = P(x_i) (normales) ou U_i (aberrantes)."""
    rng, _ = create_rng(graine)
    x = np.sort(generate_positions(N_POINTS, LONGUEUR, rng))
    sigmas = Noise("normale", rng=rng, sigma_range=(ALPHA1, ALPHA2)).sample_sigmas(N_POINTS)
    outliers = Outliers(EPSILON, V_LIMITE, rng)
    v_sans_bruit = outliers.apply(vrai.speed(x), np.zeros(N_POINTS))
    return x, sigmas, outliers.last_mask, v_sans_bruit, rng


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
    print(f"{sans_latex(legende)} :")
    for n in range(len(bcr)):
        print(f"  c_{n} : biais {s['biais'][n]:+.3e} ± {s['prec_biais'][n]:.1e}   "
              f"var {s['var'][n]:.3e} ± {s['prec_var'][n]:.1e} (var/BCR {s['var'][n] / bcr[n]:6.2f})   "
              f"EQM {s['eqm'][n]:.3e} ± {s['prec_eqm'][n]:.1e} (EQM/BCR {s['eqm'][n] / bcr[n]:6.2f})")


def main():
    _, graine = create_rng(GRAINE)
    vrai = SpeedPolynomial(LONGUEUR, V0, VL, D, COEFS_LIBRES, speed_limit=V_LIMITE)
    x, sigmas, aberrants, v_sans_bruit, rng = plan_experience(vrai, graine)
    normaux = ~aberrants

    # 1) Vrais coefficients dans la base choisie, et BCR du TP6 (sur les voitures non aberrantes)
    c_vrai = MaximumLikelihood(LONGUEUR, D, BASE).fit(x, vrai.speed(x)).coefficients
    bcr = np.diag(np.linalg.inv(normal_matrix(x[normaux], LONGUEUR, D, BASE, sigmas[normaux])))

    # 2) N_TIRAGES tirages du bruit, trois estimations par tirage
    estimes = {nom: np.zeros((N_TIRAGES, D + 1)) for nom in ESTIMATEURS}
    n_iterations = np.zeros(N_TIRAGES, dtype=int)
    premier = None
    for k in range(N_TIRAGES):
        v = v_sans_bruit + np.where(aberrants, 0.0, rng.normal(0.0, sigmas))   # bruit sur les voitures normales
        ransac = Ransac(LONGUEUR, D, BASE, MOINDRES_CARRES, SEUIL, NB_IT_RANSAC, P_RANSAC, rng=rng).fit(x, v, sigmas)
        estimes["lms"][k] = MaximumLikelihood(LONGUEUR, D, BASE, MOINDRES_CARRES).fit(x, v, sigmas=sigmas).coefficients
        estimes["ransac_sans_C"][k] = ransac.coefficients_without_refit
        estimes["ransac"][k] = ransac.coefficients
        n_iterations[k] = ransac.n_iterations
        if k == 0:
            premier = (v, ransac)                                               # pour la figure d'une réalisation

    # 3) Terminal
    print(f"{N_POINTS} voitures dont {aberrants.sum()} aberrantes ({aberrants.mean():.1%}), degre {D}, base {BASE}, "
          f"{N_TIRAGES} tirages du bruit")
    print(f"RANSAC : seuil {SEUIL:g} sigma_i, au plus {NB_IT_RANSAC} tirages de {D + 1} voitures, p_ransac {P_RANSAC} ; "
          f"tirages faits : moyenne {n_iterations.mean():.0f}, de {n_iterations.min()} a {n_iterations.max()}")
    print("BCR (TP6, voitures non aberrantes) :", "  ".join(f"c_{n} {b:.3e}" for n, b in enumerate(bcr)))
    for nom, (_, legende) in ESTIMATEURS.items():
        afficher_statistiques(legende, statistiques(estimes[nom], c_vrai), bcr)
    print("-" * 110)
    print(f"graine utilisee : {graine}   (pour regenerer : GRAINE = {graine})")

    # 4) Figures
    dossier = Path(__file__).resolve().parents[2] / "figures"
    dossier.mkdir(exist_ok=True)
    titre = (f"{EPSILON:.0%} de voitures aberrantes, seuil ${SEUIL:g}\\,\\sigma_i$, "
             f"$p_{{\\mathrm{{ransac}}}}$ = {P_RANSAC}, au plus {NB_IT_RANSAC} tirages (graine {graine})")
    tracer_realisation(vrai, x, sigmas, aberrants, premier, titre).savefig(dossier / "10_ransac_realisation.png", dpi=150)
    tracer_histogrammes(estimes, c_vrai, bcr, titre).savefig(dossier / "10_ransac_histogrammes.png", dpi=150)
    if P_RANSAC is not None:
        w = normaux.mean()                                 # vraie proportion de bonnes voitures
        fig = tracer_iterations(n_iterations, premier[1], w, titre)
        fig.savefig(dossier / "10_ransac_iterations.png", dpi=150)
    if AFFICHER:
        plt.show()


def tracer_realisation(vrai, x, sigmas, aberrants, premier, titre):
    """Une réalisation : les voitures, la vraie courbe et les trois estimations."""
    v, ransac = premier
    grille = np.linspace(0, LONGUEUR, 300)
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    ax.scatter(x[~aberrants], v[~aberrants], s=18, c=COULEURS["normales"], marker="+", linewidths=0.7, alpha=0.6,
               label="voitures normales")
    ax.scatter(x[aberrants], v[aberrants], s=18, c=COULEURS["aberrantes"], marker="x", linewidths=0.8, alpha=0.7,
               label=f"voitures aberrantes ({aberrants.sum()})")
    ax.plot(grille, vrai.speed(grille), "-", color=COULEURS["vraie"], lw=2.5, label="vraie vitesse $v(x)$")
    lms = MaximumLikelihood(LONGUEUR, D, BASE, MOINDRES_CARRES).fit(x, v, sigmas=sigmas)
    courbes = {"lms": lms.speed(grille), "ransac_sans_C": ransac.speed_from(ransac.coefficients_without_refit, grille),
               "ransac": ransac.speed(grille)}
    for nom, (couleur, legende) in ESTIMATEURS.items():
        ax.plot(grille, courbes[nom], color=couleur, lw=2, ls="--" if nom == "ransac_sans_C" else "-", label=legende)
    ax.set_xlabel("position $x$ [m]")
    ax.set_ylabel("vitesse [km/h]")
    ax.set_title(f"Une réalisation : {titre}\nRANSAC : {ransac.n_iterations} tirages, "
                 f"{ransac.n_inliers} voitures gardées sur {len(x)}", fontsize=10)
    ax.set_ylim(top=1.9 * V_LIMITE)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper center", ncols=3)
    return fig


def tracer_histogrammes(estimes, c_vrai, bcr, titre):
    """Un histogramme par coefficient (comme la figure 3 de EtudeRobustesse.m), plus la loi Normale(c_n, BCR_n)."""
    fig, axes = plt.subplots(1, D + 1, figsize=(3.6 * (D + 1), 4.2), layout="constrained", squeeze=False)
    for n, ax in enumerate(axes[0]):
        for nom, (couleur, legende) in ESTIMATEURS.items():
            ax.hist(estimes[nom][:, n], bins=40, density=True, histtype="step", lw=2, color=couleur, label=legende)
        ecart = np.sqrt(bcr[n])
        t = np.linspace(c_vrai[n] - 4 * ecart, c_vrai[n] + 4 * ecart, 200)
        ax.plot(t, np.exp(-0.5 * ((t - c_vrai[n]) / ecart) ** 2) / (ecart * np.sqrt(2 * np.pi)), ":", color=COULEURS["bcr"], lw=1.5,
                label="$\\mathcal{N}(c_n, \\mathrm{BCR})$ : la meilleure précision possible")
        ax.axvline(c_vrai[n], color=COULEURS["vraie"], ls="--", lw=1.5, label="vraie valeur $c_n$")
        ax.set_title(f"$c_{{{n}}}$ = {c_vrai[n]:.4g}")
        ax.set_xlabel(f"$\\hat{{c}}_{{{n}}}$")
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("densité")
    poignees, legendes = axes[0, 0].get_legend_handles_labels()
    fig.legend(poignees, legendes, loc="outside lower center", ncols=3, fontsize=9)
    fig.suptitle(f"Histogrammes des coefficients estimés ({N_TIRAGES} tirages, base {BASE})\n{titre}", fontsize=11)
    return fig


def tracer_iterations(n_iterations, ransac, w, titre):
    """Nombre de tirages faits par RANSAC sur chaque échantillon (comme la figure 4 de EtudeRobustesse.m)."""
    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    ax.plot(np.arange(1, len(n_iterations) + 1), n_iterations, lw=1, color=COULEURS["ransac"], label="tirages faits")
    ax.axhline(NB_IT_RANSAC, color="tab:red", ls="--", label=f"plafond NB_IT_RANSAC = {NB_IT_RANSAC}")
    theorique = min(ransac.safety_factor * ransac.required_iterations(w), NB_IT_RANSAC)
    ax.axhline(theorique, color="k", ls=":",
               label=f"calcul avec la vraie proportion de bonnes voitures ({w:.0%}) : {theorique}")
    ax.set_xlabel("numéro de l'échantillon")
    ax.set_ylabel("nombre de tirages RANSAC")
    ax.set_title(f"Nombre de tirages de RANSAC sur chaque échantillon\n{titre}", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    return fig


if __name__ == "__main__":
    main()
