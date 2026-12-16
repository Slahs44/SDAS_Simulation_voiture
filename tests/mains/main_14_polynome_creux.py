"""Main 14 - Même étude que le main 13 (estimateurs robustes, sélection automatique), mais avec une vraie vitesse
qui a un CREUX : elle démarre à V0, monte jusqu'à V_LIMITE, redescend à V_MIN_LOCAL (un virage, un village...),
remonte jusqu'à V_LIMITE, puis finit à VL.

Le polynôme (degré 4, coefficients FIXES) :  avec ξ = x / L  (0 au début, 1 à la fin du tronçon)

        v(ξ) = 45 + 648.75 ξ - 2981.81 ξ² + 4639.31 ξ³ - 2301.25 ξ⁴          [km/h]

Il vient de la forme  v(ξ) = V_LIMITE - K (ξ - a)² (ξ - b)²  : deux maxima, en ξ = a et ξ = b, qui TOUCHENT V_LIMITE
sans la dépasser, et un minimum au milieu, en ξ = (a + b) / 2, qui vaut V_LIMITE - K ((b - a) / 2)⁴.
Les trois inconnues K, a, b sont fixées par trois conditions : v(0) = V0, v(1) = VL et le minimum = V_MIN_LOCAL.
Avec V0 = 45, VL = 50, V_LIMITE = 90, V_MIN_LOCAL = 60 : K = 2301.25, a = 0.166, b = 0.842, puis on développe
et on arrondit au centième. Résultat (vérifié au lancement) :
    v(0) = 45, v(L) = 50, maxima 89.9999 km/h en x = 0.166 L et 0.842 L, minimum 59.9997 km/h en x = 0.504 L,
    accélération maximale 0.24 g pour L = 1000 m (0.12 g pour L = 2000 m).
Attention : ces coefficients ne valent QUE pour V0 = 45, VL = 50, V_LIMITE = 90, V_MIN_LOCAL = 60 (et D = 4). Pour
d'autres valeurs, recalculer K, a, b (ou mettre COEFS_LIBRES = None pour le calcul automatique, sans creux).
Le polynôme ne dépend pas de L (il est écrit en ξ = x / L) : changer LONGUEUR ne change que les accélérations.

Graphes (mêmes que le main 13, couleurs communes : src/vitesse/couleurs.py) : une réalisation, histogrammes des ĉ_n,
RMSE de la courbe selon epsilon, biais des coefficients selon epsilon.
Pour ajouter ou enlever une courbe, commenter ou décommenter sa ligne dans ESTIMATEURS."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vitesse import AutoRobust, MaximumLikelihood, Noise, Outliers, SpeedPolynomial, create_rng, generate_positions
from vitesse.couleurs import COULEURS, sans_latex
from vitesse.maximum_likelihood import basis_matrix, normal_matrix

# ----------------------------------------------------------------------
# 1. PARAMETRES  (modifie ici, pas dans le reste du script)
# ----------------------------------------------------------------------
LONGUEUR = 1000.0                       # longueur du tronçon [m]
V0 = 45.0                               # vitesse au début du tronçon [km/h]
VL = 50.0                               # vitesse à la fin du tronçon [km/h] (doit être <= V_LIMITE)
V_LIMITE = 90.0                         # limite de vitesse [km/h], touchée deux fois (aberrantes : entre 0 et FACTEUR_MAX · V_LIMITE)
V_MIN_LOCAL = 60.0                      # vitesse au fond du creux [km/h] (sert seulement à vérifier le polynôme)
D = 4                                   # degré du polynôme (RANSAC tire D + 1 voitures)
COEFS_LIBRES = [-2981.81, 4639.31, -2301.25]   # [c2, c3, c4] du polynôme à creux (voir en haut) ; c0 = V0, c1 = 648.75
TOLERANCE = 0.1                         # vérification : écart toléré [km/h] sur les maxima et le minimum
ALPHA1, ALPHA2 = 2.0, 8.0               # plage des sigma_i [km/h] : 99,7 % des sigma_i entre ALPHA1 et ALPHA2
N_POINTS = 5000                         # nombre de voitures
BASE = "canonique"                      # base des polynômes pour l'estimation : "canonique" ou "legendre"
MOINDRES_CARRES = "sigma_variable"      # "sigma_variable" (pondérés 1/sigma_i²) ou "sigma_constant" (TP2)

EPSILON = 0.7                           # partie 1 : proportion de voitures aberrantes (TP6 : p_ab)
N_TIRAGES = 500                         # partie 1 : nombre de tirages du bruit (TP6 : nb_tirages)

# --- réglages des estimateurs robustes (mêmes paramètres que EtudeRobustesse.m) ---
SEUIL = 3                               # seuil de détection T_i = SEUIL · sigma_i (TP6 : seuil = 3*sigma)
NB_IT_MAX_ITERATIF = 3000               # détection itérative : nombre maximal d'itérations (TP6 : nb_it_max)
NB_IT_RANSAC = 3000                     # RANSAC : nombre MAXIMAL de tirages de D + 1 voitures (TP6 : nb_it_RANSAC)
P_RANSAC = 0.99                         # RANSAC : proba d'avoir tiré au moins une fois D + 1 bonnes voitures
                                        # (TP6 : p_ransac) ; None : exactement NB_IT_RANSAC tirages
SEUIL_TUBE = 3.0                        # sélection automatique : tube de ± SEUIL_TUBE · sigma_i autour de chaque courbe

# --- partie 2 : balayage en epsilon ---
LISTE_EPSILON = [k / 100 for k in range(0, 95, 5)]   # 0 %, 5 %, ..., 85 %
N_TIRAGES_BALAYAGE = 200               # tirages du bruit pour chaque epsilon
NB_SIGMA_PRECISION = 3                  # barres d'erreur : ± 1, 2 ou 3 écarts-types (~68 %, ~95 %, ~99,7 %)

GRAINE = None                           # None = aléatoire (graine affichée) ; un entier = reproductible
AFFICHER = True                         # True : ouvre les fenêtres des graphiques ; False : sauvegarde seulement

NOM_LMS = "moindres carrés (LMS" + (", pondérés $1/\\sigma_i^2$)" if MOINDRES_CARRES == "sigma_variable" else ")")
ESTIMATEURS = {                         # nom -> (couleur, style de trait, légende)
    "lms": (COULEURS[MOINDRES_CARRES], "-", NOM_LMS),
    # "iteratif_1": (COULEURS["iteratif_1"], "--", "détection itérative, 1 itération"),
    "iteratif": (COULEURS["iteratif"], "-", "détection itérative (après convergence)"),
    # "ransac_sans_C": (COULEURS["ransac_sans_C"], "--", "RANSAC sans l'étape (C)"),
    "ransac": (COULEURS["ransac"], "-", "RANSAC avec l'étape (C)"),
    "ransac_iteratif": (COULEURS["ransac_iteratif"], "-", "RANSAC puis détection itérative"),
    "auto": (COULEURS["auto"], "--", "sélection automatique (3 méthodes)"),
}
METHODES_SELECTION = ("iteratif", "ransac", "ransac_iteratif")   # les candidats de la sélection automatique
NOMS_METHODES = {"iteratif": "detection iterative", "ransac": "RANSAC", "ransac_iteratif": "RANSAC + iterative"
}


def verifier_polynome(vrai):
    """Affiche et vérifie la forme de la vraie vitesse : V0 -> V_LIMITE -> V_MIN_LOCAL -> V_LIMITE -> VL."""
    x = np.linspace(0, LONGUEUR, 100001)
    v = vrai.speed(x)
    pente = np.sign(np.diff(v))
    i_ext = np.nonzero(pente[1:] != pente[:-1])[0] + 1            # indices où la pente change de signe
    maxima = [i for i in i_ext if v[i] > v[i - 1]]
    minima = [i for i in i_ext if v[i] < v[i - 1]]
    print("vraie vitesse : coefficients c0..c4 =", np.round(vrai.coefficients, 2))
    print(f"  v(0) = {v[0]:.2f}, v(L) = {v[-1]:.2f} km/h ; maxima "
          + ", ".join(f"{v[i]:.4f} km/h en x = {x[i]:.0f} m" for i in maxima) + " ; minimum "
          + ", ".join(f"{v[i]:.4f} km/h en x = {x[i]:.0f} m" for i in minima)
          + f" ; acceleration max {np.abs(vrai.acceleration(x)).max() / 9.81:.2f} g")
    if (len(maxima), len(minima)) != (2, 1):
        raise ValueError("le polynôme n'a pas la forme maximum - minimum - maximum : vérifier COEFS_LIBRES")
    if v.max() > V_LIMITE + 1e-9:
        raise ValueError(f"le polynôme dépasse V_LIMITE ({v.max():.4f} > {V_LIMITE}) : vérifier COEFS_LIBRES")
    if any(abs(v[i] - V_LIMITE) > TOLERANCE for i in maxima) or abs(v[minima[0]] - V_MIN_LOCAL) > TOLERANCE:
        raise ValueError("les extrema ne valent pas V_LIMITE et V_MIN_LOCAL : COEFS_LIBRES ne correspond pas "
                         "à V0, VL, V_LIMITE, V_MIN_LOCAL (voir en haut du fichier pour les recalculer)")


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
    """Les sept estimations d'un échantillon : ({nom: coefficients dans la base BASE}, méthode choisie)."""
    auto = AutoRobust(LONGUEUR, D, BASE, MOINDRES_CARRES, SEUIL, SEUIL_TUBE, NB_IT_MAX_ITERATIF, NB_IT_RANSAC,
                      P_RANSAC, rng=rng, methods=METHODES_SELECTION).fit(x, v, sigmas)   # calcule les 3 méthodes
    iteratif, ransac = auto.iterative, auto.ransac
    return {"lms": iteratif.coefficients_lms,                     # l'étape (A) de la détection itérative = LMS
            "iteratif_1": iteratif.coefficients_one_iteration,
            "iteratif": iteratif.coefficients,
            "ransac_sans_C": ransac.coefficients_without_refit,
            "ransac": ransac.coefficients,
            "ransac_iteratif": auto.ransac_iterative.coefficients,
            "auto": auto.coefficients}, auto.choice


def simuler(epsilon, n_tirages, vrai, graine):
    """n_tirages tirages du bruit sur le plan de l'epsilon donné.
    Renvoie (estimes {nom: tableau (n_tirages, D+1)}, x, sigmas, aberrants, premier v,
             {méthode: proportion des tirages où la sélection automatique l'a choisie})."""
    x, sigmas, aberrants, v_sans_bruit, rng = plan_experience(vrai, epsilon, graine)
    estimes = {nom: np.zeros((n_tirages, D + 1)) for nom in ESTIMATEURS}
    premier_v = None
    n_choix = {nom: 0 for nom in METHODES_SELECTION}
    for k in range(n_tirages):
        v = v_sans_bruit + np.where(aberrants, 0.0, rng.normal(0.0, sigmas))   # bruit sur les voitures normales
        tout, choix = estimer_tout(x, v, sigmas, rng)
        n_choix[choix] += 1
        for nom in ESTIMATEURS:
            estimes[nom][k] = tout[nom]
        if k == 0:
            premier_v = v
    return estimes, x, sigmas, aberrants, premier_v, {nom: n / n_tirages for nom, n in n_choix.items()}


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
    verifier_polynome(vrai)
    grille = np.linspace(0, LONGUEUR, 300)
    P_grille = basis_matrix(grille, LONGUEUR, D, BASE)                # vitesse sur la grille = P_grille · c

    # 1) Partie 1 : EPSILON fixé, N_TIRAGES tirages du bruit
    estimes, x, sigmas, aberrants, premier_v, parts = simuler(EPSILON, N_TIRAGES, vrai, graine)
    c_vrai = MaximumLikelihood(LONGUEUR, D, BASE).fit(x, vrai.speed(x)).coefficients
    bcr = np.diag(bcr_matrice(x, sigmas, aberrants))
    print(f"PARTIE 1 : {N_POINTS} voitures dont {aberrants.sum()} aberrantes ({aberrants.mean():.1%}), degre {D}, "
          f"base {BASE}, {N_TIRAGES} tirages du bruit")
    print(f"selection automatique (tube ± {SEUIL_TUBE:g} sigma_i), methode choisie : "
          + ", ".join(f"{NOMS_METHODES[nom]} {p:.1%}" for nom, p in parts.items()))
    print(f"seuil {SEUIL:g} sigma_i ; RANSAC : au plus {NB_IT_RANSAC} tirages de {D + 1} voitures, p_ransac {P_RANSAC}")
    print("BCR (TP6, voitures non aberrantes) :", "  ".join(f"c_{n} {b:.3e}" for n, b in enumerate(bcr)))
    for nom, (_, _, legende) in ESTIMATEURS.items():
        afficher_statistiques(legende, statistiques(estimes[nom], c_vrai), bcr)
    print("-" * 110)

    # 2) Partie 2 : erreur sur la courbe en fonction de epsilon (mêmes x : c_vrai ne change pas)
    if NB_SIGMA_PRECISION not in (1, 2, 3):
        raise ValueError("NB_SIGMA_PRECISION doit valoir 1, 2 ou 3")
    rmse = {nom: [] for nom in ESTIMATEURS}
    prec_rmse = {nom: [] for nom in ESTIMATEURS}                     # précision (1 écart-type) de chaque RMSE
    rmse_bcr = []
    biais = {nom: [] for nom in ESTIMATEURS}                         # biais / sqrt(BCR), un tableau (D+1) par epsilon
    prec_biais = {nom: [] for nom in ESTIMATEURS}                    # sa précision (1 écart-type), même unité
    parts_eps = {nom: [] for nom in METHODES_SELECTION}             # proportion des tirages où chaque méthode est choisie
    for eps in LISTE_EPSILON:
        est_eps, _, sig_eps, ab_eps, _, parts = simuler(eps, N_TIRAGES_BALAYAGE, vrai, graine)
        for nom in METHODES_SELECTION:
            parts_eps[nom].append(parts[nom])
        B = bcr_matrice(x, sig_eps, ab_eps)
        rmse_bcr.append(np.sqrt(np.mean(np.sum(np.dot(P_grille, B) * P_grille, axis=1))))   # moyenne de p(g)ᵀ·BCR·p(g)
        ecart_bcr = np.sqrt(np.diag(B))
        for nom in ESTIMATEURS:
            biais[nom].append((est_eps[nom].mean(axis=0) - c_vrai) / ecart_bcr)
            prec_biais[nom].append(est_eps[nom].std(axis=0, ddof=1) / np.sqrt(len(est_eps[nom])) / ecart_bcr)
            m = np.mean(np.dot(est_eps[nom] - c_vrai, P_grille.T) ** 2, axis=1)    # m_k : erreur² moyenne du tirage k
            r = np.sqrt(m.mean())
            rmse[nom].append(r)
            prec_rmse[nom].append(m.std(ddof=1) / np.sqrt(len(m)) / (2 * r) if r > 0 else 0.0)
    print(f"PARTIE 2 : RMSE de la courbe [km/h] ± 1 ecart-type de precision, {N_TIRAGES_BALAYAGE} tirages par epsilon")
    print(f"{'epsilon':<42}" + "".join(f"{e:>14.0%}" for e in LISTE_EPSILON))
    print(f"{'BCR (meilleure precision possible)':<42}" + "".join(f"{r:>14.2f}" for r in rmse_bcr))
    for nom, (_, _, legende) in ESTIMATEURS.items():
        print(f"{sans_latex(legende):<42}" + "".join(f"{f'{r:.2f} ± {p:.2f}':>14}" for r, p in zip(rmse[nom], prec_rmse[nom])))
    for nom in METHODES_SELECTION:
        print(f"{'choisi : ' + NOMS_METHODES[nom]:<42}" + "".join(f"{p:>14.0%}" for p in parts_eps[nom]))
    print(f"graine utilisee : {graine}   (pour regenerer : GRAINE = {graine})")

    # 3) Figures
    dossier = Path(__file__).resolve().parents[2] / "figures"
    dossier.mkdir(exist_ok=True)
    reglages = f"seuil ${SEUIL:g}\\,\\sigma_i$, tube $\\pm {SEUIL_TUBE:g}\\,\\sigma_i$, $p_{{\\mathrm{{ransac}}}}$ = {P_RANSAC}, au plus {NB_IT_RANSAC} tirages RANSAC (graine {graine})"
    titre = f"{EPSILON:.0%} de voitures aberrantes, {reglages}"
    tracer_realisation(vrai, x, aberrants, premier_v, estimes, titre).savefig(
        dossier / "14_creux_realisation.png", dpi=150)
    tracer_histogrammes(estimes, c_vrai, bcr, titre).savefig(dossier / "14_creux_histogrammes.png", dpi=150)
    tracer_balayage(rmse, prec_rmse, rmse_bcr, reglages).savefig(dossier / "14_creux_selon_epsilon.png", dpi=150)
    tracer_biais(biais, prec_biais, reglages).savefig(dossier / "14_creux_biais_selon_epsilon.png", dpi=150)
    if AFFICHER:
        plt.show()


def tracer_biais(biais, prec_biais, reglages):
    """Biais de chaque coefficient en fonction de epsilon, en écarts-types BCR, une case par coefficient."""
    n_col = min(4, D + 1)
    n_lig = int(np.ceil((D + 1) / n_col))
    fig, axes = plt.subplots(n_lig, n_col, figsize=(4.2 * n_col + 0.5, 3.8 * n_lig + 1.2), layout="constrained",
                             squeeze=False)
    axes = axes.ravel()
    pourcents = 100 * np.array(LISTE_EPSILON)
    decalage = {nom: 0.6 * (i - (len(ESTIMATEURS) - 1) / 2) for i, nom in enumerate(ESTIMATEURS)}   # pour ne pas superposer
    for n in range(D + 1):
        ax = axes[n]
        ax.axhspan(-1, 1, color=COULEURS["bcr"], alpha=0.08, lw=0, label="$|\\mathrm{biais}|$ < 1 écart-type BCR")
        ax.axhline(0, color=COULEURS["vraie"], lw=1)
        for nom, (couleur, style, legende) in ESTIMATEURS.items():
            valeur = np.array([b[n] for b in biais[nom]])
            barre = NB_SIGMA_PRECISION * np.array([p[n] for p in prec_biais[nom]])
            ax.errorbar(pourcents + decalage[nom], valeur, yerr=barre, color=couleur, ls=style, marker="o", ms=4,
                        lw=1.5, capsize=3, label=legende)
        ax.set_yscale("symlog", linthresh=1)
        ax.set_title(f"$c_{{{n}}}$")
        ax.set_xlabel("$\\varepsilon$ [%]")
        ax.grid(alpha=0.3, which="both")
    for ax in axes[D + 1:]:
        ax.set_visible(False)
    for ligne in range(n_lig):
        axes[ligne * n_col].set_ylabel("biais / $\\sqrt{\\mathrm{BCR}}$")
    poignees, legendes = axes[0].get_legend_handles_labels()
    fig.legend(poignees, legendes, loc="outside lower center", ncols=4, fontsize=9)
    fig.suptitle(f"Biais des coefficients selon la proportion de voitures aberrantes, en écarts-types BCR "
                 f"({N_TIRAGES_BALAYAGE} tirages par point, barres : ± {NB_SIGMA_PRECISION} écart(s)-type(s))\n{reglages}",
                 fontsize=10)
    return fig


def tracer_realisation(vrai, x, aberrants, v, estimes, titre):
    """Une réalisation (le premier tirage) : les voitures, la vraie courbe et les estimations."""
    grille = np.linspace(0, LONGUEUR, 300)
    P_grille = basis_matrix(grille, LONGUEUR, D, BASE)
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    ax.scatter(x[~aberrants], v[~aberrants], s=18, c=COULEURS["normales"], marker="+", linewidths=0.7, alpha=0.6,
               label="voitures normales")
    ax.scatter(x[aberrants], v[aberrants], s=18, c=COULEURS["aberrantes"], marker="x", linewidths=0.8, alpha=0.7,
               label=f"voitures aberrantes ({aberrants.sum()})")
    ax.plot(grille, vrai.speed(grille), "-", color=COULEURS["vraie"], lw=2.5, label="vraie vitesse $v(x)$")
    ax.axhline(V_LIMITE, color=COULEURS["vraie"], ls="--", lw=1, label=f"$V_{{\\mathrm{{limite}}}}$ = {V_LIMITE:g} km/h")
    ax.axhline(V_MIN_LOCAL, color=COULEURS["vraie"], ls=":", lw=1, label=f"$V_{{\\mathrm{{min\\,local}}}}$ = {V_MIN_LOCAL:g} km/h")
    ax.set_ylim(-5, 1.5 * V_LIMITE)                    # les aberrantes montent jusqu'à FACTEUR_MAX · V_LIMITE
    for nom, (couleur, style, legende) in ESTIMATEURS.items():
        ax.plot(grille, np.dot(P_grille, estimes[nom][0]), color=couleur, ls=style, lw=2, label=legende)
    ax.set_xlabel("position $x$ [m]")
    ax.set_ylabel("vitesse [km/h]")
    ax.set_title(f"Une réalisation : {titre}", fontsize=10)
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


def tracer_balayage(rmse, prec_rmse, rmse_bcr, reglages):
    """RMSE de la courbe en fonction de epsilon, pour chaque estimateur (± NB_SIGMA_PRECISION écarts-types de
    précision), et le niveau de la BCR."""
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    pourcents = [100 * e for e in LISTE_EPSILON]
    ax.plot(pourcents, rmse_bcr, "--", color=COULEURS["bcr"], marker="o", ms=4, lw=1.5, label="BCR : meilleure précision possible")
    for nom, (couleur, style, legende) in ESTIMATEURS.items():
        valeur = np.array(rmse[nom])
        haut = NB_SIGMA_PRECISION * np.array(prec_rmse[nom])
        bas = np.minimum(haut, 0.95 * valeur)              # échelle log : la barre ne doit pas passer sous 0
        ax.errorbar(pourcents, valeur, yerr=[bas, haut], color=couleur, ls=style, marker="o", lw=2, capsize=4,
                    label=legende)
    ax.set_yscale("log")
    ax.set_xlabel("$\\varepsilon$ : proportion de voitures aberrantes [%]")
    ax.set_ylabel("RMSE de la courbe estimée [km/h]")
    ax.set_title(f"Erreur sur la courbe selon la proportion de voitures aberrantes ({N_TIRAGES_BALAYAGE} tirages par "
                 f"point, barres : ± {NB_SIGMA_PRECISION} écart(s)-type(s))\n{reglages}", fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=9)
    return fig


if __name__ == "__main__":
    main()
