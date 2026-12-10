"""Main 12 - Robustesse : la méthode NAÏVE et la méthode CONVOLUTION côte à côte, boucle par boucle.
Voir src/vitesse/robust.py.

  - colonne de gauche  : méthode naïve (référence à battre). À chaque boucle, e_i = (v_i - v_chapeau(x_i)) / sigma_i
    et s = médiane(|e_i|) / 0,6745 ; on garde les voitures avec |e_i| < C_SEUIL · s et on réestime, jusqu'à ce que
    les voitures gardées ne changent plus.
  - colonne de droite  : méthode convolution (régression de Welsch). On fait glisser une gaussienne de largeur
    H_WELSCH sur les résidus e_i et on cherche la courbe pour laquelle le pic est le plus haut en 0 :
    on maximise J(c) = moyenne des exp(-e_i² / 2h²), avec des moindres carrés pondérés par exp(-e_i² / 2h²) / sigma_i².

Pour chaque méthode, trois graphiques :
  1. les voitures et la courbe estimée au fil des boucles (du clair au foncé) ;
  2. à chaque boucle : l'erreur de la courbe (RMSE) et la variation depuis la boucle d'avant ;
  3. à chaque boucle : les voitures écartées (naïve : retirées ; convolution : poids < 1/2), vraies aberrantes ou
     bonnes voitures écartées par erreur.

Puis, pour chaque méthode, une figure des résidus BRUTS r_i = v_i - v_chapeau(x_i) à chaque boucle, pour vérifier
s'ils sont gaussiens (histogramme comparé au mélange attendu des Normale(0, sigma_i²), et QQ-plot)."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from scipy import stats

from vitesse import (MaximumLikelihood, Noise, Outliers, SpeedPolynomial, convolution_welsch, create_rng,
                     generate_positions, simulate_speeds, threshold_trimming)
from vitesse.robust import robust_scale

# ----------------------------------------------------------------------
# 1. PARAMETRES  (modifie ici, pas dans le reste du script)
# ----------------------------------------------------------------------
LONGUEUR = 1500.0                       # longueur du tronçon [m]
V0 = 40.0                               # vitesse au début du tronçon [km/h]
VL = 35.0                               # vitesse à la fin du tronçon [km/h] (doit être <= V_LIMITE)
V_LIMITE = 90.0                         # limite de vitesse du tronçon [km/h] (aberrantes : entre 0 et 1,5 · V_LIMITE)
D = 4                                   # degré du polynôme
COEFS_LIBRES = None                     # None = calcul automatique ; ou une liste [c2, ..., cd]
ALPHA1, ALPHA2 = 2.0, 8.0               # plage des sigma_i [km/h]
N_POINTS = 1000                         # nombre de points mesurés (= de voitures)
BASE = "canonique"                      # base des polynômes pour l'estimation : "canonique" ou "legendre"
EPSILON = 0.2                           # proportion de voitures aberrantes (essaie 0.6 : la naïve décroche, pas la convolution)

C_SEUIL = 3.0                           # naïve : on garde les voitures avec |e_i| < C_SEUIL · s
H_WELSCH = 2.9846                       # convolution : largeur de la gaussienne (unités de sigma_i), 95 % d'efficacité
N_BOUCLES_MAX = 50                      # sécurité : nombre maximal de boucles

GRAINE = None                           # None = aléatoire (graine affichée) ; un entier = reproductible
AFFICHER = True                         # True : ouvre la fenêtre du graphique ; False : sauvegarde seulement

N_COURBES_MAX = 8                       # au plus 8 courbes tracées par méthode (la 1re et la dernière toujours)
N_COLONNES_MAX = 6                      # figure des résidus : au plus 6 boucles affichées (la 1re et la dernière toujours)
R_MAX = 40.0                            # figure des résidus : les r_i sont bornés à ±R_MAX km/h pour l'affichage


def indices_repartis(n, n_max):
    """Au plus n_max indices parmi 0..n-1, répartis régulièrement, le premier et le dernier compris."""
    return sorted(set(np.linspace(0, n - 1, min(n, n_max)).round().astype(int)))


def figure_residus(nom, boucles, x, v, sigmas, aberrantes, graine):
    """Pour chaque boucle choisie : histogramme des r_i bruts et QQ-plot des r_i des voitures utilisées."""
    choisies = indices_repartis(len(boucles), N_COLONNES_MAX)
    fig, axes = plt.subplots(2, len(choisies), figsize=(4.2 * len(choisies), 8), layout="constrained",
                             squeeze=False)
    bornes = np.linspace(-R_MAX, R_MAX, 81)                            # classes de l'histogramme
    largeur = bornes[1] - bornes[0]
    z = np.linspace(-R_MAX, R_MAX, 400)
    sigma_global = np.sqrt(np.mean(sigmas ** 2))                       # écart-type global du bruit [km/h]
    # Densité attendue des r_i des voitures normales : mélange des Normale(0, sigma_i²)
    densite = np.mean(stats.norm.pdf(z[:, None], scale=sigmas[~aberrantes][None, :]), axis=1)

    print()
    print(f"{nom} - residus bruts r_i des voitures utilisees a chaque boucle (sigma global {sigma_global:.2f} km/h ; "
          "gaussiens -> kurtosis ~0, p-valeur de Shapiro pas trop petite) :")
    print("boucle   ecart-type [km/h]   kurtosis   p-valeur Shapiro")
    for colonne, k in enumerate(choisies):
        b = boucles[k]
        r = v - b.estimator.speed(x)                                    # r_i de TOUTES les voitures [km/h]
        utilisees = r[b.kept]                                           # les voitures qui comptent à cette boucle
        p_shapiro = stats.shapiro(utilisees[:5000]).pvalue
        print(f"{k:5d} {utilisees.std():17.2f} {stats.kurtosis(utilisees):12.2f} {p_shapiro:16.3g}")

        hist = axes[0, colonne]
        hist.hist([np.clip(r[~aberrantes], -R_MAX, R_MAX), np.clip(r[aberrantes], -R_MAX, R_MAX)], bins=bornes,
                  stacked=True, color=["tab:gray", "tab:red"], alpha=0.7,
                  label=["voitures normales", "voitures aberrantes"])
        hist.plot(z, (~aberrantes).sum() * largeur * densite, "b-", lw=1.5,
                  label="attendu : mélange des Normale(0, sigma_i²)")
        hist.set_title(f"boucle {k} : {b.kept.sum()} voitures utilisées")
        hist.set_xlabel(f"r_i = v_i - v_chapeau(x_i) [km/h]  (bornés à ±{R_MAX:g})")
        hist.set_ylabel("nombre de voitures")
        hist.grid(alpha=0.3)
        if colonne == 0:
            hist.legend(fontsize=8)

        qq = axes[1, colonne]
        quantiles_normaux = sigma_global * stats.norm.ppf((np.arange(1, len(utilisees) + 1) - 0.5) / len(utilisees))
        qq.plot(quantiles_normaux, np.sort(utilisees), ".", ms=3, color="tab:orange")
        limite = 4 * sigma_global
        qq.plot([-limite, limite], [-limite, limite], "b-", lw=1, label="y = x (gaussien)")
        qq.set_xlim(-limite, limite)
        qq.set_ylim(-R_MAX, R_MAX)
        qq.set_title(f"QQ-plot : kurtosis {stats.kurtosis(utilisees):.2f}, p Shapiro {p_shapiro:.2g}")
        qq.set_xlabel(f"quantiles de Normale(0, {sigma_global:.2f}²) [km/h]")
        qq.set_ylabel("quantiles des r_i [km/h]")
        qq.grid(alpha=0.3)
        qq.legend(fontsize=8, loc="upper left")

    fig.suptitle(f"{nom} : les résidus bruts r_i sont-ils gaussiens ? epsilon = {EPSILON:.0%} (graine {graine})")
    return fig


def main():
    rng, graine = create_rng(GRAINE)
    vrai = SpeedPolynomial(LONGUEUR, V0, VL, D, COEFS_LIBRES, speed_limit=V_LIMITE)
    x = generate_positions(N_POINTS, LONGUEUR, rng)
    bruit = Noise("normale", rng=rng, sigma_range=(ALPHA1, ALPHA2))
    aberrants = Outliers(EPSILON, V_LIMITE, rng)
    v = simulate_speeds(vrai, bruit, x, outliers=aberrants)
    sigmas, aberrantes = bruit.last_sigmas, aberrants.last_mask
    grille = np.linspace(0, LONGUEUR, 300)

    def rmse(est):
        return np.sqrt(np.mean((est.speed(grille) - vrai.speed(grille)) ** 2))

    # Référence : la même simulation SANS valeurs aberrantes (même graine, epsilon = 0)
    rng_propre, _ = create_rng(graine)
    x_p = generate_positions(N_POINTS, LONGUEUR, rng_propre)
    bruit_p = Noise("normale", rng=rng_propre, sigma_range=(ALPHA1, ALPHA2))
    v_p = simulate_speeds(vrai, bruit_p, x_p)
    rmse_propre = rmse(MaximumLikelihood(LONGUEUR, D, BASE, "sigma_variable").fit(x_p, v_p, sigmas=bruit_p.last_sigmas))

    methodes = {
        "Méthode naïve": (threshold_trimming(x, v, sigmas, LONGUEUR, D, BASE, C_SEUIL, N_BOUCLES_MAX),
                          f"seuil |e| < {C_SEUIL:g}·s", "naive"),
        "Méthode convolution": (convolution_welsch(x, v, sigmas, LONGUEUR, D, BASE, H_WELSCH, N_BOUCLES_MAX),
                                f"Welsch, h = {H_WELSCH:.2f}", "convolution"),
    }

    print(f"{aberrantes.sum()} voitures aberrantes sur {N_POINTS} (epsilon = {EPSILON:.0%}) ; "
          f"RMSE sans aberrantes : {rmse_propre:.2f} km/h")
    for nom, (boucles, detail, _) in methodes.items():
        print(f"\n{nom} ({detail})")
        print("boucle   RMSE   variation   utilisees   aberrantes ecartees   bonnes ecartees")
        for k, b in enumerate(boucles):
            ecartees = ~b.kept
            print(f"{k:5d} {rmse(b.estimator):7.2f} {b.change:10.4f} {b.kept.sum():11d} "
                  f"{(ecartees & aberrantes).sum():15d} {(ecartees & ~aberrantes).sum():17d}")
    print(f"\ngraine utilisee : {graine}   (pour regenerer : GRAINE = {graine})")

    # ---------------------------- figure 1 : une colonne par méthode ----------------------------
    fig, axes = plt.subplots(3, 2, figsize=(15, 12), layout="constrained", sharey="row",
                             gridspec_kw={"height_ratios": [3, 1.6, 1.6]})
    for colonne, (nom, (boucles, detail, _)) in enumerate(methodes.items()):
        courbes, erreurs, ecarts = axes[:, colonne]
        n = len(boucles)
        k = np.arange(n)
        tracees = indices_repartis(n, N_COURBES_MAX)
        couleurs = plt.cm.viridis(np.linspace(0.9, 0.1, len(tracees)))  # clair (boucle 0) -> foncé (finale)

        # 1) les voitures et la courbe au fil des boucles
        courbes.scatter(x[~aberrantes], v[~aberrantes], s=12, c="tab:gray", marker="+", linewidths=0.6, alpha=0.5,
                        label="voitures normales")
        courbes.scatter(x[aberrantes], v[aberrantes], s=12, c="tab:red", marker="x", linewidths=0.6, alpha=0.5,
                        label=f"voitures aberrantes ({aberrantes.sum()})")
        courbes.plot(grille, vrai.speed(grille), "b-", lw=2.5, label="vraie vitesse v(x)")
        for couleur, i in zip(couleurs, tracees):
            dernier = i == n - 1
            label = "boucle 0 (toutes les voitures)" if i == 0 else f"boucle {i} (finale)" if dernier else None
            courbes.plot(grille, boucles[i].estimator.speed(grille), color=couleur, lw=2.5 if dernier else 1.2,
                         ls="-" if dernier else "--", label=label)
        courbes.set_title(f"{nom} ({detail}) : {n - 1} boucle(s), RMSE {rmse(boucles[0].estimator):.2f} -> "
                          f"{rmse(boucles[-1].estimator):.2f} km/h")
        courbes.set_xlabel("position x [m]")
        courbes.set_ylabel("vitesse [km/h]")
        courbes.set_ylim(top=1.9 * V_LIMITE)
        courbes.grid(alpha=0.3)
        courbes.legend(fontsize=8, loc="upper center", ncols=3)

        # 2) erreur et variation à chaque boucle
        erreurs.plot(k, [rmse(b.estimator) for b in boucles], "o-", ms=4, color="tab:orange",
                     label="RMSE (vs vraie courbe)")
        erreurs.plot(k[1:], [b.change for b in boucles[1:]], "s--", ms=4, color="tab:purple",
                     label="variation depuis la boucle d'avant")
        erreurs.axhline(rmse_propre, color="gray", ls=":", label=f"RMSE sans aberrantes ({rmse_propre:.2f})")
        erreurs.set_yscale("log")
        erreurs.set_xlabel("boucle")
        erreurs.set_ylabel("km/h (échelle log)")
        erreurs.xaxis.set_major_locator(MaxNLocator(integer=True))
        erreurs.grid(alpha=0.3, which="both")
        erreurs.legend(fontsize=8)

        # 3) voitures écartées à chaque boucle
        vraies = np.array([(~b.kept & aberrantes).sum() for b in boucles])
        bonnes = np.array([(~b.kept & ~aberrantes).sum() for b in boucles])
        ecarts.bar(k, vraies, color="tab:red", alpha=0.7, label="aberrantes écartées")
        ecarts.bar(k, bonnes, bottom=vraies, color="tab:gray", alpha=0.7, label="bonnes voitures écartées")
        ecarts.axhline(aberrantes.sum(), color="tab:red", ls=":", lw=1, label="nombre total d'aberrantes")
        ecarts.set_xlabel("boucle")
        ecarts.set_ylabel("voitures écartées")
        ecarts.xaxis.set_major_locator(MaxNLocator(integer=True))
        ecarts.set_ylim(top=1.35 * max(aberrantes.sum(), (vraies + bonnes).max(), 1))
        ecarts.grid(alpha=0.3, axis="y")
        ecarts.legend(fontsize=8, loc="upper left")

    fig.suptitle(f"Robustesse : méthode naïve contre méthode convolution, epsilon = {EPSILON:.0%}, {N_POINTS} voitures "
                 f"(graine {graine})")
    dossier = Path(__file__).resolve().parents[2] / "figures"
    dossier.mkdir(exist_ok=True)
    fig.savefig(dossier / "12_naive_convolution.png", dpi=130)

    # ---------------------------- figures 2 et 3 : les résidus de chaque méthode ----------------------------
    for nom, (boucles, _, fichier) in methodes.items():
        figure_residus(nom, boucles, x, v, sigmas, aberrantes, graine).savefig(
            dossier / f"12_residus_{fichier}.png", dpi=130)
    if AFFICHER:
        plt.show()


if __name__ == "__main__":
    main()
