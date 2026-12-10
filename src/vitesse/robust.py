"""
robust.py - Rendre l'estimation robuste aux voitures aberrantes : trois méthodes
================================================================================

1) La méthode NAÏVE (threshold_trimming) : retirer, boucle après boucle, les voitures trop loin de la courbe.
   C'est la méthode de référence, la plus simple : les autres méthodes doivent faire MIEUX qu'elle.
2) La méthode EM (em_mixture) : on modélise les mesures comme un MÉLANGE « pic gaussien autour de la courbe
   + fond uniforme pour les aberrantes », et on l'ajuste par l'algorithme EM (détails plus bas).
3) La méthode CONVOLUTION (convolution_welsch) : on fait glisser une gaussienne sur les résidus et on cherche la
   courbe pour laquelle le pic des résidus est le plus haut (régression de Welsch, détails plus bas).

Toutes réutilisent l'estimateur du maximum de vraisemblance "sigma_variable" (maximum_likelihood.py, moindres
carrés pondérés par 1 / sigma_i², sigma_i connus) SANS le modifier : à chaque boucle on le recalcule simplement,
sur les voitures gardées (naïve) ou avec des poids (EM).

Notations (comme dans explications.md) :
    r_i = v_i - v_chapeau(x_i)                 résidu de la voiture i par rapport à la courbe estimée
    e_i = r_i / sigma_i                        résidu standardisé (≈ Normale(0, 1) pour une voiture normale)
    s   = médiane(|e_i|) / 0,6745              échelle robuste des e_i (≈ 1 si la courbe est bonne)

    Pourquoi 0,6745 : pour X ~ Normale(0, 1), la médiane de |X| vaut 0,6745 (quantile à 75 % de la loi normale).
    Donc médiane(|e_i|) / 0,6745 ≈ 1 quand le bruit est gaussien, et les valeurs aberrantes ne la font presque
    pas bouger (contrairement à l'écart-type, gonflé par elles).

Méthode naïve (rejet dur itéré, « seuil ») :
    boucle 0 : estimation sur toutes les voitures ;
    boucle k : on garde les voitures avec |e_i| < c · s (c = 3), en réévaluant TOUTES les voitures (une voiture
               retirée par erreur peut revenir), puis on réestime sur les voitures gardées.
    Arrêt : quand l'ensemble des voitures gardées ne change plus (ou après max_loops boucles).
"""
from dataclasses import dataclass

import numpy as np

from vitesse.maximum_likelihood import MaximumLikelihood

MEDIANE_ABS_NORMALE = 0.6745     # médiane de |X| pour X ~ Normale(0, 1)
GRILLE = 300                     # nombre de points pour comparer deux courbes successives


@dataclass
class TrimmingStep:
    """Une boucle : l'estimation obtenue, les voitures gardées, et la variation de la courbe depuis la boucle d'avant."""
    estimator: MaximumLikelihood       # l'estimation de cette boucle (estimator.speed(x) donne la courbe)
    kept: np.ndarray                   # True pour les voitures utilisées dans cette estimation
    change: float                      # variation [km/h] par rapport à la boucle précédente (nan pour la boucle 0)


def robust_scale(e):
    """Échelle robuste s = médiane(|e_i|) / 0,6745 (≈ l'écart-type si e est gaussien, insensible aux aberrantes)."""
    return np.median(np.abs(e)) / MEDIANE_ABS_NORMALE


def curve_change(est_a, est_b, length):
    """Variation entre deux courbes : racine de la moyenne de leur différence au carré sur [0, L] [km/h]

        variation = racine( (1/L) · intégrale de 0 à L de (v_a(x) - v_b(x))² dx )   (sur une grille de GRILLE points)"""
    grille = np.linspace(0.0, length, GRILLE)
    return float(np.sqrt(np.mean((est_a.speed(grille) - est_b.speed(grille)) ** 2)))


def threshold_trimming(x, v, sigmas, length, degree, basis="canonique", c=3.0, max_loops=20):
    """Méthode naïve « seuil » : renvoie la liste des boucles (TrimmingStep), la dernière étant le résultat.

    x, v, sigmas : positions [m], vitesses mesurées [km/h] et écarts-types sigma_i [km/h] de chaque voiture
    length, degree, basis : comme pour MaximumLikelihood
    c         : on garde les voitures avec |e_i| < c · s
    max_loops : sécurité, nombre maximal de boucles (si la boucle oscillait entre deux ensembles)"""
    x, v, sigmas = np.asarray(x, float), np.asarray(v, float), np.asarray(sigmas, float)

    def estimer(garde, precedente):
        est = MaximumLikelihood(length, degree, basis, "sigma_variable").fit(x[garde], v[garde], sigmas=sigmas[garde])
        variation = np.nan if precedente is None else curve_change(est, precedente.estimator, length)
        return TrimmingStep(est, garde, variation)

    garde = np.ones(len(x), dtype=bool)
    boucles = [estimer(garde, None)]                       # boucle 0 : toutes les voitures
    for _ in range(max_loops):
        e = (v - boucles[-1].estimator.speed(x)) / sigmas  # résidus standardisés de TOUTES les voitures
        nouveau = np.abs(e) < c * robust_scale(e)
        if np.array_equal(nouveau, garde) or nouveau.sum() <= degree:
            break                                          # plus rien ne change (ou trop peu de voitures)
        garde = nouveau
        boucles.append(estimer(garde, boucles[-1]))
    return boucles


# =====================================================================================================================
# 2) La méthode EM : mélange « pic gaussien + fond uniforme »
# =====================================================================================================================
#
# Le modèle de chaque vitesse mesurée v_i (densité de probabilité) :
#
#     f(v_i) = (1 - epsilon) · Normale(v_i ; v_chapeau(x_i), (s · sigma_i)²)  +  epsilon · b
#
#   - le PIC : une voiture normale est autour de la courbe, avec l'écart-type de son capteur sigma_i
#     (s est un facteur d'échelle, ≈ 1 si les sigma_i sont justes) ;
#   - le FOND : une voiture aberrante peut avoir n'importe quelle vitesse, avec une densité constante
#     b = 1 / (max(v) - min(v)), estimée sur les données (on ne suppose pas connue la loi de la simulation) ;
#   - epsilon : la proportion de voitures aberrantes, INCONNUE, estimée elle aussi.
#
# L'algorithme EM alterne deux étapes jusqu'à ce que la courbe ne bouge plus :
#   E (« espérance ») : pour chaque voiture, la probabilité qu'elle soit aberrante sachant la courbe actuelle
#         tau_i = epsilon · b / f(v_i)
#   M (« maximisation ») : on maximise la vraisemblance en tenant compte de ces probabilités :
#         - la courbe : moindres carrés pondérés avec les poids  w_i = (1 - tau_i) / sigma_i²
#           (une voiture sûrement aberrante, tau_i ≈ 1, ne compte presque plus) ;
#         - s² = somme (1 - tau_i) · e_i²  /  somme (1 - tau_i)        (e_i = r_i / sigma_i)
#         - epsilon = moyenne des tau_i.
# À la fin, une voiture est classée aberrante si tau_i > 1/2 : c'est la règle de décision bayésienne, le seuil
# « où le pic domine le fond » s'adapte tout seul à epsilon (pas de constante c à choisir).
#
# Pourquoi elle résiste mieux que la naïve : elle cherche le PIC (les voitures normales sont concentrées autour de
# la courbe, les aberrantes étalées), alors que la naïve s'appuie sur la médiane, qui tombe parmi les aberrantes dès
# qu'elles dépassent 50 %. Limite : elle suppose un fond à peu près plat.

EPSILON_DEPART = 0.5             # proportion d'aberrantes supposée au départ (on ne sait rien : moitié-moitié)
TOL_EM = 1e-4                    # arrêt quand la courbe bouge de moins de TOL_EM km/h entre deux itérations


@dataclass
class EMStep(TrimmingStep):
    """Une itération de l'EM : comme TrimmingStep, plus les probabilités tau_i, l'échelle s et epsilon estimés.
    kept = les voitures classées normales (tau_i <= 1/2)."""
    tau: np.ndarray                    # probabilité que chaque voiture soit aberrante
    scale: float                       # s, facteur d'échelle du pic (≈ 1)
    epsilon: float                     # proportion d'aberrantes estimée


def em_mixture(x, v, sigmas, length, degree, basis="canonique", max_loops=200, tol=TOL_EM):
    """Méthode EM « pic gaussien + fond uniforme » : renvoie la liste des itérations (EMStep), la dernière étant
    le résultat.

    x, v, sigmas : positions [m], vitesses mesurées [km/h] et écarts-types sigma_i [km/h] de chaque voiture
    length, degree, basis : comme pour MaximumLikelihood
    max_loops : nombre maximal d'itérations ; tol : arrêt quand la courbe bouge de moins de tol km/h"""
    x, v, sigmas = np.asarray(x, float), np.asarray(v, float), np.asarray(sigmas, float)
    b = 1.0 / (v.max() - v.min())                           # densité du fond uniforme

    def estimer(poids):
        # moindres carrés pondérés par poids / sigma_i² : on passe des sigma « effectifs » sigma_i / racine(poids)
        poids = np.clip(poids, 1e-12, None)
        return MaximumLikelihood(length, degree, basis, "sigma_variable").fit(x, v, sigmas=sigmas / np.sqrt(poids))

    # Départ : l'estimation habituelle sur toutes les voitures, s = échelle robuste, epsilon = 1/2
    est = estimer(np.ones(len(x)))
    s = robust_scale((v - est.speed(x)) / sigmas)
    eps = EPSILON_DEPART
    iterations = [EMStep(est, np.ones(len(x), dtype=bool), np.nan, np.zeros(len(x)), s, eps)]

    for _ in range(max_loops):
        # E : probabilité que chaque voiture soit aberrante
        ecart_type = s * sigmas
        pic = (1 - eps) * np.exp(-0.5 * ((v - est.speed(x)) / ecart_type) ** 2) / (np.sqrt(2 * np.pi) * ecart_type)
        fond = eps * b
        tau = fond / (pic + fond)

        # M : la courbe, puis s et epsilon
        precedente = est
        est = estimer(1 - tau)
        e = (v - est.speed(x)) / sigmas
        s = float(np.sqrt(np.sum((1 - tau) * e ** 2) / np.sum(1 - tau)))
        eps = float(tau.mean())

        variation = curve_change(est, precedente, length)
        iterations.append(EMStep(est, tau <= 0.5, variation, tau, s, eps))
        if variation < tol:
            break
    return iterations


# =====================================================================================================================
# 3) La méthode CONVOLUTION (régression de Welsch, « maximum de corrélation »)
# =====================================================================================================================
#
# L'idée : les résidus standardisés e_i = (v_i - v_chapeau(x_i)) / sigma_i des voitures normales forment un PIC
# autour de 0, les aberrantes un fond étalé. On fait glisser une gaussienne de largeur h sur ces résidus
# (une CONVOLUTION) et on cherche la courbe pour laquelle le pic est le plus haut en 0 :
#
#     J(c) = (1/N) · somme_i exp( - e_i(c)² / (2 h²) )        à MAXIMISER par rapport aux coefficients c
#
# J(c) est exactement la convolution de l'histogramme des e_i avec une gaussienne de largeur h, évaluée en 0.
# Une voiture loin de la courbe (|e_i| >> h) apporte exp(-grand) ≈ 0 : elle est ignorée automatiquement.
# C'est le M-estimateur de Welsch (aussi appelé « maximum de corrélation » / correntropy).
#
# Calcul (moindres carrés repondérés itérativement) : en annulant la dérivée de J, on trouve qu'à l'optimum la courbe
# est l'estimation pondérée avec les poids
#
#     w_i = exp( - e_i² / (2 h²) ) / sigma_i²
#
# On part donc de l'estimation habituelle, puis on alterne « calculer les poids » / « refaire la courbe pondérée »
# jusqu'à ce que la courbe ne bouge plus. Chaque itération fait augmenter J.
#
# Le choix de h : les sigma_i sont connus, donc les e_i des voitures normales suivent Normale(0, 1). La constante de
# la littérature h = 2,9846 donne 95 % d'efficacité sur un bruit gaussien (on ne perd presque rien sans aberrantes).
# Une voiture « compte » (kept) si son poids relatif dépasse 1/2, c'est-à-dire |e_i| < h · racine(2 ln 2) ≈ 3,5.

H_WELSCH = 2.9846                # largeur du noyau (unités de sigma_i) : 95 % d'efficacité sur bruit gaussien


@dataclass
class ConvolutionStep(TrimmingStep):
    """Une itération de la méthode convolution : comme TrimmingStep, plus les poids relatifs et la valeur de J."""
    weights: np.ndarray                # poids relatif de chaque voiture, exp(-e_i² / 2h²), entre 0 et 1
    objective: float                   # J(c) = moyenne des exp(-e_i² / 2h²) : la convolution en 0, à maximiser


def convolution_welsch(x, v, sigmas, length, degree, basis="canonique", h=H_WELSCH, max_loops=200, tol=TOL_EM):
    """Méthode convolution (Welsch) : renvoie la liste des itérations (ConvolutionStep), la dernière étant le
    résultat.

    x, v, sigmas : positions [m], vitesses mesurées [km/h] et écarts-types sigma_i [km/h] de chaque voiture
    length, degree, basis : comme pour MaximumLikelihood
    h : largeur du noyau gaussien, en unités de sigma_i ; max_loops, tol : arrêt quand la courbe bouge de moins
    de tol km/h"""
    x, v, sigmas = np.asarray(x, float), np.asarray(v, float), np.asarray(sigmas, float)

    def noyau(est):
        e = (v - est.speed(x)) / sigmas
        return np.exp(-0.5 * (e / h) ** 2)                  # poids relatifs, entre 0 et 1

    def etape(est, precedente):
        poids = noyau(est)
        variation = np.nan if precedente is None else curve_change(est, precedente.estimator, length)
        return ConvolutionStep(est, poids >= 0.5, variation, poids, float(poids.mean()))

    est = MaximumLikelihood(length, degree, basis, "sigma_variable").fit(x, v, sigmas=sigmas)
    iterations = [etape(est, None)]                         # départ : l'estimation habituelle
    for _ in range(max_loops):
        poids = np.clip(iterations[-1].weights, 1e-12, None)
        # courbe pondérée par poids / sigma_i² : on passe des sigma « effectifs » sigma_i / racine(poids)
        est = MaximumLikelihood(length, degree, basis, "sigma_variable").fit(x, v, sigmas=sigmas / np.sqrt(poids))
        iterations.append(etape(est, iterations[-1]))
        if iterations[-1].change < tol:
            break
    return iterations
