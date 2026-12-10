"""
robust.py - Estimateurs ROBUSTES aux valeurs aberrantes (méthodes du TP6)
=========================================================================

Les moindres carrés (maximum_likelihood.py) donnent le même poids à toutes les voitures : quelques voitures
aberrantes (outliers.py) suffisent à tirer la courbe estimée. Les deux estimateurs ci-dessous cherchent d'abord
les voitures aberrantes, puis refont les moindres carrés SANS elles.

Test de détection (le même pour les deux) : avec un candidat ĉ et le résidu r_i = v_i - v_chapeau(x_i),
la voiture i est déclarée aberrante si

        |r_i| >= T_i       avec   T_i = threshold · sigma_i          (TP6 : T = 3 sigma, d'où threshold = 3)

Les sigma_i sont connus (précision du capteur de chaque voiture) : chaque voiture a donc son propre seuil.
Une voiture aberrante qui tombe par hasard à moins de T_i de la courbe n'est pas détectée (elle gêne peu).

1) IterativeRejection (TP6, partie 2) :
     (A) moindres carrés sur toutes les voitures ;
     (B) test de détection avec ce ĉ ;
     (C) moindres carrés sur les voitures NON détectées -> nouveau ĉ ;
     (D) retour en (B) tant que l'ensemble des voitures détectées change.
   Rapide, mais part de l'estimation (A), déjà faussée : si les aberrantes sont nombreuses, le test (B) garde les
   mauvaises voitures et l'algorithme converge vers une mauvaise courbe.

2) Ransac (RANdom SAmple Consensus, TP6, partie 3) :
     (A) pour t = 1, ..., N_R :
           (A.1) tirer au hasard n0 = d + 1 voitures différentes (le minimum pour déterminer un polynôme de degré d) ;
           (A.2) ĉ(t) = le polynôme qui passe exactement par ces n0 points ;
           (A.3) test de détection avec ĉ(t) : les voitures gardées (|r_i| < T_i) forment le « consensus » de ĉ(t) ;
     (B) garder le ĉ(t0) dont le consensus est le plus grand (à égalité : la plus petite somme des (r_i / sigma_i)²
         sur le consensus) ;
     (C) estimation finale : moindres carrés sur le consensus de ĉ(t0).
   Il suffit qu'UN des tirages ne contienne que des bonnes voitures : RANSAC marche même avec une majorité d'aberrantes.

   Nombre de tirages N_R (paramètre probability = p_ransac du TP) : si une proportion w des voitures sont bonnes,
   un tirage de n0 voitures est entièrement bon avec la probabilité w^n0. La probabilité d'avoir AU MOINS un
   tirage entièrement bon en N tirages est 1 - (1 - w^n0)^N ; elle dépasse p dès que

        N >= log(1 - p) / log(1 - w^n0)

   w est inconnu : on l'estime au fur et à mesure par (taille du meilleur consensus) / N_voitures, et on recalcule
   N_R = min(safety_factor · N, max_iterations) après chaque tirage (comme estim_MC_ransac.m, avec le même facteur 3).
   probability=None : pas de recalcul, on fait exactement max_iterations tirages.

Les moindres carrés utilisés (sur toutes les voitures, ou sur les voitures gardées) sont ceux de MaximumLikelihood,
avec l'estimateur choisi : "sigma_variable" (pondérés par 1 / sigma_i², par défaut) ou "sigma_constant" (TP2).

Trois autres méthodes, plus bas dans ce fichier (fonctions, voir explications.md sections 7.9 et 7.10) :
  - threshold_trimming : méthode naïve, rejet itératif avec une échelle robuste s = médiane(|e_i|) / 0,6745 ;
  - convolution_welsch : méthode convolution (régression de Welsch), maximise la convolution des résidus avec une
    gaussienne, tient jusqu'à ~80 % d'aberrantes ;
  - em_mixture         : mélange « pic gaussien + fond uniforme » ajusté par EM, estime aussi epsilon.
"""
from dataclasses import dataclass

import numpy as np

from vitesse.maximum_likelihood import ESTIMATEURS, MaximumLikelihood, basis_matrix


def _check_data(x, v, sigmas, degree):
    """Vérifie et convertit les données ; renvoie (x, v, sigmas) en tableaux numpy."""
    x = np.asarray(x, dtype=float)
    v = np.asarray(v, dtype=float)
    if sigmas is None:
        raise ValueError("les sigma_i sont obligatoires : ils fixent le seuil de détection T_i = threshold · sigma_i")
    sigmas = np.asarray(sigmas, dtype=float)
    if not (x.shape == v.shape == sigmas.shape):
        raise ValueError("x, v et sigmas doivent avoir la même taille")
    if np.any(sigmas <= 0):
        raise ValueError("tous les sigma_i doivent être > 0")
    if len(x) < degree + 1:
        raise ValueError(f"il faut au moins {degree + 1} points pour estimer un polynôme de degré {degree}")
    return x, v, sigmas


class _RobustBase:
    """Partie commune : paramètres, moindres carrés sur un sous-ensemble, vitesse estimée."""

    def __init__(self, length, degree, basis, estimator, threshold):
        if estimator not in ESTIMATEURS:
            raise ValueError(f"estimateur inconnu : {estimator!r} (choisir parmi {ESTIMATEURS})")
        if threshold <= 0:
            raise ValueError("threshold doit être > 0 (seuil T_i = threshold · sigma_i)")
        MaximumLikelihood(length, degree, basis, estimator)      # vérifie length, degree et basis
        self.length = length
        self.degree = degree
        self.basis = basis
        self.estimator = estimator
        self.threshold = float(threshold)
        self.coefficients = None        # estimation finale, dans la base choisie (remplie par fit)
        self.inlier_mask = None         # True : voiture gardée (non détectée aberrante) pour l'estimation finale

    def _least_squares(self, x, v, sigmas, mask=None):
        """Moindres carrés (MaximumLikelihood) sur les voitures où mask est True (toutes si mask=None)."""
        if mask is not None:
            x, v, sigmas = x[mask], v[mask], sigmas[mask]
        return MaximumLikelihood(self.length, self.degree, self.basis, self.estimator).fit(x, v, sigmas=sigmas).coefficients

    def _kept(self, P, v, sigmas, c):
        """Test de détection : True pour les voitures gardées, |v_i - v_chapeau(x_i)| < threshold · sigma_i."""
        return np.abs(v - np.dot(P, c)) < self.threshold * sigmas

    def speed(self, x):
        """Vitesse estimée v_chapeau(x) [km/h] avec l'estimation finale (appeler fit() d'abord)."""
        return self.speed_from(self.coefficients, x)

    def speed_from(self, coefficients, x):
        """Vitesse [km/h] du polynôme de coefficients `coefficients` (dans la base choisie), aux positions x."""
        if coefficients is None:
            raise ValueError("appelle fit(x, v, sigmas) d'abord")
        return np.dot(basis_matrix(np.atleast_1d(x), self.length, self.degree, self.basis), coefficients)


class IterativeRejection(_RobustBase):
    """Moindres carrés avec détection itérative des valeurs aberrantes (TP6, partie 2).

        estimateur = IterativeRejection(length=1500, degree=4, threshold=3.0)
        estimateur.fit(x, v, sigmas)
        estimateur.coefficients                 # après convergence
        estimateur.coefficients_one_iteration   # après une seule détection (étapes A, B, C)
        estimateur.coefficients_lms             # étape (A) : moindres carrés sur toutes les voitures
        estimateur.n_iterations, estimateur.inlier_mask"""

    def __init__(self, length, degree, basis="canonique", estimator="sigma_variable", threshold=3.0,
                 max_iterations=100):
        """threshold      : seuil T_i = threshold · sigma_i (TP6 : 3).
        max_iterations : nombre maximal de passages par (B)-(C) (TP6 : nb_it_max = 100)."""
        super().__init__(length, degree, basis, estimator, threshold)
        if max_iterations < 1:
            raise ValueError("max_iterations doit être >= 1")
        self.max_iterations = int(max_iterations)
        self.coefficients_lms = None
        self.coefficients_one_iteration = None
        self.n_iterations = None        # nombre d'estimations (C) faites

    def fit(self, x, v, sigmas):
        x, v, sigmas = _check_data(x, v, sigmas, self.degree)
        P = basis_matrix(x, self.length, self.degree, self.basis)

        c = self._least_squares(x, v, sigmas)                        # (A)
        self.coefficients_lms = c
        mask = np.ones(len(x), dtype=bool)
        self.n_iterations = 0
        while self.n_iterations < self.max_iterations:
            nouveau = self._kept(P, v, sigmas, c)                    # (B)
            if self.n_iterations > 0 and np.array_equal(nouveau, mask):
                break                                                # (D) plus rien ne change : convergé
            if nouveau.sum() < self.degree + 1:
                break                                                # trop peu de voitures gardées : on s'arrête
            mask = nouveau
            c = self._least_squares(x, v, sigmas, mask)              # (C)
            self.n_iterations += 1
            if self.n_iterations == 1:
                self.coefficients_one_iteration = c
        if self.coefficients_one_iteration is None:                 # aucune itération possible
            self.coefficients_one_iteration = c
        self.coefficients = c
        self.inlier_mask = mask
        return self


class Ransac(_RobustBase):
    """Estimateur RANSAC (TP6, partie 3).

        estimateur = Ransac(length=1500, degree=4, threshold=3.0, max_iterations=1000, probability=0.999, rng=rng)
        estimateur.fit(x, v, sigmas)
        estimateur.coefficients                 # avec l'étape (C) : moindres carrés sur le consensus
        estimateur.coefficients_without_refit   # sans l'étape (C) : le meilleur polynôme tiré, ĉ(t0)
        estimateur.n_iterations                 # nombre de tirages faits
        estimateur.n_inliers, estimateur.inlier_mask   # taille et masque du meilleur consensus"""

    def __init__(self, length, degree, basis="canonique", estimator="sigma_variable", threshold=3.0,
                 max_iterations=1000, probability=0.999, safety_factor=3, rng=None):
        """threshold      : seuil T_i = threshold · sigma_i (TP6 : 3).
        max_iterations : nombre maximal de tirages (TP6 : nb_it_RANSAC = 1000).
        probability    : probabilité voulue d'avoir tiré au moins une fois n0 bonnes voitures (TP6 : p_ransac = 0.999) ;
                         le nombre de tirages est alors recalculé au fur et à mesure. None : max_iterations tirages.
        safety_factor  : le nombre de tirages calculé est multiplié par ce facteur (3 dans estim_MC_ransac.m).
        rng            : le générateur aléatoire du programme (tirage des n0 voitures)."""
        super().__init__(length, degree, basis, estimator, threshold)
        if max_iterations < 1:
            raise ValueError("max_iterations doit être >= 1")
        if probability is not None and not 0 < probability < 1:
            raise ValueError("probability doit être entre 0 et 1 (exclus), ou None")
        if safety_factor <= 0:
            raise ValueError("safety_factor doit être > 0")
        self.max_iterations = int(max_iterations)
        self.probability = probability
        self.safety_factor = safety_factor
        self.rng = rng if rng is not None else np.random.default_rng()
        self.n_points_sample = degree + 1        # n0 : le minimum pour déterminer un polynôme de degré d
        self.coefficients_without_refit = None
        self.n_iterations = None
        self.n_inliers = None

    def required_iterations(self, inlier_fraction):
        """Nombre de tirages pour avoir, avec la probabilité self.probability, au moins un tirage de n0 bonnes
        voitures quand une proportion inlier_fraction des voitures sont bonnes (sans facteur ni plafond) :
        log(1 - p) / log(1 - w^n0)."""
        tiny = 1e-16
        p_mauvais = min(1 - tiny, max(tiny, 1 - inlier_fraction ** self.n_points_sample))   # P(tirage pas tout bon)
        return int(np.ceil(np.log(1 - self.probability) / np.log(p_mauvais)))

    def fit(self, x, v, sigmas):
        x, v, sigmas = _check_data(x, v, sigmas, self.degree)
        P = basis_matrix(x, self.length, self.degree, self.basis)
        n = len(x)
        seuils = self.threshold * sigmas

        meilleur_nb, meilleure_err, meilleur_c = -1, np.inf, None
        n_tirages = self.max_iterations
        t = 0
        while t < n_tirages:
            t += 1
            indices = self.rng.choice(n, self.n_points_sample, replace=False)        # (A.1)
            try:
                c = np.linalg.solve(P[indices], v[indices])                          # (A.2) passe par les n0 points
            except np.linalg.LinAlgError:                                            # points confondus : tirage perdu
                continue
            residus = v - np.dot(P, c)
            gardes = np.abs(residus) < seuils                                        # (A.3) consensus de ĉ(t)
            nb = int(gardes.sum())
            if nb >= meilleur_nb:                                                    # (B) plus grand consensus
                err = np.sum((residus[gardes] / sigmas[gardes]) ** 2)
                if nb > meilleur_nb or err < meilleure_err:                          # égalité : plus petite erreur
                    meilleur_nb, meilleure_err, meilleur_c = nb, err, c
            if self.probability is not None:                                         # recalcul de N_R
                n_tirages = min(int(self.safety_factor * self.required_iterations(meilleur_nb / n)),
                                self.max_iterations)

        if meilleur_c is None:
            raise ValueError("RANSAC : aucun tirage n'a donné de polynôme (positions confondues ?)")
        self.n_iterations = t
        self.n_inliers = meilleur_nb
        self.coefficients_without_refit = meilleur_c
        self.inlier_mask = self._kept(P, v, sigmas, meilleur_c)
        self.coefficients = self._least_squares(x, v, sigmas, self.inlier_mask)      # (C)
        return self

# =====================================================================================================================
# Méthodes naïve, EM et convolution
# =====================================================================================================================
#
# robust.py - Rendre l'estimation robuste aux voitures aberrantes : trois méthodes
# ================================================================================
#
# 1) La méthode NAÏVE (threshold_trimming) : retirer, boucle après boucle, les voitures trop loin de la courbe.
#    C'est la méthode de référence, la plus simple : les autres méthodes doivent faire MIEUX qu'elle.
# 2) La méthode EM (em_mixture) : on modélise les mesures comme un MÉLANGE « pic gaussien autour de la courbe
#    + fond uniforme pour les aberrantes », et on l'ajuste par l'algorithme EM (détails plus bas).
# 3) La méthode CONVOLUTION (convolution_welsch) : on fait glisser une gaussienne sur les résidus et on cherche la
#    courbe pour laquelle le pic des résidus est le plus haut (régression de Welsch, détails plus bas).
#
# Toutes réutilisent l'estimateur du maximum de vraisemblance "sigma_variable" (maximum_likelihood.py, moindres
# carrés pondérés par 1 / sigma_i², sigma_i connus) SANS le modifier : à chaque boucle on le recalcule simplement,
# sur les voitures gardées (naïve) ou avec des poids (EM).
#
# Notations (comme dans explications.md) :
#     r_i = v_i - v_chapeau(x_i)                 résidu de la voiture i par rapport à la courbe estimée
#     e_i = r_i / sigma_i                        résidu standardisé (≈ Normale(0, 1) pour une voiture normale)
#     s   = médiane(|e_i|) / 0,6745              échelle robuste des e_i (≈ 1 si la courbe est bonne)
#
#     Pourquoi 0,6745 : pour X ~ Normale(0, 1), la médiane de |X| vaut 0,6745 (quantile à 75 % de la loi normale).
#     Donc médiane(|e_i|) / 0,6745 ≈ 1 quand le bruit est gaussien, et les valeurs aberrantes ne la font presque
#     pas bouger (contrairement à l'écart-type, gonflé par elles).
#
# Méthode naïve (rejet dur itéré, « seuil ») :
#     boucle 0 : estimation sur toutes les voitures ;
#     boucle k : on garde les voitures avec |e_i| < c · s (c = 3), en réévaluant TOUTES les voitures (une voiture
#                retirée par erreur peut revenir), puis on réestime sur les voitures gardées.
#     Arrêt : quand l'ensemble des voitures gardées ne change plus (ou après max_loops boucles).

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
