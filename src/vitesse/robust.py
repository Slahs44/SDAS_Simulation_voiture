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

3) RansacIterative : RANSAC sert à INITIALISER la détection itérative. On remplace l'étape (A) de la méthode 1
   (moindres carrés sur toutes les voitures, faussés par les aberrantes) par le résultat de RANSAC avec l'étape (C),
   puis on boucle (B)-(C)-(D) jusqu'à convergence. On cumule les deux avantages : un départ qui ne dépend pas des
   aberrantes (RANSAC) et un affinage jusqu'à convergence (méthode itérative), au lieu d'une seule étape (C).

4) AutoRobust : choisit automatiquement, pour CHAQUE jeu de données, entre plusieurs méthodes robustes
   (par défaut la détection itérative et RANSAC ; methods=... pour ajouter "ransac_iteratif").
   On calcule les deux estimations, puis on compte les voitures dans le « tube » de ± tube_threshold · sigma_i
   autour de chaque courbe estimée. On garde la courbe dont le tube contient le PLUS de voitures (à égalité : la
   plus petite somme des (r_i / sigma_i)² dans le tube). C'est le même critère que l'étape (B) de RANSAC : la courbe
   portée par le plus de voitures. Aucune information sur la vraie courbe n'est utilisée.

Les moindres carrés utilisés (sur toutes les voitures, ou sur les voitures gardées) sont ceux de MaximumLikelihood,
avec l'estimateur choisi : "sigma_variable" (pondérés par 1 / sigma_i², par défaut) ou "sigma_constant" (TP2).
"""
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

    def fit(self, x, v, sigmas, start=None):
        """start : None -> étape (A) = moindres carrés sur toutes les voitures (TP6) ;
                   des coefficients (dans la base choisie) -> on part de cette courbe à la place de (A)
                   (RansacIterative part ainsi du résultat de RANSAC). coefficients_lms vaut alors None."""
        x, v, sigmas = _check_data(x, v, sigmas, self.degree)
        P = basis_matrix(x, self.length, self.degree, self.basis)

        if start is None:
            c = self._least_squares(x, v, sigmas)                    # (A)
            self.coefficients_lms = c
        else:
            c = np.asarray(start, dtype=float)
            if c.shape != (self.degree + 1,):
                raise ValueError(f"start doit contenir {self.degree + 1} coefficients")
            self.coefficients_lms = None
        self.coefficients_one_iteration = None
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


class RansacIterative(_RobustBase):
    """RANSAC pour initialiser la détection itérative.

        estimateur = RansacIterative(length=1500, degree=4, threshold=3.0, rng=rng)
        estimateur.fit(x, v, sigmas)
        estimateur.coefficients         # après convergence de la détection itérative partie de RANSAC
        estimateur.ransac               # le Ransac ajusté (estimateur.ransac.coefficients : le point de départ)
        estimateur.iterative            # la détection itérative ajustée (n_iterations, inlier_mask, ...)"""

    def __init__(self, length, degree, basis="canonique", estimator="sigma_variable", threshold=3.0,
                 max_iterations_iterative=100, max_iterations_ransac=1000, probability=0.999, safety_factor=3,
                 rng=None):
        """Mêmes paramètres que Ransac et IterativeRejection (threshold est commun aux deux)."""
        super().__init__(length, degree, basis, estimator, threshold)
        self.ransac = Ransac(length, degree, basis, estimator, threshold, max_iterations_ransac, probability,
                             safety_factor, rng)
        self.iterative = IterativeRejection(length, degree, basis, estimator, threshold, max_iterations_iterative)

    def fit(self, x, v, sigmas, ransac_done=False):
        """ransac_done=True : self.ransac est déjà ajusté sur ces mêmes données (on ne le refait pas)."""
        if not ransac_done:
            self.ransac.fit(x, v, sigmas)
        self.iterative.fit(x, v, sigmas, start=self.ransac.coefficients)
        self.coefficients = self.iterative.coefficients
        self.inlier_mask = self.iterative.inlier_mask
        return self


class AutoRobust(_RobustBase):
    """Sélection automatique entre la détection itérative et RANSAC : le plus grand tube gagne.

        estimateur = AutoRobust(length=1500, degree=4, threshold=3.0, tube_threshold=3.0, rng=rng)
        estimateur.fit(x, v, sigmas)
        estimateur.choice            # "iteratif" ou "ransac" : la méthode retenue
        estimateur.coefficients      # ses coefficients
        estimateur.tube_counts       # {"iteratif": nb de voitures dans son tube, "ransac": ...}
        estimateur.iterative, estimateur.ransac   # les deux estimateurs ajustés
        estimateur.ransac_iterative               # RANSAC + détection itérative (si "ransac_iteratif" est demandé)

    Avec methods=("iteratif", "ransac", "ransac_iteratif"), RANSAC n'est calculé qu'une fois : il sert à la fois de
    candidat et de point de départ à "ransac_iteratif"."""

    METHODES = ("iteratif", "ransac", "ransac_iteratif")       # méthodes possibles

    def __init__(self, length, degree, basis="canonique", estimator="sigma_variable", threshold=3.0,
                 tube_threshold=None, max_iterations_iterative=100, max_iterations_ransac=1000, probability=0.999,
                 safety_factor=3, rng=None, methods=("iteratif", "ransac")):
        """threshold      : seuil de détection des méthodes robustes (T_i = threshold · sigma_i).
        tube_threshold : X, demi-largeur du tube de sélection en sigma_i (None : la même valeur que threshold).
        methods        : les méthodes candidates, parmi "iteratif", "ransac" et "ransac_iteratif" (au moins 2).
        Les autres paramètres sont ceux de IterativeRejection et de Ransac."""
        super().__init__(length, degree, basis, estimator, threshold)
        tube_threshold = threshold if tube_threshold is None else tube_threshold
        if tube_threshold <= 0:
            raise ValueError("tube_threshold doit être > 0")
        self.tube_threshold = float(tube_threshold)
        methods = tuple(methods)
        if len(methods) < 2 or len(set(methods)) != len(methods) or not set(methods) <= set(self.METHODES):
            raise ValueError(f"methods : au moins 2 méthodes différentes parmi {self.METHODES}")
        self.methods = methods
        self.iterative = IterativeRejection(length, degree, basis, estimator, threshold, max_iterations_iterative)
        self.ransac = Ransac(length, degree, basis, estimator, threshold, max_iterations_ransac, probability,
                             safety_factor, rng)
        self.ransac_iterative = RansacIterative(length, degree, basis, estimator, threshold, max_iterations_iterative,
                                                max_iterations_ransac, probability, safety_factor, rng)
        self.ransac_iterative.ransac = self.ransac                    # le même RANSAC : calculé une seule fois
        self.choice = None
        self.tube_counts = None

    def fit(self, x, v, sigmas):
        x, v, sigmas = _check_data(x, v, sigmas, self.degree)
        P = basis_matrix(x, self.length, self.degree, self.basis)
        candidats = {}
        if "iteratif" in self.methods:
            candidats["iteratif"] = self.iterative.fit(x, v, sigmas).coefficients
        if "ransac" in self.methods or "ransac_iteratif" in self.methods:
            self.ransac.fit(x, v, sigmas)
            if "ransac" in self.methods:
                candidats["ransac"] = self.ransac.coefficients
        if "ransac_iteratif" in self.methods:
            candidats["ransac_iteratif"] = self.ransac_iterative.fit(x, v, sigmas, ransac_done=True).coefficients
        self.tube_counts, erreurs, tubes = {}, {}, {}
        for nom, c in candidats.items():
            residus = (v - np.dot(P, c)) / sigmas                            # résidus en nombre de sigma_i
            tubes[nom] = np.abs(residus) < self.tube_threshold
            self.tube_counts[nom] = int(tubes[nom].sum())
            erreurs[nom] = np.sum(residus[tubes[nom]] ** 2)
        # le plus de voitures dans le tube ; à égalité, la plus petite erreur dans le tube
        self.choice = max(self.methods, key=lambda nom: (self.tube_counts[nom], -erreurs[nom]))
        self.coefficients = candidats[self.choice]
        self.inlier_mask = tubes[self.choice]
        return self
