"""Tests des estimateurs robustes (robust.py). Lancer avec :  pytest tests/test_robust.py -v"""
import numpy as np
import pytest

from vitesse import (AutoRobust, IterativeRejection, MaximumLikelihood, Noise, Outliers, Ransac, RansacIterative, SpeedPolynomial, create_rng,
                     generate_positions, simulate_speeds)

# ----------------------------------------------------------------------
# 1. PARAMETRES
# ----------------------------------------------------------------------
LONGUEUR = 1500.0                    # longueur du tronçon [m]
V0, VL = 40.0, 35.0                  # vitesses de début et de fin [km/h]
D = 4                                # degré du polynôme
V_LIMITE = 90.0                      # limite de vitesse [km/h] (aberrantes entre 0 et 1,5 · V_LIMITE)
ALPHA1, ALPHA2 = 2.0, 8.0            # plage des sigma_i [km/h]
N_POINTS = 1000                      # nombre de voitures
GRAINE = 0                           # graine aléatoire
TOL_RMSE = 1.0                       # erreur tolérée sur la courbe pour un estimateur robuste [km/h]


def simuler(epsilon, graine=GRAINE):
    """Renvoie (vrai polynôme, x, v, sigmas, masque des aberrantes, rng)."""
    rng, _ = create_rng(graine)
    vrai = SpeedPolynomial(LONGUEUR, V0, VL, D, None, speed_limit=V_LIMITE)
    x = generate_positions(N_POINTS, LONGUEUR, rng)
    bruit = Noise("normale", rng=rng, sigma_range=(ALPHA1, ALPHA2))
    aberrants = Outliers(epsilon, V_LIMITE, rng)
    v = simulate_speeds(vrai, bruit, x, outliers=aberrants)
    return vrai, x, v, bruit.last_sigmas, aberrants.last_mask, rng


def rmse(vrai, estimateur):
    grille = np.linspace(0, LONGUEUR, 300)
    return np.sqrt(np.mean((estimateur.speed(grille) - vrai.speed(grille)) ** 2))


# --------------------- sans valeurs aberrantes ---------------------
def test_without_noise_ransac_finds_the_exact_polynomial():
    vrai = SpeedPolynomial(LONGUEUR, V0, VL, D, None, speed_limit=V_LIMITE)
    x = np.linspace(0, LONGUEUR, 200)
    est = Ransac(LONGUEUR, D, rng=np.random.default_rng(GRAINE)).fit(x, vrai.speed(x), np.ones(200))
    np.testing.assert_allclose(est.speed(x), vrai.speed(x), atol=1e-6)
    np.testing.assert_allclose(est.speed_from(est.coefficients_without_refit, x), vrai.speed(x), atol=1e-6)
    assert est.inlier_mask.all()


def test_without_outliers_robust_estimators_are_close_to_least_squares():
    vrai, x, v, sigmas, _, rng = simuler(0.0)
    lms = MaximumLikelihood(LONGUEUR, D, estimator="sigma_variable").fit(x, v, sigmas=sigmas)
    iteratif = IterativeRejection(LONGUEUR, D).fit(x, v, sigmas)
    ransac = Ransac(LONGUEUR, D, rng=rng).fit(x, v, sigmas)
    np.testing.assert_allclose(iteratif.coefficients_lms, lms.coefficients)
    for est in (iteratif, ransac):
        assert est.inlier_mask.mean() > 0.95                  # presque toutes les voitures sont gardées
        assert rmse(vrai, est) < TOL_RMSE
    assert iteratif.inlier_mask.mean() > 0.99                 # à 3 sigma_i, on ne rejette que ~0,3 % des voitures


# --------------------- avec valeurs aberrantes ---------------------
@pytest.mark.parametrize("epsilon", [0.1, 0.3])
def test_both_robust_estimators_beat_least_squares(epsilon):
    vrai, x, v, sigmas, _, rng = simuler(epsilon)
    lms = MaximumLikelihood(LONGUEUR, D, estimator="sigma_variable").fit(x, v, sigmas=sigmas)
    for est in (IterativeRejection(LONGUEUR, D).fit(x, v, sigmas), Ransac(LONGUEUR, D, rng=rng).fit(x, v, sigmas)):
        assert rmse(vrai, est) < TOL_RMSE
        assert rmse(vrai, est) < rmse(vrai, lms) / 3


def test_ransac_works_with_a_majority_of_outliers():
    # le nombre de tirages calculé garantit un tirage sans aberrante, pas un tirage PRECIS (5 points bruités) :
    # avec p_ransac le résultat est déjà bien meilleur que les moindres carrés, avec plus de tirages il est précis
    vrai, x, v, sigmas, _, rng = simuler(0.6)
    lms = MaximumLikelihood(LONGUEUR, D, estimator="sigma_variable").fit(x, v, sigmas=sigmas)
    assert rmse(vrai, Ransac(LONGUEUR, D, rng=rng).fit(x, v, sigmas)) < rmse(vrai, lms) / 2
    beaucoup = Ransac(LONGUEUR, D, max_iterations=5000, probability=None, rng=rng).fit(x, v, sigmas)
    assert rmse(vrai, beaucoup) < TOL_RMSE


def test_ransac_detects_the_outliers():
    _, x, v, sigmas, aberrants, rng = simuler(0.3)
    est = Ransac(LONGUEUR, D, rng=rng).fit(x, v, sigmas)
    normaux = ~aberrants
    assert est.inlier_mask[normaux].mean() > 0.95                       # presque toutes les bonnes voitures gardées
    assert est.inlier_mask[aberrants].mean() < 0.35                     # seules celles proches de la courbe restent
    # (environ 2 · 3 · sigma_i / 135 km/h ~ 22 % des aberrantes tombent par hasard à moins de 3 sigma_i de la courbe)
    assert est.n_inliers == int(est.inlier_mask.sum())


# --------------------- nombre de tirages de RANSAC ---------------------
def test_ransac_without_probability_does_max_iterations():
    _, x, v, sigmas, _, rng = simuler(0.3)
    assert Ransac(LONGUEUR, D, max_iterations=50, probability=None, rng=rng).fit(x, v, sigmas).n_iterations == 50


def test_ransac_stops_early_with_probability_and_more_outliers_need_more_draws():
    tirages = []
    for epsilon in (0.1, 0.5):
        _, x, v, sigmas, _, rng = simuler(epsilon)
        est = Ransac(LONGUEUR, D, max_iterations=1000, probability=0.999, rng=rng).fit(x, v, sigmas)
        tirages.append(est.n_iterations)
    assert tirages[0] < tirages[1] < 1000


def test_required_iterations_formula():
    est = Ransac(LONGUEUR, 2, probability=0.99)                 # n0 = 3
    w = 0.5                                                     # P(3 bonnes voitures) = 1/8
    attendu = np.ceil(np.log(0.01) / np.log(1 - w ** 3))
    assert est.required_iterations(w) == attendu
    assert 1 - (1 - w ** 3) ** attendu >= 0.99 > 1 - (1 - w ** 3) ** (attendu - 1)


# --------------------- détection itérative ---------------------
def test_iterative_rejection_converges_and_keeps_first_iteration():
    _, x, v, sigmas, _, _ = simuler(0.2)
    est = IterativeRejection(LONGUEUR, D).fit(x, v, sigmas)
    assert 1 <= est.n_iterations < est.max_iterations
    assert not np.allclose(est.coefficients_one_iteration, est.coefficients_lms)


# --------------------- vérifications des paramètres ---------------------
def test_invalid_parameters_raise():
    _, x, v, sigmas, _, _ = simuler(0.0)
    with pytest.raises(ValueError):
        Ransac(LONGUEUR, D).fit(x, v, None)                     # sigma_i obligatoires (seuil)
    with pytest.raises(ValueError):
        Ransac(LONGUEUR, D, probability=1.0)
    with pytest.raises(ValueError):
        IterativeRejection(LONGUEUR, D, threshold=0.0)
    with pytest.raises(ValueError):
        IterativeRejection(LONGUEUR, D, estimator="inconnu")


# --------------------- sélection automatique ---------------------
def test_auto_robust_keeps_the_method_with_the_largest_tube():
    _, x, v, sigmas, _, rng = simuler(0.3)
    est = AutoRobust(LONGUEUR, D, rng=rng).fit(x, v, sigmas)
    autre = "ransac" if est.choice == "iteratif" else "iteratif"
    assert est.tube_counts[est.choice] >= est.tube_counts[autre]
    attendu = est.iterative.coefficients if est.choice == "iteratif" else est.ransac.coefficients
    np.testing.assert_array_equal(est.coefficients, attendu)
    assert est.inlier_mask.sum() == est.tube_counts[est.choice]


def test_auto_robust_is_accurate_with_outliers():
    vrai, x, v, sigmas, _, rng = simuler(0.3)
    assert rmse(vrai, AutoRobust(LONGUEUR, D, rng=rng).fit(x, v, sigmas)) < TOL_RMSE


def test_auto_robust_avoids_a_broken_iterative_estimate():
    # 1 seule itération sur des données très contaminées : la détection itérative reste loin, RANSAC non
    vrai, x, v, sigmas, _, rng = simuler(0.6)
    est = AutoRobust(LONGUEUR, D, max_iterations_iterative=1, max_iterations_ransac=3000, probability=None,
                     rng=rng).fit(x, v, sigmas)
    assert rmse(vrai, est.iterative) > rmse(vrai, est.ransac)
    assert est.choice == "ransac"


# --------------------- RANSAC pour initialiser la détection itérative ---------------------
def test_ransac_iterative_starts_from_ransac():
    _, x, v, sigmas, _, rng = simuler(0.3)
    est = RansacIterative(LONGUEUR, D, rng=rng).fit(x, v, sigmas)
    seul = IterativeRejection(LONGUEUR, D).fit(x, v, sigmas, start=est.ransac.coefficients)
    np.testing.assert_allclose(est.coefficients, seul.coefficients)
    assert est.iterative.coefficients_lms is None                      # pas d'étape (A) : on part de RANSAC
    assert est.iterative.n_iterations >= 1


def test_ransac_iterative_is_at_least_as_good_as_ransac():
    vrai, x, v, sigmas, _, rng = simuler(0.3)
    est = RansacIterative(LONGUEUR, D, rng=rng).fit(x, v, sigmas)
    assert rmse(vrai, est) < TOL_RMSE
    assert rmse(vrai, est) <= rmse(vrai, est.ransac) + 0.05


def test_iterative_start_must_have_the_right_size():
    _, x, v, sigmas, _, _ = simuler(0.0)
    with pytest.raises(ValueError):
        IterativeRejection(LONGUEUR, D).fit(x, v, sigmas, start=np.zeros(D))


def test_auto_robust_with_three_methods_runs_ransac_once():
    _, x, v, sigmas, _, rng = simuler(0.3)
    est = AutoRobust(LONGUEUR, D, rng=rng, methods=("iteratif", "ransac", "ransac_iteratif")).fit(x, v, sigmas)
    assert set(est.tube_counts) == {"iteratif", "ransac", "ransac_iteratif"}
    assert est.ransac_iterative.ransac is est.ransac
    assert est.tube_counts[est.choice] == max(est.tube_counts.values())
    with pytest.raises(ValueError):
        AutoRobust(LONGUEUR, D, methods=("ransac",))                     # au moins 2 méthodes
    with pytest.raises(ValueError):
        AutoRobust(LONGUEUR, D, methods=("ransac", "inconnue"))
