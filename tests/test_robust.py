"""Tests des méthodes de robustesse (robust.py) : naïve, EM et convolution. Lancer avec :  pytest tests/test_robust.py -v"""
import numpy as np
import pytest

from vitesse import (MaximumLikelihood, Noise, Outliers, SpeedPolynomial, convolution_welsch, create_rng, em_mixture,
                     generate_positions, simulate_speeds, threshold_trimming)
from vitesse.robust import curve_change, robust_scale

# ----------------------------------------------------------------------
# 1. PARAMETRES
# ----------------------------------------------------------------------
LONGUEUR = 1500.0                    # longueur du tronçon [m]
V0, VL = 40.0, 35.0                  # vitesses de début et de fin [km/h]
V_LIMITE = 90.0                      # limite de vitesse [km/h]
D = 4                                # degré du polynôme
ALPHA1, ALPHA2 = 2.0, 8.0            # plage des sigma_i [km/h]
N_POINTS = 1000                      # nombre de voitures
GRAINE = 3                           # graine aléatoire
EPSILON = 0.2                        # proportion de voitures aberrantes
C_SEUIL = 3.0                        # on garde les voitures avec |e_i| < C_SEUIL · s

VRAI = SpeedPolynomial(LONGUEUR, V0, VL, D, None, speed_limit=V_LIMITE)
GRILLE = np.linspace(0, LONGUEUR, 300)


def simuler(epsilon, graine=GRAINE):
    """Renvoie (x, v, sigmas, masque des aberrantes)."""
    rng, _ = create_rng(graine)
    x = generate_positions(N_POINTS, LONGUEUR, rng)
    bruit = Noise("normale", rng=rng, sigma_range=(ALPHA1, ALPHA2))
    aberrants = Outliers(epsilon, V_LIMITE, rng)
    v = simulate_speeds(VRAI, bruit, x, outliers=aberrants)
    return x, v, bruit.last_sigmas, aberrants.last_mask


def rmse(est):
    return np.sqrt(np.mean((est.speed(GRILLE) - VRAI.speed(GRILLE)) ** 2))


# --------------------- les outils ---------------------
def test_robust_scale_is_the_std_for_gaussian_values():
    e = np.random.default_rng(0).normal(0.0, 2.0, 200_000)
    assert robust_scale(e) == pytest.approx(2.0, rel=0.01)


def test_robust_scale_ignores_outliers():
    e = np.random.default_rng(0).normal(0.0, 1.0, 10_000)
    e[:1000] = 1000.0                                          # 10 % de valeurs énormes
    assert robust_scale(e) < 1.2                               # l'écart-type, lui, exploserait


def test_curve_change_is_zero_for_the_same_curve():
    x, v, s, _ = simuler(0.0)
    est = MaximumLikelihood(LONGUEUR, D, "canonique", "sigma_variable").fit(x, v, sigmas=s)
    assert curve_change(est, est, LONGUEUR) == 0.0


# --------------------- la méthode naïve ---------------------
def test_first_loop_is_the_usual_estimate_on_all_cars():
    x, v, s, _ = simuler(EPSILON)
    boucles = threshold_trimming(x, v, s, LONGUEUR, D)
    habituel = MaximumLikelihood(LONGUEUR, D, "canonique", "sigma_variable").fit(x, v, sigmas=s)
    assert boucles[0].kept.all()
    np.testing.assert_allclose(boucles[0].estimator.coefficients, habituel.coefficients)
    assert np.isnan(boucles[0].change)


def test_without_outliers_almost_nothing_is_removed():
    x, v, s, _ = simuler(0.0)
    final = threshold_trimming(x, v, s, LONGUEUR, D)[-1]
    assert final.kept.mean() > 0.99                            # (c = 3 retire ~0,3 % de bonnes voitures)
    assert rmse(final.estimator) < 0.8


def test_with_outliers_the_curve_is_much_better_than_least_squares():
    x, v, s, _ = simuler(EPSILON)
    boucles = threshold_trimming(x, v, s, LONGUEUR, D)
    assert rmse(boucles[-1].estimator) < rmse(boucles[0].estimator) / 3


def test_removed_cars_are_mostly_true_outliers():
    x, v, s, aberrantes = simuler(EPSILON)
    retirees = ~threshold_trimming(x, v, s, LONGUEUR, D)[-1].kept
    assert aberrantes[retirees].mean() > 0.9                   # presque toutes les voitures retirées sont aberrantes
    assert retirees[aberrantes].mean() > 0.6                   # et la plupart des aberrantes sont retirées
    # (pas 100 % : environ 20 % des aberrantes tombent par hasard près de la courbe)


def test_stops_when_kept_cars_do_not_change():
    x, v, s, _ = simuler(EPSILON)
    boucles = threshold_trimming(x, v, s, LONGUEUR, D, c=C_SEUIL, max_loops=50)
    assert len(boucles) < 51                                   # elle s'est arrêtée toute seule
    e = (v - boucles[-1].estimator.speed(x)) / s
    np.testing.assert_array_equal(np.abs(e) < C_SEUIL * robust_scale(e), boucles[-1].kept)


def test_change_is_the_distance_between_successive_curves():
    x, v, s, _ = simuler(EPSILON)
    boucles = threshold_trimming(x, v, s, LONGUEUR, D)
    for avant, apres in zip(boucles, boucles[1:]):
        assert apres.change == pytest.approx(curve_change(apres.estimator, avant.estimator, LONGUEUR))


# --------------------- la méthode EM (pic gaussien + fond uniforme) ---------------------
def test_em_first_iteration_is_the_usual_estimate_on_all_cars():
    x, v, s, _ = simuler(EPSILON)
    iterations = em_mixture(x, v, s, LONGUEUR, D)
    habituel = MaximumLikelihood(LONGUEUR, D, "canonique", "sigma_variable").fit(x, v, sigmas=s)
    np.testing.assert_allclose(iterations[0].estimator.coefficients, habituel.coefficients)
    assert iterations[0].kept.all() and np.isnan(iterations[0].change)


def test_em_without_outliers_finds_epsilon_zero_and_scale_one():
    x, v, s, _ = simuler(0.0)
    final = em_mixture(x, v, s, LONGUEUR, D)[-1]
    assert final.epsilon < 0.01                                  # presque aucune aberrante détectée
    assert final.scale == pytest.approx(1.0, abs=0.05)           # les e_i suivent bien Normale(0, 1)
    assert rmse(final.estimator) < 0.8


@pytest.mark.parametrize("epsilon", [0.2, 0.6])
def test_em_estimates_epsilon_and_recovers_the_curve(epsilon):
    x, v, s, aberrantes = simuler(epsilon)
    final = em_mixture(x, v, s, LONGUEUR, D)[-1]
    assert final.epsilon == pytest.approx(epsilon, abs=0.03)     # la proportion d'aberrantes est retrouvée
    assert final.scale == pytest.approx(1.0, abs=0.1)
    assert rmse(final.estimator) < 1.2


def test_em_beats_the_naive_method_at_high_contamination():
    x, v, s, _ = simuler(0.6)
    naive = threshold_trimming(x, v, s, LONGUEUR, D)[-1]
    em = em_mixture(x, v, s, LONGUEUR, D)[-1]
    assert rmse(em.estimator) < rmse(naive.estimator) / 3


def test_em_tau_are_probabilities_and_kept_means_tau_below_one_half():
    x, v, s, aberrantes = simuler(EPSILON)
    final = em_mixture(x, v, s, LONGUEUR, D)[-1]
    assert final.tau.min() >= 0.0 and final.tau.max() <= 1.0
    np.testing.assert_array_equal(final.kept, final.tau <= 0.5)
    assert final.tau[aberrantes].mean() > final.tau[~aberrantes].mean() + 0.5   # les aberrantes ont un grand tau


def test_em_stops_when_the_curve_stops_moving():
    x, v, s, _ = simuler(EPSILON)
    iterations = em_mixture(x, v, s, LONGUEUR, D, tol=1e-4, max_loops=500)
    assert len(iterations) < 501
    assert iterations[-1].change < 1e-4


# --------------------- la méthode convolution (régression de Welsch) ---------------------
def test_convolution_first_iteration_is_the_usual_estimate_on_all_cars():
    x, v, s, _ = simuler(EPSILON)
    iterations = convolution_welsch(x, v, s, LONGUEUR, D)
    habituel = MaximumLikelihood(LONGUEUR, D, "canonique", "sigma_variable").fit(x, v, sigmas=s)
    np.testing.assert_allclose(iterations[0].estimator.coefficients, habituel.coefficients)
    assert np.isnan(iterations[0].change)


def test_convolution_objective_increases_at_each_iteration():
    # chaque itération rapproche la courbe du pic : la convolution J en 0 ne doit jamais diminuer
    x, v, s, _ = simuler(EPSILON)
    j = [it.objective for it in convolution_welsch(x, v, s, LONGUEUR, D)]
    assert all(b >= a - 1e-12 for a, b in zip(j, j[1:]))
    assert j[-1] > j[0]


def test_convolution_without_outliers_is_as_good_as_least_squares():
    x, v, s, _ = simuler(0.0)
    iterations = convolution_welsch(x, v, s, LONGUEUR, D)
    assert rmse(iterations[-1].estimator) < 1.2 * rmse(iterations[0].estimator) + 0.05   # ~95 % d'efficacité


@pytest.mark.parametrize("epsilon", [0.2, 0.6])
def test_convolution_recovers_the_curve(epsilon):
    x, v, s, _ = simuler(epsilon)
    assert rmse(convolution_welsch(x, v, s, LONGUEUR, D)[-1].estimator) < 1.5


def test_convolution_beats_the_naive_method_at_high_contamination():
    x, v, s, _ = simuler(0.6)
    naive = threshold_trimming(x, v, s, LONGUEUR, D)[-1]
    conv = convolution_welsch(x, v, s, LONGUEUR, D)[-1]
    assert rmse(conv.estimator) < rmse(naive.estimator) / 3


def test_convolution_weights_are_small_for_outliers():
    x, v, s, aberrantes = simuler(EPSILON)
    final = convolution_welsch(x, v, s, LONGUEUR, D)[-1]
    assert final.weights.min() >= 0.0 and final.weights.max() <= 1.0
    assert final.weights[~aberrantes].mean() > 0.8               # les voitures normales comptent
    assert final.weights[aberrantes].mean() < 0.3                # les aberrantes presque pas
    np.testing.assert_array_equal(final.kept, final.weights >= 0.5)
