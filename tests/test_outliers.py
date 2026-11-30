"""Tests des valeurs aberrantes (outliers.py). Lancer avec :  pytest tests/test_outliers.py -v"""
import numpy as np
import pytest

from vitesse import Noise, Outliers, SpeedPolynomial, create_rng, generate_positions, simulate_speeds
from vitesse.outliers import FACTEUR_MAX

# ----------------------------------------------------------------------
# 1. PARAMETRES
# ----------------------------------------------------------------------
LONGUEUR = 2000.0                    # longueur du tronçon [m]
V0, VL = 70.0, 80.0                  # vitesses de début et de fin [km/h]
D, COEFS_LIBRES = 2, [-58.0]         # degré et coefficients libres du polynôme
V_LIMITE = 90.0                      # limite de vitesse du tronçon [km/h] (= v_max des valeurs aberrantes)
ALPHA1, ALPHA2 = 2.0, 8.0            # plage des sigma_i [km/h]
N_POINTS = 200_000                   # beaucoup de voitures -> proportions précises
GRAINE = 0                           # graine aléatoire
EPSILON = 0.2                        # proportion de voitures aberrantes testée


def simuler(epsilon, n=1000, graine=GRAINE):
    """Simule n voitures avec une proportion epsilon d'aberrantes ; renvoie (v, aberrants)."""
    rng, _ = create_rng(graine)
    poly = SpeedPolynomial(LONGUEUR, V0, VL, D, COEFS_LIBRES)
    x = generate_positions(n, LONGUEUR, rng)
    bruit = Noise("normale", rng=rng, sigma_range=(ALPHA1, ALPHA2))
    aberrants = Outliers(epsilon, V_LIMITE, rng)
    return simulate_speeds(poly, bruit, x, outliers=aberrants), aberrants


def simuler_sans_aberrants(n=1000, graine=GRAINE):
    """La simulation actuelle, sans aucune valeur aberrante (comme main_03 / main_04) ; renvoie (v, rng)."""
    rng, _ = create_rng(graine)
    poly = SpeedPolynomial(LONGUEUR, V0, VL, D, COEFS_LIBRES)
    x = generate_positions(n, LONGUEUR, rng)
    return simulate_speeds(poly, Noise("normale", rng=rng, sigma_range=(ALPHA1, ALPHA2)), x), rng


# --------------------- l'interrupteur epsilon = 0 ---------------------
def test_epsilon_zero_gives_exactly_the_current_simulation():
    v_actuel, rng_actuel = simuler_sans_aberrants()
    rng, _ = create_rng(GRAINE)
    poly = SpeedPolynomial(LONGUEUR, V0, VL, D, COEFS_LIBRES)
    x = generate_positions(1000, LONGUEUR, rng)
    aberrants = Outliers(0.0, V_LIMITE, rng)
    v = simulate_speeds(poly, Noise("normale", rng=rng, sigma_range=(ALPHA1, ALPHA2)), x, outliers=aberrants)
    np.testing.assert_array_equal(v, v_actuel)                   # identique au bit près
    assert not aberrants.last_mask.any()
    assert rng.random() == rng_actuel.random()                   # aucun nombre aléatoire consommé en plus


def test_without_outliers_argument_nothing_changes():
    v_actuel, _ = simuler_sans_aberrants()
    rng, _ = create_rng(GRAINE)
    poly = SpeedPolynomial(LONGUEUR, V0, VL, D, COEFS_LIBRES)
    x = generate_positions(1000, LONGUEUR, rng)
    v = simulate_speeds(poly, Noise("normale", rng=rng, sigma_range=(ALPHA1, ALPHA2)), x, outliers=None)
    np.testing.assert_array_equal(v, v_actuel)


def test_with_epsilon_only_the_outliers_change():
    # même graine : positions, sigma_i et bruit identiques ; seuls les points aberrants diffèrent
    v_actuel, _ = simuler_sans_aberrants()
    v, aberrants = simuler(EPSILON)
    np.testing.assert_array_equal(v[~aberrants.last_mask], v_actuel[~aberrants.last_mask])
    assert np.all(v[aberrants.last_mask] != v_actuel[aberrants.last_mask])


# --------------------- la loi des valeurs aberrantes ---------------------
def test_proportion_of_outliers_is_epsilon():
    _, aberrants = simuler(EPSILON, n=N_POINTS)
    assert aberrants.last_mask.mean() == pytest.approx(EPSILON, abs=0.003)


def test_outliers_are_uniform_between_0_and_1_5_v_max():
    v, aberrants = simuler(EPSILON, n=N_POINTS)
    u = v[aberrants.last_mask]
    borne = FACTEUR_MAX * V_LIMITE
    assert u.min() >= 0.0 and u.max() <= borne
    assert u.mean() == pytest.approx(borne / 2, rel=0.01)                  # moyenne d'une uniforme : milieu
    assert u.std() == pytest.approx(borne / np.sqrt(12), rel=0.01)         # écart-type d'une uniforme : largeur / √12


def test_epsilon_one_makes_every_car_an_outlier():
    v, aberrants = simuler(1.0)
    assert aberrants.last_mask.all()
    assert v.min() >= 0.0 and v.max() <= FACTEUR_MAX * V_LIMITE


def test_same_seed_gives_same_outliers():
    v1, a1 = simuler(EPSILON, graine=7)
    v2, a2 = simuler(EPSILON, graine=7)
    np.testing.assert_array_equal(v1, v2)
    np.testing.assert_array_equal(a1.last_mask, a2.last_mask)


# --------------------- les erreurs ---------------------
@pytest.mark.parametrize("arguments", [dict(rate=-0.1), dict(rate=1.5), dict(v_max=0.0), dict(v_max=-90.0)])
def test_bad_parameters_are_rejected(arguments):
    with pytest.raises(ValueError):
        Outliers(**arguments)
