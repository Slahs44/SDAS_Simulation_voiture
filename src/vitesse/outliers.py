"""
outliers.py - Les valeurs aberrantes (pour tester la ROBUSTESSE des estimateurs)
================================================================================

Modèle de contamination « fond uniforme » : chaque voiture i est, indépendamment des autres,
  - NORMALE avec la probabilité 1 - epsilon :   v_i = P(x_i) + b_i       (vraie vitesse + bruit capteur, comme avant)
  - ABERRANTE avec la probabilité epsilon :     v_i ~ U(0 ; 1,5 · v_max)  (n'importe quelle vitesse, sans lien avec la courbe)

v_max est la limite de vitesse du tronçon (V_LIMITE) : avec 90 km/h, une voiture aberrante a une vitesse
entre 0 (arrêtée) et 135 km/h (gros excès). Le seul paramètre à choisir est epsilon.

Pourquoi ce modèle : une seule loi couvre à la fois les arrêts et les excès, sa densité est constante
(h(v) = 1 / (1,5 · v_max)), et comme les valeurs aberrantes sont dispersées (elles ne forment pas une autre
courbe), on peut tester des proportions epsilon très élevées.

L'INTERRUPTEUR : epsilon = 0 (rate=0.0, valeur par défaut) ne tire AUCUN nombre aléatoire et renvoie exactement
P(x) + bruit : la simulation est alors identique, au bit près, à celle sans valeurs aberrantes.
Quand epsilon > 0, les tirages des valeurs aberrantes se font APRÈS ceux du bruit : avec la même graine, les
positions, les sigma_i et le bruit restent les mêmes, seuls les points devenus aberrants changent.
"""
import numpy as np

FACTEUR_MAX = 1.5            # une voiture aberrante roule entre 0 et FACTEUR_MAX · v_max


class Outliers:
    """Un générateur de valeurs aberrantes.

    Exemple d'utilisation :
        rng = np.random.default_rng(42)
        aberrants = Outliers(rate=0.2, v_max=90.0, rng=rng)       # 20 % de voitures aberrantes, entre 0 et 135 km/h
        v = simulate_speeds(poly, bruit, x, outliers=aberrants)
        aberrants.last_mask                                       # True pour les points aberrants
    """

    def __init__(self, rate=0.0, v_max=90.0, rng=None):
        """rate  : epsilon, proportion de voitures aberrantes (0 = aucune, simulation inchangée).
        v_max : limite de vitesse du tronçon [km/h] ; une voiture aberrante roule entre 0 et 1,5 · v_max.
        rng   : le générateur aléatoire du programme (le MÊME que pour les positions et le bruit)."""
        if not 0.0 <= rate <= 1.0:
            raise ValueError("rate (epsilon) doit être entre 0 et 1")
        if v_max <= 0:
            raise ValueError("v_max doit être > 0")
        self.rate = float(rate)
        self.v_max = float(v_max)
        self.rng = rng if rng is not None else np.random.default_rng()
        self.last_mask = None          # rempli à chaque appel de apply() : True si la voiture est aberrante

    def apply(self, true_speed, noise_values):
        """Renvoie les vitesses mesurées v_i, avec une proportion epsilon de voitures aberrantes.

        true_speed   : la vraie vitesse P(x_i) de chaque point [km/h]
        noise_values : le bruit b_i déjà tiré pour chaque point [km/h]"""
        true_speed = np.asarray(true_speed, dtype=float)
        noise_values = np.asarray(noise_values, dtype=float)
        n = len(true_speed)
        v = true_speed + noise_values                     # les mesures « propres » : P(x_i) + b_i

        self.last_mask = np.zeros(n, dtype=bool)
        if self.rate == 0.0:
            return v                                      # interrupteur : AUCUN tirage, données inchangées

        # 2 tirages par voiture (même si elle n'est pas aberrante : plus simple)
        aberrant = self.rng.random(n) < self.rate                          # A_i ~ Bernoulli(epsilon)
        v_aberrante = self.rng.uniform(0.0, FACTEUR_MAX * self.v_max, n)   # U_i ~ U(0 ; 1,5 · v_max)

        self.last_mask = aberrant
        return np.where(aberrant, v_aberrante, v)
