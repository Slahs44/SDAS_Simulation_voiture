"""Projet SDAS : simulation de la vitesse v(x) d'un véhicule sur un tronçon.

Grâce à ce fichier on peut écrire :  from vitesse import Noise, SpeedPolynomial"""
from vitesse.measurements import create_rng, generate_positions, simulate_speeds
from vitesse.noise import Noise
from vitesse.outliers import Outliers
from vitesse.polynomial import SpeedPolynomial
from vitesse.maximum_likelihood import MaximumLikelihood, log_likelihood
from vitesse.robust import IterativeRejection, Ransac, convolution_welsch, em_mixture, threshold_trimming

__all__ = ["Noise", "Outliers", "SpeedPolynomial", "create_rng", "generate_positions", "simulate_speeds",
           "MaximumLikelihood", "log_likelihood", "IterativeRejection", "Ransac",
           "threshold_trimming", "em_mixture", "convolution_welsch"]
