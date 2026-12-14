"""
couleurs.py - Une couleur par méthode, LA MEME dans tous les mains
==================================================================

    from vitesse.couleurs import COULEURS
    ax.plot(x, y, color=COULEURS["ransac"])

Pour changer la couleur d'une méthode partout, il suffit de la changer ici.
Couleurs possibles : la palette "tab:" (tab:blue, tab:orange, tab:green, tab:red, tab:purple, tab:brown, tab:pink,
tab:gray, tab:olive, tab:cyan : il n'y a PAS de "tab:black"), ou un nom simple ("black", "green", ...), ou "#rrggbb".
Une couleur invalide est signalée dès l'import, avec son nom.
"""
from matplotlib.colors import is_color_like

COULEURS = {
    # --- références ---
    "vraie": "black",                 # vraie vitesse v(x), vraies valeurs c_n
    "bcr": "black",                   # borne de Cramér-Rao (en pointillés)
    # --- données ---
    "normales": "tab:gray",           # voitures normales
    "aberrantes": "tab:red",          # voitures aberrantes
    # --- moindres carrés (TP2) : aussi l'estimateur « LMS » des mains 10 à 13 ---
    "sigma_constant": "tab:blue",    # sigma commun (non pondéré)
    "sigma_variable": "tab:cyan",   # sigma_i connus (pondéré 1/sigma_i²)
    # --- estimateurs robustes (TP6, robust.py) ---
    "iteratif_1": "tab:olive",        # détection itérative, une seule itération
    "iteratif": "tab:orange",          # détection itérative après convergence
    "ransac_sans_C": "tab:pink",      # RANSAC sans l'étape (C)
    "ransac": "tab:purple",           # RANSAC avec l'étape (C)
    "ransac_iteratif": "tab:brown",    # RANSAC pour initialiser la détection itérative
    "auto": "green",                  # sélection automatique (plus grand tube)
}

# Vérification à l'import : une faute de frappe donne un message clair ici, plutôt qu'une erreur au milieu d'un tracé
_invalides = {nom: c for nom, c in COULEURS.items() if not is_color_like(c)}
if _invalides:
    raise ValueError(f"couleurs.py : couleur(s) inconnue(s) de matplotlib : {_invalides}")
