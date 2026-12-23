#!/usr/bin/env python3
"""
Simulation de la loi de l'EMV du paramètre de la loi exponentielle.

Pour X_i ~ Exp(lambda) i.i.d., l'EMV est lambda_hat = 1 / mean(X). La
normalité asymptotique donne sqrt(N) (lambda_hat - lambda) -> N(0, lambda^2).
Le script tire R échantillons pour plusieurs tailles N et écrit, pour chaque
N, l'histogramme (en densité) de sqrt(N) (lambda_hat - lambda) dans
cours/chapitre-2-simulation.dat, lu par pgfplots dans le chapitre 2.

Usage : python3 codes/simulation_emv_exponentielle.py
"""

from pathlib import Path

import numpy as np

LAMBDA = 1.0
TAILLES = (10, 50, 500)
REPLICATIONS = 20_000
BORNES = np.arange(-4.0, 6.0 + 1e-9, 0.25)
GRAINE = 20261223

SORTIE = Path(__file__).resolve().parent.parent / "cours" / "chapitre-2-simulation.dat"


def simule(n: int, rng: np.random.Generator) -> np.ndarray:
    """Renvoie R réalisations de sqrt(n) (lambda_hat - lambda)."""
    x = rng.exponential(scale=1.0 / LAMBDA, size=(REPLICATIONS, n))
    lambda_hat = 1.0 / x.mean(axis=1)
    return np.sqrt(n) * (lambda_hat - LAMBDA)


def main() -> None:
    rng = np.random.default_rng(GRAINE)
    colonnes = []
    for n in TAILLES:
        z = simule(n, rng)
        # Densité rapportée au nombre total de tirages : les valeurs hors des
        # bornes (queue droite pour N petit) ne sont pas redistribuées.
        effectifs, _ = np.histogram(z, bins=BORNES)
        colonnes.append(effectifs / (REPLICATIONS * np.diff(BORNES)))
        print(f"N = {n:4d} : moyenne {z.mean():6.3f}, variance {z.var():6.3f}, "
              f"hors bornes {np.mean((z < BORNES[0]) | (z >= BORNES[-1])):.4f}")

    # Format attendu par « ybar interval » : abscisse de gauche de chaque
    # classe, plus une dernière ligne pour la borne droite.
    lignes = ["x " + " ".join(f"n{n}" for n in TAILLES)]
    for k, gauche in enumerate(BORNES[:-1]):
        lignes.append(f"{gauche:.2f} " + " ".join(f"{c[k]:.5f}" for c in colonnes))
    lignes.append(f"{BORNES[-1]:.2f} " + " ".join("0" for _ in TAILLES))
    SORTIE.write_text("\n".join(lignes) + "\n")
    print(f"Écrit : {SORTIE}")


if __name__ == "__main__":
    main()
