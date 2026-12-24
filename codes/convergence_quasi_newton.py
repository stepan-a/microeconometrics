"""Vitesses de convergence : gradient, BFGS et Newton-Raphson (chapitre 4).

On maximise l(theta) = 4 ln(theta) - theta + 1,5, dont le maximum est en
theta = 4 (la fonction des figures du chapitre). Départ : theta_0 = 1,5.

- Gradient à pas fixe : W = 2 (convergence linéaire, facteur 1 - 2/4 = 1/2).
- BFGS : W_0 = 2 (premier pas de gradient), puis mise à jour par la condition
  de la sécante W_{p+1} = delta_p / y_p. En dimension 1, la formule BFGS se
  réduit à cette condition (méthode de la sécante).
- Newton-Raphson : W = -1/H(theta) = theta^2 / 4.

Le script affiche l'erreur |theta_p - 4| à chaque itération.
"""

THETA_HAT = 4.0
THETA_0 = 1.5
N_ITER = 7


def score(theta):
    return 4.0 / theta - 1.0


def hessian(theta):
    return -4.0 / theta**2


def gradient(theta0, n):
    path = [theta0]
    for _ in range(n):
        path.append(path[-1] + 2.0 * score(path[-1]))
    return path


def bfgs(theta0, n):
    path = [theta0]
    w = 2.0
    for _ in range(n):
        theta = path[-1]
        new = theta + w * score(theta)
        delta = new - theta
        y = score(theta) - score(new)  # y = -(s_{p+1} - s_p), proche de -H delta
        if y * delta > 0:  # condition de courbure
            w = delta / y
        path.append(new)
    return path


def newton(theta0, n):
    path = [theta0]
    for _ in range(n):
        theta = path[-1]
        path.append(theta - score(theta) / hessian(theta))
    return path


paths = {
    "Gradient": gradient(THETA_0, N_ITER),
    "BFGS": bfgs(THETA_0, N_ITER),
    "Newton-Raphson": newton(THETA_0, N_ITER),
}

print("p   " + "".join(f"{k:>16}" for k in paths))
for p in range(N_ITER + 1):
    errs = [abs(paths[k][p] - THETA_HAT) for k in paths]
    print(f"{p:<4}" + "".join(f"{e:16.2e}" for e in errs))
