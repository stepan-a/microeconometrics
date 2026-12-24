"""
Application : durée hebdomadaire du travail en classes (Adult, recensement
américain de 1994). Logit et probit ordonnés, seuils, effets marginaux
moyens par modalité, hypothèse des droites parallèles.

Source : UCI ML Repository, https://archive.ics.uci.edu/dataset/2/adult
"""

import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm, logistic, chi2
from statsmodels.miscmodels.ordinal_model import OrderedModel

# ── 1. Données ───────────────────────────────────────────────────────────

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
CSV_PATH = os.path.join(DATA_DIR, "adult.data")

col_names = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country",
    "income",
]
df = pd.read_csv(CSV_PATH, header=None, names=col_names,
                 skipinitialspace=True, na_values="?").dropna()

# Variable expliquée : durée hebdomadaire du travail en quatre classes
#   1 : temps partiel (moins de 35 h)
#   2 : temps plein (35 à 40 h)
#   3 : semaines longues (41 à 49 h)
#   4 : semaines très longues (50 h ou plus)
df["HOURS"] = pd.cut(df["hours_per_week"], bins=[0, 34, 40, 49, 99],
                     labels=[1, 2, 3, 4]).astype(int)

# Variables explicatives (mêmes définitions qu'au chapitre 5)
df["AGE10"] = df["age"] / 10                 # âge en décennies
df["AGE10SQ"] = df["AGE10"] ** 2
df["FEMALE"] = (df["sex"] == "Female").astype(int)
df["MARRIED"] = df["marital_status"].isin(
    ["Married-civ-spouse", "Married-AF-spouse"]).astype(int)
df["BACHELOR"] = (df["education_num"] >= 13).astype(int)
df["HIGH_SCHOOL"] = df["education_num"].between(9, 12).astype(int)

X_vars = ["AGE10", "AGE10SQ", "FEMALE", "MARRIED", "BACHELOR", "HIGH_SCHOOL"]
DUMMIES = ["FEMALE", "MARRIED", "BACHELOR", "HIGH_SCHOOL"]
y = df["HOURS"]
X = df[X_vars]
N, J, K = len(y), 4, len(X_vars)

print(f"N = {N}")
print("Répartition :", y.value_counts(normalize=True).sort_index().round(3).to_dict())
print("Effectifs :", y.value_counts().sort_index().to_dict())
print("Part des semaines de 40 h exactement :",
      round((df["hours_per_week"] == 40).mean(), 3))
print("Moyennes :", df[["age"] + DUMMIES].mean().round(3).to_dict())
print("Répartition par groupe :")
for v in DUMMIES:
    print(f"  {v}:", df.groupby(v)["HOURS"].apply(
        lambda s: s.value_counts(normalize=True).sort_index().round(3).tolist()).to_dict())
df["AGE_BIN"] = pd.cut(df["age"], [16, 25, 35, 45, 55, 65, 100], right=False)
print(df.groupby("AGE_BIN", observed=False)["HOURS"].apply(
    lambda s: s.value_counts(normalize=True).sort_index().round(3).tolist()))

# ── 2. Estimation ────────────────────────────────────────────────────────

res = {}
for distr in ["logit", "probit"]:
    mod = OrderedModel(y, X, distr=distr)
    res[distr] = mod.fit(method="bfgs", maxiter=5000, disp=0)
    print("\n" + "=" * 70)
    print(f"{distr.upper()} ORDONNÉ (convergence : {res[distr].mle_retvals['converged']})")
    print(res[distr].summary())


def thresholds(r, theta=None):
    """Seuils alpha_1 < ... < alpha_{J-1}. statsmodels estime alpha_1 puis
    les logarithmes des écarts alpha_j - alpha_{j-1}."""
    theta = r.params.values if theta is None else theta
    return r.model.transform_threshold_params(theta)[1:-1]


def delta_se(fun, r, h=1e-6):
    """Écarts types d'une fonction des paramètres par la méthode delta."""
    p = r.params.values
    base = np.atleast_1d(fun(p))
    G = np.zeros((base.size, p.size))
    for k in range(p.size):
        e = np.zeros_like(p)
        e[k] = h
        G[:, k] = (np.atleast_1d(fun(p + e)) - np.atleast_1d(fun(p - e))) / (2 * h)
    return base, np.sqrt(np.diag(G @ r.cov_params().values @ G.T))


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


print("\n% ── Tableau LaTeX : coefficients et seuils ──")
for v in X_vars:
    cells = []
    for d in ["logit", "probit"]:
        r = res[d]
        cells.append(f"${r.params[v]:+.3f}${stars(r.pvalues[v])} & $({r.bse[v]:.3f})$")
    print(f"    {v} & " + " & ".join(cells) + r" \\")
al = {d: delta_se(lambda t, d=d: thresholds(res[d], t), res[d]) for d in res}
for j in range(J - 1):
    cells = [f"${al[d][0][j]:+.3f}$ & $({al[d][1][j]:.3f})$" for d in ["logit", "probit"]]
    print(f"    alpha_{j + 1} & " + " & ".join(cells) + r" \\")
for d in ["logit", "probit"]:
    print(f"% {d}: llf = {res[d].llf:.1f}")

print("\n% Rapport probit / logit (pentes) :",
      (res["probit"].params[X_vars] / res["logit"].params[X_vars]).round(3).to_dict())
print("% Rapport probit / logit (seuils) :",
      (al["probit"][0] / al["logit"][0]).round(3))

# Âge auquel l'indice X beta est maximal : -beta_1 / (2 beta_2)
for d in ["logit", "probit"]:
    b = res[d].params
    print(f"% {d}: âge au maximum de l'indice = {-10 * b['AGE10'] / (2 * b['AGE10SQ']):.1f} ans")

# ── 3. Test LR de nullité des pentes et pseudo-R² ────────────────────────

shares = y.value_counts(normalize=True).sort_index().values
ll0 = N * np.sum(shares * np.log(shares))
for d in ["logit", "probit"]:
    lr = 2 * (res[d].llf - ll0)
    print(f"% {d}: ll0 = {ll0:.1f}, LR = {lr:.1f} (ddl {K}, chi2_0.95 = "
          f"{chi2.ppf(0.95, K):.2f}), pseudo-R2 = {1 - res[d].llf / ll0:.4f}")

# ── 4. Probabilités prédites et effets marginaux moyens ──────────────────

dist = {"logit": logistic, "probit": norm}


def design(age, frame):
    """Matrice des explicatives pour un âge (vecteur) et les autres
    variables de frame."""
    Z = frame[X_vars].values.astype(float).copy()
    Z[:, 0] = age / 10
    Z[:, 1] = (age / 10) ** 2
    return Z


def probas(theta, d, Z):
    alpha = res[d].model.transform_threshold_params(theta)  # -inf, a1..a3, +inf
    F = dist[d].cdf(alpha[None, :] - (Z @ theta[:K])[:, None])
    return F[:, 1:] - F[:, :-1]


def ame(theta, d):
    """Effets marginaux moyens (K-1 lignes, J colonnes) : dérivée par
    rapport à l'âge en années (via AGE10 et AGE10SQ), différence 1 - 0 pour
    les indicatrices."""
    out = []
    age = df["age"].values.astype(float)
    h = 1e-4
    out.append((probas(theta, d, design(age + h, df))
                - probas(theta, d, design(age - h, df))).mean(axis=0) / (2 * h))
    Z = X.values.astype(float)
    for v in DUMMIES:
        k = X_vars.index(v)
        Z1, Z0 = Z.copy(), Z.copy()
        Z1[:, k], Z0[:, k] = 1, 0
        out.append((probas(theta, d, Z1) - probas(theta, d, Z0)).mean(axis=0))
    return np.array(out)


labels = ["age (1 an)"] + DUMMIES
for d in ["logit", "probit"]:
    p = probas(res[d].params.values, d, X.values.astype(float))
    print(f"\n% {d}: probabilités moyennes prédites = {p.mean(axis=0).round(3)}")
    m, s = delta_se(lambda t, d=d: ame(t, d).ravel(), res[d], h=1e-5)
    m, s = m.reshape(K - 1, J), s.reshape(K - 1, J)
    print(f"% ── Effets marginaux moyens ({d}) ──")
    for k, v in enumerate(labels):
        cells = " & ".join(f"${m[k, j]:+.3f}${stars(2 * norm.sf(abs(m[k, j] / s[k, j])))}"
                           for j in range(J))
        print(f"    {v} & {cells} \\\\   % somme = {m[k].sum():+.1e}")

# Probabilités prédites selon l'âge (logit), pour un homme marié titulaire
# d'un bachelor : courbes du graphique
print("\n% ── Probabilités prédites selon l'âge (logit, homme marié, bachelor) ──")
th = res["logit"].params.values
for a in range(20, 76, 5):
    z = np.array([[a / 10, (a / 10) ** 2, 0, 1, 1, 0]])
    print(f"({a},{probas(th, 'logit', z).round(3)})")

# ── 5. Droites parallèles : logits binaires à chaque seuil ──────────────

print("\n% ── Logits binaires 1{y > j} ──")
Xc = sm.add_constant(X)
for j in range(1, J):
    b = sm.Logit((y > j).astype(int), Xc).fit(disp=0)
    print(f"% y > {j}: " + ", ".join(f"{v} = {b.params[v]:+.3f} ({b.bse[v]:.3f})"
                                    for v in X_vars))
print("% Logit ordonné : " + ", ".join(f"{v} = {res['logit'].params[v]:+.3f}"
                                      for v in X_vars))
