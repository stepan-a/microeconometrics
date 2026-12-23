"""
Application : secteur d'emploi (Adult, recensement américain de 1994).
Logit multinomial : coefficients, rapports de risques relatifs, effets
marginaux moyens, tests de regroupement et test de Hausman-McFadden.

Source : UCI ML Repository, https://archive.ics.uci.edu/dataset/2/adult
"""

import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2, norm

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

# Variable expliquée : secteur d'emploi en trois modalités non ordonnées
#   0 : salarié du privé (référence)
#   1 : salarié du public (État fédéral, États, collectivités locales)
#   2 : indépendant (avec ou sans société)
# Les 21 personnes sans rémunération (Without-pay) sont écartées.
df = df[df["workclass"] != "Without-pay"].copy()
df["SECTOR"] = df["workclass"].map({
    "Private": 0,
    "Federal-gov": 1, "State-gov": 1, "Local-gov": 1,
    "Self-emp-not-inc": 2, "Self-emp-inc": 2,
})
NAMES = ["Privé", "Public", "Indépendant"]

df["AGE10"] = df["age"] / 10
df["FEMALE"] = (df["sex"] == "Female").astype(int)
df["MARRIED"] = df["marital_status"].isin(
    ["Married-civ-spouse", "Married-AF-spouse"]).astype(int)
df["WHITE"] = (df["race"] == "White").astype(int)
df["US_BORN"] = (df["native_country"] == "United-States").astype(int)
df["BACHELOR"] = (df["education_num"] >= 13).astype(int)
df["HIGH_SCHOOL"] = df["education_num"].between(9, 12).astype(int)

X_vars = ["AGE10", "FEMALE", "MARRIED", "WHITE", "US_BORN", "BACHELOR",
          "HIGH_SCHOOL"]
y = df["SECTOR"]
X = sm.add_constant(df[X_vars])
N, J, K = len(y), 3, len(X_vars)

print(f"N = {N}")
print("Répartition :", y.value_counts(normalize=True).sort_index().round(3).to_dict())
print("Effectifs :", y.value_counts().sort_index().to_dict())
print("Détail :", df["workclass"].value_counts().to_dict())
print("Moyennes :", df[["age"] + X_vars[1:]].mean().round(3).to_dict())
print("Répartition par groupe :")
for v in X_vars[1:]:
    print(f"  {v}:", df.groupby(v)["SECTOR"].apply(
        lambda s: s.value_counts(normalize=True).sort_index().round(3).tolist()).to_dict())
print("  âge moyen par secteur :", df.groupby("SECTOR")["age"].mean().round(1).to_dict())

# ── 2. Estimation ────────────────────────────────────────────────────────

mnl = sm.MNLogit(y, X).fit(method="newton", disp=0)
print(mnl.summary())


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


print("\n% ── Tableau LaTeX : coefficients (référence : privé) ──")
for v in X.columns:
    cells = []
    for j in range(J - 1):
        b, s, p = mnl.params.iloc[:, j][v], mnl.bse.iloc[:, j][v], mnl.pvalues.iloc[:, j][v]
        cells.append(f"${b:+.3f}${stars(p)} & $({s:.3f})$")
    print(f"    {v} & " + " & ".join(cells) + r" \\")
print(f"% llf = {mnl.llf:.1f}, ll0 = {mnl.llnull:.1f}, LR = {mnl.llr:.1f} "
      f"(ddl {int(mnl.df_model)}, chi2_0.95 = {chi2.ppf(0.95, mnl.df_model):.2f}), "
      f"pseudo-R2 = {mnl.prsquared:.4f}")
shares = y.value_counts(normalize=True).sort_index().values
print(f"% ll0 vérifié : {N * np.sum(shares * np.log(shares)):.1f}")

# ── 3. Rapports de risques relatifs exp(beta_jk) ─────────────────────────

print("\n% ── Rapports de risques relatifs ──")
for v in X_vars:
    rr = [np.exp(mnl.params.iloc[:, j][v]) for j in range(J - 1)]
    print(f"    {v} & " + " & ".join(f"${r:.2f}$" for r in rr) + r" \\")
# Rapport public / indépendant, qui ne dépend pas de la référence
print("% Public contre indépendant :",
      {v: round(float(np.exp(mnl.params.iloc[:, 0][v] - mnl.params.iloc[:, 1][v])), 2)
       for v in X_vars})

# ── 4. Effets marginaux moyens ───────────────────────────────────────────

# statsmodels (get_margeff avec dummy=True) échoue sur ce modèle : calcul
# direct, dérivée pour l'âge (en années), différence 1 - 0 pour les
# indicatrices, écarts types par la méthode delta.
Z = X.values.astype(float)
cols = list(X.columns)


def probas(theta, Z):
    B = np.column_stack([np.zeros(Z.shape[1]), theta.reshape(J - 1, -1).T])
    E = np.exp(Z @ B)
    return E / E.sum(axis=1, keepdims=True)


def ame(theta):
    out = []
    for v in X_vars:
        k = cols.index(v)
        if v == "AGE10":
            B = np.column_stack([np.zeros(Z.shape[1]), theta.reshape(J - 1, -1).T])
            P = probas(theta, Z)
            out.append((P * (B[k][None, :] - (P @ B[k])[:, None])).mean(axis=0) / 10)
        else:
            Z1, Z0 = Z.copy(), Z.copy()
            Z1[:, k], Z0[:, k] = 1, 0
            out.append((probas(theta, Z1) - probas(theta, Z0)).mean(axis=0))
    return np.array(out).ravel()


theta = mnl.params.values.T.ravel()
h = 1e-6
G = np.zeros((K * J, theta.size))
for i in range(theta.size):
    e = np.zeros_like(theta)
    e[i] = h
    G[:, i] = (ame(theta + e) - ame(theta - e)) / (2 * h)
me = ame(theta).reshape(K, J)
se = np.sqrt(np.diag(G @ mnl.cov_params().values @ G.T)).reshape(K, J)
pv = 2 * norm.sf(np.abs(me / se))
print("\n% ── Effets marginaux moyens (une colonne par modalité ; âge : 1 an) ──")
for k, v in enumerate(X_vars):
    cells = " & ".join(f"${me[k, j]:+.3f}${stars(pv[k, j])}" for j in range(J))
    print(f"    {v} & {cells} \\\\   % somme = {me[k].sum():+.1e}")
print("% Probabilités moyennes prédites :", probas(theta, Z).mean(axis=0).round(3))

# ── 5. Tests ─────────────────────────────────────────────────────────────

# Nullité d'une variable dans toutes les équations (Wald, 2 restrictions)
print("\n% ── Wald : nullité d'une variable dans les deux équations ──")
names = list(mnl.params.index)
P = mnl.params.values.T.ravel()          # (équation 1, équation 2)
V = mnl.cov_params().values
for v in X_vars:
    R = np.zeros((2, P.size))
    k = names.index(v)
    R[0, k] = 1
    R[1, len(names) + k] = 1
    w = (R @ P) @ np.linalg.solve(R @ V @ R.T, R @ P)
    print(f"% {v:12s}: W = {w:8.1f}, p = {chi2.sf(w, 2):.3g}")

# Regroupement public / indépendant : pentes égales dans les deux équations
R = np.zeros((K, P.size))
for i, v in enumerate(X_vars):
    k = names.index(v)
    R[i, k] = 1
    R[i, len(names) + k] = -1
w = (R @ P) @ np.linalg.solve(R @ V @ R.T, R @ P)
print(f"% Regroupement public/indépendant : W = {w:.1f} (ddl {K}, "
      f"chi2_0.95 = {chi2.ppf(0.95, K):.2f}), p = {chi2.sf(w, K):.3g}")

# ── 6. Test de Hausman-McFadden (IIA) ────────────────────────────────────

# On retire une modalité, on réestime sur les individus qui ont choisi une
# des modalités restantes, et on compare les coefficients communs.
print("\n% ── Test de Hausman-McFadden ──")
for drop in [1, 2]:
    keep = 3 - drop
    s = y != drop
    restr = sm.Logit((y[s] == keep).astype(int), X[s]).fit(disp=0)
    bR, VR = restr.params[X_vars].values, restr.cov_params().loc[X_vars, X_vars].values
    cpf = mnl.cov_params()
    bF = mnl.params.iloc[:, keep - 1][X_vars].values
    VF = cpf.loc[(str(keep), X_vars), (str(keep), X_vars)].values
    D = VR - VF
    d = bR - bF
    hm = d @ np.linalg.solve(D, d)
    eig = np.linalg.eigvalsh(D)
    print(f"% Sans « {NAMES[drop]} » ({s.sum()} individus) : HM = {hm:.2f} "
          f"(ddl {K}, chi2_0.95 = {chi2.ppf(0.95, K):.2f}), p = {chi2.sf(hm, K):.3g}, "
          f"valeurs propres de V_R - V_F dans [{eig.min():.2e}, {eig.max():.2e}]")
    for v, a, b in zip(X_vars, bR, bF):
        print(f"%     {v:12s}: restreint = {a:+.3f}, complet = {b:+.3f}")
