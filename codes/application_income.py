"""
Application : Adult Income (US Census, 1994)
Estimation Logit / Probit + interprétation des résultats.

Source: UCI ML Repository
https://archive.ics.uci.edu/dataset/2/adult
"""

import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

# ── 1. Téléchargement et préparation des données ─────────────────────────

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
CSV_PATH = os.path.join(DATA_DIR, "adult.data")

if not os.path.exists(CSV_PATH):
    import urllib.request
    urls = [
        "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data",
        "https://raw.githubusercontent.com/jbrownlee/Datasets/master/adult-all.csv",
        "https://people.sc.fsu.edu/~jburkardt/datasets/census_income/adult.data",
    ]
    for url in urls:
        try:
            print(f"Téléchargement depuis {url}...")
            urllib.request.urlretrieve(url, CSV_PATH)
            break
        except Exception as e:
            print(f"  Échec : {e}")
    else:
        raise RuntimeError("Impossible de télécharger les données.")

col_names = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country",
    "income",
]

df = pd.read_csv(CSV_PATH, header=None, names=col_names,
                  skipinitialspace=True, na_values="?")
df = df.dropna()

# Variable expliquée
df["HIGH_INCOME"] = (df["income"] == ">50K").astype(int)

# Variables explicatives
df["FEMALE"] = (df["sex"] == "Female").astype(int)
df["MARRIED"] = df["marital_status"].isin(
    ["Married-civ-spouse", "Married-AF-spouse"]).astype(int)
df["WHITE"] = (df["race"] == "White").astype(int)
df["BACHELOR"] = (df["education_num"] >= 13).astype(int)  # Bachelor+
df["HIGH_SCHOOL"] = ((df["education_num"] >= 9) &
                      (df["education_num"] <= 12)).astype(int)

# ── 2. Variables du modèle ───────────────────────────────────────────────

y = df["HIGH_INCOME"]
X_vars = ["age", "FEMALE", "MARRIED", "WHITE", "BACHELOR",
          "HIGH_SCHOOL", "hours_per_week"]
X = sm.add_constant(df[X_vars])

print(f"N = {len(y)}, taux revenu élevé = {y.mean():.3f}")
print(f"\nStatistiques descriptives :")
print(df[X_vars + ["HIGH_INCOME"]].describe().round(2))

# ── 3. Estimation Logit et Probit ────────────────────────────────────────

logit = sm.Logit(y, X).fit(disp=0)
probit = sm.Probit(y, X).fit(disp=0)

print("\n" + "=" * 70)
print("RÉSULTATS LOGIT")
print("=" * 70)
print(logit.summary())

print("\n" + "=" * 70)
print("RÉSULTATS PROBIT")
print("=" * 70)
print(probit.summary())

# ── 4. Tableau comparatif pour LaTeX ─────────────────────────────────────

def significance(pval):
    if pval < 0.001:
        return "***"
    elif pval < 0.01:
        return "**"
    elif pval < 0.05:
        return "*"
    else:
        return ""

def effet_incremental(res, X, var, autres=(), at="overall"):
    """Effet incrémental de la variable binaire `var` (passage de 0 à 1).

    Les indicatrices `autres` de la même variable catégorielle sont mises à 0
    dans les deux situations : on compare la modalité `var` à la catégorie de
    référence, et non à un individu fictif qui aurait une fraction de diplôme.
    at="overall" : moyenne des effets individuels ; at="mean" : au point moyen.
    Renvoie (p1, p0, delta, écart-type par la méthode delta).
    """
    Z = X.mean().to_frame().T if at == "mean" else X.copy()
    Z1, Z0 = Z.copy(), Z.copy()
    Z1[var], Z0[var] = 1, 0
    for a in autres:
        Z1[a], Z0[a] = 0, 0
    b = res.params.values
    m1, m0 = Z1.values @ b, Z0.values @ b
    p1, p0 = res.model.cdf(m1), res.model.cdf(m0)
    grad = (res.model.pdf(m1)[:, None] * Z1.values
            - res.model.pdf(m0)[:, None] * Z0.values).mean(axis=0)
    se = np.sqrt(grad @ res.cov_params().values @ grad)
    return p1.mean(), p0.mean(), (p1 - p0).mean(), se


var_labels = {
    "const": "Constante",
    "age": "Âge",
    "FEMALE": "Femme",
    "MARRIED": "Marié(e)",
    "WHITE": "Blanc",
    "BACHELOR": "Diplôme $\\geq$ Bachelor",
    "HIGH_SCHOOL": "High school / College",
    "hours_per_week": "Heures / semaine",
}

print("\n\n% ── Tableau LaTeX : Logit vs Probit ──")
for var in X.columns:
    label = var_labels.get(var, var)
    lc = logit.params[var]
    ls = logit.bse[var]
    lsig = significance(logit.pvalues[var])
    pc = probit.params[var]
    ps = probit.bse[var]
    psig = significance(probit.pvalues[var])
    print(f"    {label} & ${lc:+.4f}${lsig} & $({ls:.4f})$ & ${pc:+.4f}${psig} & $({ps:.4f})$ \\\\")
print(f"    Log-vraisemblance & \\multicolumn{{2}}{{c}}{{${logit.llf:.1f}$}} & \\multicolumn{{2}}{{c}}{{${probit.llf:.1f}$}} \\\\")
print(f"    AIC & \\multicolumn{{2}}{{c}}{{${logit.aic:.1f}$}} & \\multicolumn{{2}}{{c}}{{${probit.aic:.1f}$}} \\\\")
print(f"    $N$ & \\multicolumn{{2}}{{c}}{{${len(y)}$}} & \\multicolumn{{2}}{{c}}{{${len(y)}$}} \\\\")

# ── 5. Conversion Logit → Probit ─────────────────────────────────────────

ratio = np.sqrt(3) / np.pi
print("\n\n% ── Vérification conversion ──")
print(f"% Facteur théorique : sqrt(3)/pi = {ratio:.4f}")
for var in X.columns:
    if var == "const":
        continue
    converted = logit.params[var] * ratio
    actual = probit.params[var]
    print(f"% {var:20s}: Logit*0.55 = {converted:+.4f}, Probit = {actual:+.4f}")

# ── 6. Odds ratios (Logit) ──────────────────────────────────────────────

print("\n\n% ── Odds ratios (Logit) ──")
for var in X_vars:
    label = var_labels.get(var, var)
    coef = logit.params[var]
    odds = np.exp(coef)
    pct = (odds - 1) * 100
    print(f"    {label} & ${coef:+.4f}$ & ${odds:.4f}$ & ${pct:+.1f}$\\% \\\\")

# ── 7. Effets marginaux au point moyen ───────────────────────────────────

mfx_logit = logit.get_margeff(at="mean")
mfx_probit = probit.get_margeff(at="mean")

print("\n\n% ── Effets marginaux au point moyen ──")
for i, var in enumerate(X_vars):
    label = var_labels.get(var, var)
    ml = mfx_logit.margeff[i]
    mp = mfx_probit.margeff[i]
    sl = significance(mfx_logit.pvalues[i])
    sp = significance(mfx_probit.pvalues[i])
    print(f"    {label} & ${ml:+.4f}${sl} & ${mp:+.4f}${sp} \\\\")

# ── 8. Effets incrémentaux (variables binaires) ─────────────────────────

print("\n\n% ── Effets incrémentaux (Logit) ──")
binary_vars = ["FEMALE", "MARRIED", "WHITE", "BACHELOR", "HIGH_SCHOOL"]
X_mean = X.mean()

EDUC = ['BACHELOR', 'HIGH_SCHOOL']  # indicatrices d'une même variable catégorielle
for var in binary_vars:
    autres = [a for a in EDUC if a != var] if var in EDUC else []
    p1, p0, delta, _ = effet_incremental(logit, X, var, autres, at="mean")
    label = var_labels.get(var, var)
    print(f"% {label:35s}: P(Y=1|X=1) = {p1:.4f}, P(Y=1|X=0) = {p0:.4f}, Delta = {delta:+.4f}")

# ── 9. Effet interdécile (variables quantitatives) ──────────────────────

print("\n\n% ── Effets interdéciles (Logit) ──")
quant_vars = ["age", "hours_per_week"]
for var in quant_vars:
    d1 = df[var].quantile(0.1)
    d9 = df[var].quantile(0.9)
    X_d1 = X_mean.copy()
    X_d9 = X_mean.copy()
    X_d1[var] = d1
    X_d9[var] = d9
    p_d1 = logit.predict(X_d1.to_frame().T).values[0]
    p_d9 = logit.predict(X_d9.to_frame().T).values[0]
    delta = p_d9 - p_d1
    label = var_labels.get(var, var)
    print(f"% {label:35s}: D1={d1:.0f}, D9={d9:.0f}, P(D1)={p_d1:.4f}, P(D9)={p_d9:.4f}, Delta={delta:+.4f}")

# ── 10. Stats descriptives pour les slides ──────────────────────────────

print("\n\n% ── Stats descriptives ──")
print("% Variables binaires :")
for v in binary_vars:
    r0 = df.loc[df[v] == 0, "HIGH_INCOME"].mean()
    r1 = df.loc[df[v] == 1, "HIGH_INCOME"].mean()
    print(f"% {v:20s}: prop={df[v].mean():.3f}, taux(0)={r0:.3f}, taux(1)={r1:.3f}")

print("% Variables quantitatives :")
for v in quant_vars:
    print(f"% {v:20s}: mean={df[v].mean():.1f}, std={df[v].std():.1f}, "
          f"min={df[v].min():.0f}, max={df[v].max():.0f}, med={df[v].median():.0f}")

print("\n% Taux revenu élevé par tranche d'âge :")
bins = [17, 25, 35, 45, 55, 65, 100]
labels = ["17-24", "25-34", "35-44", "45-54", "55-64", "65+"]
df["AGE_BIN"] = pd.cut(df["age"], bins=bins, labels=labels, right=False)
print(df.groupby("AGE_BIN", observed=False)["HIGH_INCOME"].agg(["mean", "count"]))

# ── 10. Test LR de nullité des pentes et pseudo-R² de McFadden ──────────

print("\n\n% ── Test LR et pseudo-R² ──")
ybar = y.mean()
ll0 = len(y) * (ybar * np.log(ybar) + (1 - ybar) * np.log(1 - ybar))
for name, res in [("Logit", logit), ("Probit", probit)]:
    lr = 2 * (res.llf - ll0)
    print(f"% {name:6s}: ll = {res.llf:.2f}, ll0 = {ll0:.2f} (statsmodels : {res.llnull:.2f}), "
          f"LR = {lr:.1f} (ddl = {int(res.df_model)}, p = {res.llr_pvalue:.3g}), "
          f"pseudo-R2 = {1 - res.llf / ll0:.4f} (statsmodels : {res.prsquared:.4f})")

# ── 11. Effets marginaux moyens et effets au point moyen ────────────────

print("\n\n% ── Effets marginaux : moyenne des effets individuels / au point moyen ──")
ame_logit = logit.get_margeff(at="overall", dummy=True)
ame_probit = probit.get_margeff(at="overall", dummy=True)
mem_logit = logit.get_margeff(at="mean", dummy=True)
mem_probit = probit.get_margeff(at="mean", dummy=True)
for i, var in enumerate(X_vars):
    print(f"% {var:15s}: Logit EMM = {ame_logit.margeff[i]:+.4f} (é.t. {ame_logit.margeff_se[i]:.4f}), "
          f"au point moyen = {mem_logit.margeff[i]:+.4f} | Probit EMM = {ame_probit.margeff[i]:+.4f}, "
          f"au point moyen = {mem_probit.margeff[i]:+.4f}")

print("\n% Diplômes : comparaison avec la catégorie de référence (autre indicatrice à 0)")
for var in EDUC:
    autres = [a for a in EDUC if a != var]
    for name, res in [("Logit", logit), ("Probit", probit)]:
        _, _, d_mean, s_mean = effet_incremental(res, X, var, autres, at="mean")
        _, _, d_all, s_all = effet_incremental(res, X, var, autres, at="overall")
        print(f"% {var:15s} {name:6s}: EMM = {d_all:+.4f} (é.t. {s_all:.4f}, "
              f"{significance(2 * norm.sf(abs(d_all / s_all)))}), "
              f"au point moyen = {d_mean:+.4f} (é.t. {s_mean:.4f}, "
              f"{significance(2 * norm.sf(abs(d_mean / s_mean)))})")

# ── 12. Élasticités au point moyen (variables continues) ────────────────

print("\n\n% ── Élasticités au point moyen ──")
el_logit = logit.get_margeff(at="mean", method="eyex")
el_probit = probit.get_margeff(at="mean", method="eyex")
for i, var in enumerate(X_vars):
    if var in quant_vars:
        print(f"% {var:15s}: Logit = {el_logit.margeff[i]:+.4f}{significance(el_logit.pvalues[i])}, "
              f"Probit = {el_probit.margeff[i]:+.4f}{significance(el_probit.pvalues[i])}")

# ── Distribution des heures travaillées (diapositive descriptive) ───────

classes_h = pd.cut(df["hours_per_week"], [0, 10, 20, 30, 39, 40, 45, 50, 60, 99],
                   labels=["1-10", "11-20", "21-30", "31-39", "40", "41-45",
                           "46-50", "51-60", "61-99"])
print("\n% Heures par semaine (%) :",
      (classes_h.value_counts(normalize=True, sort=False) * 100).round(1).to_dict())
