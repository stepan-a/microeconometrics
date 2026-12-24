"""
Application: Default of Credit Card Clients (Taiwan, 2005)
Estimation Logit / Probit + interprétation des résultats.

Source: UCI ML Repository
https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
"""

import os
import zipfile
import urllib.request
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

# ── 1. Téléchargement et préparation des données ─────────────────────────

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
ZIP_PATH = os.path.join(DATA_DIR, "credit_default.zip")
XLS_PATH = os.path.join(DATA_DIR, "default of credit card clients.xls")

if not os.path.exists(XLS_PATH):
    url = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
    print("Téléchargement des données...")
    urllib.request.urlretrieve(url, ZIP_PATH)
    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        z.extractall(DATA_DIR)
    os.remove(ZIP_PATH)

df = pd.read_excel(XLS_PATH, header=1)
df.columns = df.columns.str.strip()

# Renommage pour lisibilité
df = df.rename(columns={
    "LIMIT_BAL": "LIMIT",
    "PAY_0": "PAY_SEPT",
    "default payment next month": "DEFAULT",
})

# Variables binaires
df["FEMALE"] = (df["SEX"] == 2).astype(int)
df["MARRIED"] = (df["MARRIAGE"] == 1).astype(int)
df["UNIVERSITY"] = (df["EDUCATION"] == 2).astype(int)
df["GRADUATE"] = (df["EDUCATION"] == 1).astype(int)
# Retard de paiement en septembre (>=1 mois de retard)
df["LATE_SEPT"] = (df["PAY_SEPT"] >= 1).astype(int)
# Limite de crédit en milliers de NT$
df["LIMIT_K"] = df["LIMIT"] / 1000

# ── 2. Variables du modèle ───────────────────────────────────────────────

y = df["DEFAULT"]
X_vars = ["LIMIT_K", "FEMALE", "MARRIED", "GRADUATE", "UNIVERSITY",
          "AGE", "LATE_SEPT"]
X = sm.add_constant(df[X_vars])

print(f"\nN = {len(y)}, taux de défaut = {y.mean():.3f}")
print(f"\nStatistiques descriptives :")
print(df[X_vars + ["DEFAULT"]].describe().round(2))

# Chiffres des diapositives descriptives
print(f"\n% Défauts : {int(y.sum())} sur {len(y)} ({y.mean():.1%})")
print("% Variables binaires : proportion et taux de défaut")
df["MALE"] = 1 - df["FEMALE"]
for v in ["FEMALE", "MALE", "MARRIED", "GRADUATE", "UNIVERSITY", "LATE_SEPT"]:
    print(f"%   {v:<11} prop. {df[v].mean():.1%}, défaut {y[df[v] == 1].mean():.1%}")
print(f"% Défaut sans retard en septembre : {y[df['LATE_SEPT'] == 0].mean():.1%}")
# Classes fermées à gauche : [0, 50[, [50, 100[, ..., [500, +inf[
classes = pd.cut(df["LIMIT_K"], [0, 50, 100, 200, 500, np.inf], right=False)
print("% Taux de défaut par limite de crédit (milliers NT$) :",
      (y.groupby(classes, observed=True).mean() * 100).round(1).to_dict())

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
    "LIMIT_K": "Limite crédit (milliers NT\\$)",
    "FEMALE": "Femme",
    "MARRIED": "Marié(e)",
    "GRADUATE": "Diplôme 3\\textsuperscript{e} cycle",
    "UNIVERSITY": "Diplôme universitaire",
    "AGE": "Âge",
    "LATE_SEPT": "Retard paiement sept.",
}

print("\n\n% ── Tableau LaTeX : Logit vs Probit ──")
print("\\begin{tabular}{lrrrr}")
print("    \\toprule")
print("    & \\multicolumn{2}{c}{\\textbf{Logit}} & \\multicolumn{2}{c}{\\textbf{Probit}} \\\\")
print("    \\cmidrule(lr){2-3} \\cmidrule(lr){4-5}")
print("    \\textbf{Variable} & \\textbf{Coef.} & \\textbf{(é.t.)} & \\textbf{Coef.} & \\textbf{(é.t.)} \\\\")
print("    \\midrule")
for var in X.columns:
    label = var_labels.get(var, var)
    lc = logit.params[var]
    ls = logit.bse[var]
    lsig = significance(logit.pvalues[var])
    pc = probit.params[var]
    ps = probit.bse[var]
    psig = significance(probit.pvalues[var])
    print(f"    {label} & ${lc:+.4f}${lsig} & $({ls:.4f})$ & ${pc:+.4f}${psig} & $({ps:.4f})$ \\\\")
print("    \\midrule")
print(f"    Log-vraisemblance & \\multicolumn{{2}}{{c}}{{${logit.llf:.1f}$}} & \\multicolumn{{2}}{{c}}{{${probit.llf:.1f}$}} \\\\")
print(f"    AIC & \\multicolumn{{2}}{{c}}{{${logit.aic:.1f}$}} & \\multicolumn{{2}}{{c}}{{${probit.aic:.1f}$}} \\\\")
print(f"    $N$ & \\multicolumn{{2}}{{c}}{{${len(y)}$}} & \\multicolumn{{2}}{{c}}{{${len(y)}$}} \\\\")
print("    \\bottomrule")
print("\\end{tabular}")

# ── 5. Conversion Logit → Probit ─────────────────────────────────────────

ratio = np.sqrt(3) / np.pi
print("\n\n% ── Vérification conversion ──")
print(f"% Facteur théorique : sqrt(3)/pi = {ratio:.4f}")
for var in X.columns:
    if var == "const":
        continue
    converted = logit.params[var] * ratio
    actual = probit.params[var]
    print(f"% {var:15s}: Logit*0.55 = {converted:+.4f}, Probit = {actual:+.4f}")

# ── 6. Odds ratios (Logit) ──────────────────────────────────────────────

print("\n\n% ── Odds ratios (Logit) ──")
print("\\begin{tabular}{lrrr}")
print("    \\toprule")
print("    \\textbf{Variable} & $\\hat{\\beta}$ & $\\exp(\\hat{\\beta})$ & \\textbf{Interprétation} \\\\")
print("    \\midrule")
for var in X_vars:
    label = var_labels.get(var, var)
    coef = logit.params[var]
    odds = np.exp(coef)
    pct = (odds - 1) * 100
    print(f"    {label} & ${coef:+.4f}$ & ${odds:.4f}$ & ${pct:+.1f}$\\% \\\\")
print("    \\bottomrule")
print("\\end{tabular}")

# ── 7. Effets marginaux au point moyen ───────────────────────────────────

mfx_logit = logit.get_margeff(at="mean")
mfx_probit = probit.get_margeff(at="mean")

print("\n\n% ── Effets marginaux au point moyen ──")
print("\\begin{tabular}{lrr}")
print("    \\toprule")
print("    \\textbf{Variable} & \\textbf{Logit} & \\textbf{Probit} \\\\")
print("    \\midrule")
for i, var in enumerate(X_vars):
    label = var_labels.get(var, var)
    ml = mfx_logit.margeff[i]
    mp = mfx_probit.margeff[i]
    sl = significance(mfx_logit.pvalues[i])
    sp = significance(mfx_probit.pvalues[i])
    print(f"    {label} & ${ml:+.4f}${sl} & ${mp:+.4f}${sp} \\\\")
print("    \\bottomrule")
print("\\end{tabular}")

# ── 8. Effets incrémentaux (variables binaires) ─────────────────────────

print("\n\n% ── Effets incrémentaux (Logit) ──")
binary_vars = ["FEMALE", "MARRIED", "GRADUATE", "UNIVERSITY", "LATE_SEPT"]
X_mean = X.mean()
m0 = logit.predict(X_mean.to_frame().T).values[0]

EDUC = ['GRADUATE', 'UNIVERSITY']  # indicatrices d'une même variable catégorielle
for var in binary_vars:
    autres = [a for a in EDUC if a != var] if var in EDUC else []
    p1, p0, delta, _ = effet_incremental(logit, X, var, autres, at="mean")
    label = var_labels.get(var, var)
    print(f"% {label:35s}: P(Y=1|X=1) = {p1:.4f}, P(Y=1|X=0) = {p0:.4f}, Delta = {delta:+.4f}")

# ── 9. Effet interdécile (variables quantitatives) ──────────────────────

print("\n\n% ── Effets interdéciles (Logit) ──")
quant_vars = ["LIMIT_K", "AGE"]
for var in quant_vars:
    col = "LIMIT" if var == "LIMIT_K" else var
    d1 = df[col].quantile(0.1)
    d9 = df[col].quantile(0.9)
    if var == "LIMIT_K":
        d1 = d1 / 1000
        d9 = d9 / 1000
    X_d1 = X_mean.copy()
    X_d9 = X_mean.copy()
    X_d1[var] = d1
    X_d9[var] = d9
    p_d1 = logit.predict(X_d1.to_frame().T).values[0]
    p_d9 = logit.predict(X_d9.to_frame().T).values[0]
    delta = p_d9 - p_d1
    label = var_labels.get(var, var)
    print(f"% {label:35s}: D1={d1:.1f}, D9={d9:.1f}, P(D1)={p_d1:.4f}, P(D9)={p_d9:.4f}, Delta={delta:+.4f}")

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
