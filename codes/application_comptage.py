"""
Application : nombre de consultations médicales (expérience RAND sur
l'assurance santé). Poisson, écarts types sandwich, test de surdispersion,
binomiale négative, fréquences prédites.

Les données sont fournies par statsmodels (statsmodels.datasets.randhie),
d'après Deb et Trivedi (2002) et Cameron et Trivedi (2005, ch. 20).
"""

import numpy as np
import statsmodels.api as sm
from scipy.stats import chi2, poisson, nbinom

# ── 1. Données ───────────────────────────────────────────────────────────

df = sm.datasets.randhie.load_pandas().data
y = df["mdvis"]
X_vars = ["lncoins", "idp", "lpi", "fmde", "physlm", "disea",
          "hlthg", "hlthf", "hlthp"]
X = sm.add_constant(df[X_vars])
N = len(y)

print(f"N = {N}")
print(f"Moyenne = {y.mean():.3f}, variance = {y.var():.3f}, "
      f"rapport = {y.var() / y.mean():.2f}, max = {y.max()}")
print("Fréquences observées (0 à 10) :",
      (y.value_counts(normalize=True).sort_index().iloc[:11]).round(3).to_dict())
print(f"Part au-delà de 10 : {(y > 10).mean():.3f}")
print("Moyennes des explicatives :", df[X_vars].mean().round(3).to_dict())
print("Coassurance (en %) :", (np.exp(df["lncoins"]) - 1).round().value_counts().sort_index().to_dict())
p = df["physlm"]
print(f"physlm (indice dans [0, 1]) : zéros {(p == 0).mean():.3f}, uns {(p == 1).mean():.3f}, "
      f"fractionnaires {((p > 0) & (p < 1)).mean():.3f}")
for v in ["idp", "hlthg", "hlthf", "hlthp"]:
    print(f"  {v}: moyenne de mdvis selon {v} :", df.groupby(v)["mdvis"].mean().round(2).to_dict())
print("  coassurance nulle / positive :",
      df.groupby(df["lncoins"] > 0)["mdvis"].agg(["mean", "var"]).round(2).to_dict())


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


# ── 2. Poisson : écarts types classiques et sandwich ─────────────────────

pois = sm.Poisson(y, X).fit(disp=0)
pois_rob = sm.Poisson(y, X).fit(disp=0, cov_type="HC0")
print(pois.summary())

# ── 3. Test de surdispersion (Cameron et Trivedi, 1990) ──────────────────
# Le test ne porte que sur la variance, sans hypothèse sur la loi.
# Régression sans constante de ((y - lambda)^2 - y) / lambda sur lambda :
# H0 : alpha = 0 (équidispersion) contre Var = lambda + alpha lambda^2 (NB2).
# Régression du même membre de gauche sur une constante :
# H0 : alpha = 0 contre Var = (1 + alpha) lambda (NB1).

lam = pois.predict(X)
aux_y = ((y - lam) ** 2 - y) / lam
aux = sm.OLS(aux_y, lam).fit()
print(f"\n% Test de surdispersion (NB2) : alpha = {aux.params.iloc[0]:.3f}, "
      f"t = {aux.tvalues.iloc[0]:.2f}")
aux1 = sm.OLS(aux_y, np.ones(N)).fit()
print(f"% Test de surdispersion (NB1) : alpha = {aux1.params.iloc[0]:.3f}, "
      f"t = {aux1.tvalues.iloc[0]:.2f}")
# X.shape[1] = K + 1 (K pentes et la constante)
pearson = (((y - lam) ** 2) / lam).sum() / (N - X.shape[1])
print(f"% Pearson / (N - K - 1) = {pearson:.2f}, racine = {np.sqrt(pearson):.2f}")

# ── 4. Binomiale négative (NB2) ──────────────────────────────────────────

nb = sm.NegativeBinomial(y, X, loglike_method="nb2").fit(disp=0, maxiter=200)
print(nb.summary())
alpha = nb.params["alpha"]
lr = 2 * (nb.llf - pois.llf)
print(f"\n% alpha = {alpha:.3f} ({nb.bse['alpha']:.3f}), LR = {lr:.1f} "
      f"(seuil 5 % : chi2_0.90(1) = {chi2.ppf(0.90, 1):.2f}), "
      f"p = {0.5 * chi2.sf(lr, 1):.3g}")
print(f"% llf : Poisson = {pois.llf:.1f}, NB2 = {nb.llf:.1f}")
print(f"% AIC : Poisson = {pois.aic:.1f}, NB2 = {nb.aic:.1f}")

# ── 4 bis. Binomiale négative NB1 : Var = (1 + alpha) lambda ─────────────
# NB1 et NB2 ne sont pas emboîtés : on les compare par l'AIC et le BIC.

nb1 = sm.NegativeBinomial(y, X, loglike_method="nb1").fit(disp=0, maxiter=500)
print(nb1.summary())
print(f"\n% NB1 : alpha = {nb1.params['alpha']:.3f} ({nb1.bse['alpha']:.3f}), "
      f"llf = {nb1.llf:.1f}")
print(f"% AIC : NB1 = {nb1.aic:.1f}, NB2 = {nb.aic:.1f} ; "
      f"BIC : NB1 = {nb1.bic:.1f}, NB2 = {nb.bic:.1f}")
print("\n% ── Tableau LaTeX : NB1 et NB2 ──")
for v in X.columns:
    print(f"    {v} & ${nb1.params[v]:+.3f}${stars(nb1.pvalues[v])} & $({nb1.bse[v]:.3f})$ & "
          f"${nb.params[v]:+.3f}${stars(nb.pvalues[v])} & $({nb.bse[v]:.3f})$ \\\\")

print("\n% ── Tableau LaTeX : Poisson (é.t. classiques et sandwich), NB2 ──")
for v in X.columns:
    print(f"    {v} & ${pois.params[v]:+.3f}$ & $({pois.bse[v]:.3f})$ & "
          f"$({pois_rob.bse[v]:.3f})${stars(pois_rob.pvalues[v])} & "
          f"${nb.params[v]:+.3f}${stars(nb.pvalues[v])} & $({nb.bse[v]:.3f})$ \\\\")
print("% Rapport é.t. sandwich / classique :",
      (pois_rob.bse / pois.bse).round(2).to_dict())

# ── 5. Rapports d'incidence et effets marginaux moyens ──────────────────

print("\n% ── Rapports d'incidence exp(beta) et effets marginaux moyens ──")
me_p = pois_rob.get_margeff(at="overall", dummy=True)
me_n = nb.get_margeff(at="overall", dummy=True)
for k, v in enumerate(X_vars):
    print(f"    {v} & ${np.exp(pois.params[v]):.3f}$ & ${np.exp(nb.params[v]):.3f}$ & "
          f"${me_p.margeff[k]:+.3f}${stars(me_p.pvalues[k])} & "
          f"${me_n.margeff[k]:+.3f}${stars(me_n.pvalues[k])} \\\\")

# physlm est un indice continu dans [0, 1] : get_margeff donne une dérivée.
# Effet discret moyen du passage de physlm = 0 à physlm = 1 :
for d, r in [("Poisson", pois), ("NB2", nb)]:
    X1, X0 = X.copy(), X.copy()
    X1["physlm"], X0["physlm"] = 1.0, 0.0
    print(f"% {d}: effet moyen de physlm 0 -> 1 : "
          f"{(r.predict(X1) - r.predict(X0)).mean():+.3f}")

# Effet de la coassurance (c en points de pourcentage, lncoins = ln(1 + c)) : de 0 % à 25 % puis à 95 %
for d, r in [("Poisson", pois), ("NB2", nb), ("NB1", nb1)]:
    b = r.params["lncoins"]
    print(f"% {d}: 0 -> 25 % : facteur {np.exp(b * np.log(26)):.3f} ; "
          f"0 -> 95 % : facteur {np.exp(b * np.log(96)):.3f}")

# ── 6. Fréquences prédites ───────────────────────────────────────────────

mu_p = pois.predict(X).values
mu_n = nb.predict(X).values
size = 1 / alpha                     # paramètre de la binomiale négative
print("\n% ── Fréquences observées et prédites ──")
print("% k  observé  Poisson  NB2")
rows = []
for k in range(0, 11):
    obs = (y == k).mean()
    pp = poisson.pmf(k, mu_p).mean()
    pn = nbinom.pmf(k, size, size / (size + mu_n)).mean()
    rows.append((k, obs, pp, pn))
    print(f"({k},{obs:.4f}) ({k},{pp:.4f}) ({k},{pn:.4f})")
obs10 = (y > 10).mean()
pp10 = poisson.sf(10, mu_p).mean()
pn10 = nbinom.sf(10, size, size / (size + mu_n)).mean()
print(f"% > 10 : observé {obs10:.4f}, Poisson {pp10:.4f}, NB2 {pn10:.4f}")
print(f"% Zéros : observé {(y == 0).mean():.3f}, Poisson {np.exp(-mu_p).mean():.3f}, "
      f"NB2 {rows[0][3]:.3f}")

# NB1 : paramètre de forme lambda_i / alpha, probabilité 1 / (1 + alpha)
mu_1 = nb1.predict(X).values
a1 = nb1.params["alpha"]
p1 = 1 / (1 + a1)
print(f"% NB1 : zéros {nbinom.pmf(0, mu_1 / a1, p1).mean():.3f}, "
      f"> 10 : {nbinom.sf(10, mu_1 / a1, p1).mean():.4f}")

# ── 7. Zéros en excès et modèle à deux parties ───────────────────────────
# Les mêmes variables entrent dans les deux parties. Les probabilités
# prédites sont calculées à la main à partir des paramètres estimés.

from scipy.special import expit
from statsmodels.discrete.count_model import (ZeroInflatedPoisson,
                                              ZeroInflatedNegativeBinomialP)
from statsmodels.discrete.truncated_model import TruncatedLFNegativeBinomialP

K1 = X.shape[1]                      # K + 1 coefficients par partie
ks = np.arange(11)

zip_ = ZeroInflatedPoisson(y, X, exog_infl=X, inflation="logit").fit(
    disp=0, method="bfgs", maxiter=2000)
zinb = ZeroInflatedNegativeBinomialP(y, X, exog_infl=X, inflation="logit",
                                     p=2).fit(disp=0, method="bfgs", maxiter=2000)


def zi_probs(r, negbin):
    """Probabilités moyennes P(y = 0..10) d'un modèle à zéros en excès."""
    pi = expit(X.values @ r.params.values[:K1])          # zéro structurel
    lam = np.exp(X.values @ r.params.values[K1:2 * K1])
    if negbin:
        s = 1 / r.params["alpha"]
        f = nbinom.pmf(ks[:, None], s, s / (s + lam))
    else:
        f = poisson.pmf(ks[:, None], lam)
    return (pi * (ks[:, None] == 0) + (1 - pi) * f).mean(axis=1), pi.mean()


# Modèle à deux parties : logit pour y > 0, NB2 tronquée en zéro pour y > 0.
# La vraisemblance se sépare : deux estimations indépendantes. Newton-Raphson
# part des coefficients de NB2 sur les seules observations positives (BFGS
# s'arrête trop tôt sur cette vraisemblance).
d = (y > 0).astype(float)
part1 = sm.Logit(d, X).fit(disp=0)
pos = y > 0
start = sm.NegativeBinomial(y[pos], X[pos], loglike_method="nb2").fit(
    disp=0, maxiter=500).params.values
part2 = TruncatedLFNegativeBinomialP(y[pos], X[pos], p=2).fit(
    start_params=start, disp=0, method="newton", maxiter=200)
llf_h = part1.llf + part2.llf
k_h = len(part1.params) + len(part2.params)
bic_h = -2 * llf_h + np.log(N) * k_h


def hurdle_mean(Xm):
    lam = np.exp(Xm.values @ part2.params.values[:-1])
    s = 1 / part2.params["alpha"]
    f0 = (s / (s + lam)) ** s
    return part1.predict(Xm).values * lam / (1 - f0)


lam_h = np.exp(X.values @ part2.params.values[:-1])
s_h = 1 / part2.params["alpha"]
f0_h = (s_h / (s_h + lam_h)) ** s_h
p_pos = part1.predict(X).values
P_h = np.where(ks[:, None] == 0, 1 - p_pos,
               p_pos * nbinom.pmf(ks[:, None], s_h, s_h / (s_h + lam_h)) / (1 - f0_h)
               ).mean(axis=1)

P_nb2 = np.array([nbinom.pmf(k, size, size / (size + mu_n)).mean() for k in ks])
P_nb1 = np.array([nbinom.pmf(k, mu_1 / a1, p1).mean() for k in ks])
P_zip, pi_zip = zi_probs(zip_, negbin=False)
P_zinb, pi_zinb = zi_probs(zinb, negbin=True)

print("\n% ── Comparaison des modèles (zéros en excès) ──")
print("% modèle & paramètres & log-vraisemblance & BIC & P(0) & P(1) & P(>10)")
print(f"% observé & & & & {(y == 0).mean():.3f} & {(y == 1).mean():.3f} & {(y > 10).mean():.3f}")
for name, r, P in [("NB2", nb, P_nb2), ("NB1", nb1, P_nb1),
                   ("ZIP", zip_, P_zip), ("ZINB", zinb, P_zinb)]:
    print(f"% {name} & {len(r.params)} & {r.llf:.1f} & {r.bic:.1f} & "
          f"{P[0]:.3f} & {P[1]:.3f} & {1 - P.sum():.3f}")
print(f"% Deux parties & {k_h} & {llf_h:.1f} & {bic_h:.1f} & "
      f"{P_h[0]:.3f} & {P_h[1]:.3f} & {1 - P_h.sum():.3f}")
print(f"% Part moyenne de zéros structurels : ZIP {pi_zip:.3f}, ZINB {pi_zinb:.3f}")
print(f"% Deux parties : alpha (NB2 tronquée) = {part2.params['alpha']:.3f}")

print("\n% ── Tableau LaTeX : deux parties (logit, NB2 tronquée) et NB2 ──")
for v in X.columns:
    print(f"    {v} & ${part1.params[v]:+.3f}${stars(part1.pvalues[v])} & "
          f"${part2.params[v]:+.3f}${stars(part2.pvalues[v])} & "
          f"${nb.params[v]:+.3f}${stars(nb.pvalues[v])} \\\\")
print(f"% ZINB, partie logit (zéro structurel) : lncoins {zinb.params['inflate_lncoins']:+.3f}, "
      f"partie comptage : lncoins {zinb.params['lncoins']:+.3f}")

# Effet de la coassurance de 0 % à 95 % sur la probabilité de consulter,
# sur le nombre de consultations des consultants et sur l'espérance
X0, X95 = X.copy(), X.copy()
X0["lncoins"], X95["lncoins"] = 0.0, np.log(96)
pp0, pp95 = part1.predict(X0).values, part1.predict(X95).values
m0, m95 = hurdle_mean(X0), hurdle_mean(X95)
print(f"% Deux parties, coassurance 0 -> 95 % : P(y > 0) {pp0.mean():.3f} -> {pp95.mean():.3f} ; "
      f"E[y | y > 0] {(m0 / pp0).mean():.2f} -> {(m95 / pp95).mean():.2f} ; "
      f"E[y] {m0.mean():.2f} -> {m95.mean():.2f} (facteur {m95.mean() / m0.mean():.3f})")
print(f"% NB2, même calcul : E[y] {nb.predict(X0).mean():.2f} -> {nb.predict(X95).mean():.2f} "
      f"(facteur {nb.predict(X95).mean() / nb.predict(X0).mean():.3f})")
