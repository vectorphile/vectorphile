"""Models from formulas (statsmodels.formula.api): ols('y ~ x1 + C(g)', data).fit()"""
from ..discrete.discrete_model import Logit, MNLogit, NegativeBinomial, Poisson, Probit
from ..genmod.generalized_linear_model import GLM
from ..regression.linear_model import GLS, GLSAR, OLS, WLS

__all__ = ['ols', 'wls', 'gls', 'glsar', 'glm', 'logit', 'probit', 'poisson', 'negativebinomial', 'mnlogit', 'OLS', 'WLS', 'GLS', 'GLSAR', 'GLM', 'Logit', 'Probit', 'Poisson', 'NegativeBinomial', 'MNLogit']

ols, wls, gls, glsar, glm = OLS.from_formula, WLS.from_formula, GLS.from_formula, GLSAR.from_formula, GLM.from_formula
logit, probit, poisson, negativebinomial, mnlogit = Logit.from_formula, Probit.from_formula, Poisson.from_formula, NegativeBinomial.from_formula, MNLogit.from_formula
