import numpy as np


def portfolio_pnl(rendements, montants):
    # Étape 2 : gain ou perte du portefeuille pour CHAQUE jour simulé
    # rendements : (n_jours, n_actifs)   montants : (n_actifs,) en euros
    montants = np.asarray(montants, dtype=float)
    pnl = rendements @ montants
    return pnl                      


def value_at_risk(pnl, niveau=0.99):
    # Étape 3 : perte dépassée seulement (1 - niveau) du temps, en positif
    var = -np.percentile(pnl,(1 - niveau) * 100)
    return var


def expected_shortfall(pnl, niveau=0.99):
    # Étape 3 bis : perte MOYENNE dans les pires jours (au-delà de la VaR)
    var = value_at_risk(pnl, niveau)
    pires_jours = pnl[pnl<=-var]                # les P&L inférieurs ou égaux à -var
    es = - pires_jours.mean()
    return es