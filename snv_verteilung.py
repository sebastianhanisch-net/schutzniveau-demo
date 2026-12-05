"""Nachfrageverteilungen auf 0, 1, 2, ...: Poisson, negativ binomial und gerundete Normalverteilung (ohne scipy).

Jede Funktion gibt ein Array pmf mit pmf[d] = P(D = d); der Rest oberhalb der letzten Stelle liegt auf der letzten Stelle."""

import math

import numpy as np

FAMILIEN = ("poisson", "negbin", "normal")
FAMILIEN_NAMEN = {"poisson": "Poisson", "negbin": "negativ binomial", "normal": "gerundete Normalverteilung"}


def _obergrenze(mittel: float, streuung: float) -> int:
    return int(mittel + 12.0 * streuung + 30)


def _abschliessen(p: np.ndarray) -> np.ndarray:
    p[-1] += max(0.0, 1.0 - p.sum())
    return p


def _lgamma_reihe(n: int, versatz: float) -> np.ndarray:
    return np.array([math.lgamma(k + versatz) for k in range(n)])


def poisson(mittel: float) -> np.ndarray:
    if mittel <= 0:
        return np.array([1.0])
    n = _obergrenze(mittel, math.sqrt(mittel)) + 1
    k = np.arange(n)
    return _abschliessen(np.exp(k * math.log(mittel) - mittel - _lgamma_reihe(n, 1.0)))


def negbin(mittel: float, dispersion: float) -> np.ndarray:
    """Negativ binomial mit Varianz = dispersion * Mittel; dispersion <= 1 ist Poisson."""
    if mittel <= 0:
        return np.array([1.0])
    if dispersion <= 1.0 + 1e-9:
        return poisson(mittel)
    q = 1.0 / dispersion
    r = mittel * q / (1.0 - q)
    n = _obergrenze(mittel, math.sqrt(mittel * dispersion)) + int(8 * dispersion) + 1
    k = np.arange(n)
    logp = _lgamma_reihe(n, r) - math.lgamma(r) - _lgamma_reihe(n, 1.0) + r * math.log(q) + k * math.log1p(-q)
    return _abschliessen(np.exp(logp))


def normal_gerundet(mittel: float, sd: float) -> np.ndarray:
    """Normalverteilung, auf ganze Zahlen gerundet; die Masse unter 0 liegt auf 0 (der Mittelwert der Verteilung liegt dann über `mittel`)."""
    if sd <= 1e-12:
        d = max(int(math.floor(mittel + 0.5)), 0)
        p = np.zeros(d + 1)
        p[d] = 1.0
        return p
    n = max(_obergrenze(mittel, sd), 1) + 1
    cdf = np.array([0.5 * (1.0 + math.erf((k + 0.5 - mittel) / (sd * math.sqrt(2.0)))) for k in range(n)])
    return _abschliessen(np.diff(np.concatenate(([0.0], cdf))))


def baue(familie: str, mittel: float, streuung: float = 0.0) -> np.ndarray:
    """streuung: bei 'negbin' das Verhältnis Varianz / Mittel, bei 'normal' der Variationskoeffizient, bei 'poisson' ohne Bedeutung."""
    if familie == "poisson":
        return poisson(mittel)
    if familie == "negbin":
        return negbin(mittel, streuung)
    if familie == "normal":
        return normal_gerundet(mittel, streuung * mittel)
    raise ValueError(f"unbekannte Familie {familie!r}")


def ziehe(pmf: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Inversionsverfahren: je Gleichverteilungswert u in [0, 1) die kleinste Zahl d mit P(D <= d) > u."""
    return np.minimum(np.searchsorted(np.cumsum(pmf), u, side="right"), len(pmf) - 1)
