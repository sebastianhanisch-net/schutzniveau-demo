"""Schutzniveau-Regeln: Littlewood, EMSR-a, EMSR-b (Original der Linie „Revenue Management und Preise“).

Index 0 ist die teuerste Klasse. `momente` ist eine Folge von (Mittelwert, Varianz) je Klasse. EMSR-a und EMSR-b rechnen in der Normalformel
und runden auf ganze Plätze (halbe aufwärts), begrenzt auf 0..C. Für EMSR ist keine Optimalitätsgarantie bekannt.

Littlewood in dieser Linie: größtes y mit P(D1 >= y) > Preisverhältnis (auch bei empirischer Verteilung).

Nur numpy und Standardbibliothek, ohne Streamlit und ohne andere Module der Demo: Kopien sind unverändert verwendbar."""

import math
from statistics import NormalDist

import numpy as np

_PHI_INV = NormalDist().inv_cdf
TOLERANZ = 1e-12


def littlewood(pmf1, p_teuer: float, p_billig: float, C: int | None = None) -> int:
    """Schutzniveau für die teure Klasse: größtes y mit P(D1 >= y) > p_billig / p_teuer (bei Gleichheit sind beide Entscheidungen gleich viel wert)."""
    if p_teuer <= 0:
        return 0
    verhaeltnis = p_billig / p_teuer
    p = np.asarray(pmf1, dtype=float)
    mindestens = np.cumsum(p[::-1])[::-1]                  # mindestens[y] = P(D1 >= y)
    besser = np.nonzero(mindestens > verhaeltnis + TOLERANZ)[0]
    y = int(besser[-1]) if besser.size else 0
    return y if C is None else min(y, C)


def littlewood_stichprobe(werte, p_teuer: float, p_billig: float, C: int | None = None) -> int:
    """Littlewood auf der empirischen Verteilung beobachteter ganzzahliger Werte (>= 0)."""
    w = np.asarray(werte, dtype=np.int64)
    if w.size == 0:
        raise ValueError("leere Stichprobe")
    return littlewood(np.bincount(w) / w.size, p_teuer, p_billig, C)


def momente(pmf) -> tuple:
    """(Mittelwert, Varianz) einer Verteilung auf 0, 1, 2, ..."""
    p = np.asarray(pmf, dtype=float)
    k = np.arange(len(p))
    m = float(k @ p)
    return m, float(((k - m) ** 2) @ p)


def _normal_niveau(mu: float, sd: float, verhaeltnis: float) -> float:
    """Normalformel mu + sd * Phi^-1(1 - verhaeltnis); verhaeltnis >= 1 gibt 0 (kein Schutz), verhaeltnis <= 0 unendlich."""
    if verhaeltnis >= 1.0:
        return 0.0
    if verhaeltnis <= 0.0:
        return math.inf
    return mu + sd * _PHI_INV(1.0 - verhaeltnis)


def emsr_b_stetig(preise, momente_, j: int) -> tuple:
    """EMSR-b für die Klassen 0..j gegen Klasse j+1: (ungerundetes Niveau, Mittel, Streuung, nachfragegewichteter Mittelpreis)."""
    mu = sum(momente_[k][0] for k in range(j + 1))
    sd = math.sqrt(max(sum(momente_[k][1] for k in range(j + 1)), 0.0))
    if mu <= 0:
        return 0.0, mu, sd, 0.0
    mittelpreis = sum(preise[k] * momente_[k][0] for k in range(j + 1)) / mu
    if mittelpreis <= 0:
        return 0.0, mu, sd, mittelpreis
    return _normal_niveau(mu, sd, preise[j + 1] / mittelpreis), mu, sd, mittelpreis


def emsr_a_stetig(preise, momente_, j: int) -> float:
    """EMSR-a: je höhere Klasse k <= j paarweise Littlewood (Normalformel) gegen Klasse j+1, Niveaus addiert."""
    summe = 0.0
    for k in range(j + 1):
        if preise[k] <= 0:
            continue
        mu, var = momente_[k]
        summe += max(_normal_niveau(mu, math.sqrt(max(var, 0.0)), preise[j + 1] / preise[k]), 0.0)
    return summe


def ganze_plaetze(z: float, C: int) -> int:
    """Auf ganze Plätze runden (halbe aufwärts) und auf 0..C begrenzen."""
    if z >= C:
        return C
    return int(min(max(math.floor(z + 0.5), 0), C))


def emsr_a(preise, momente_, C: int) -> list:
    return [ganze_plaetze(emsr_a_stetig(preise, momente_, j), C) for j in range(len(preise) - 1)]


def emsr_b(preise, momente_, C: int) -> list:
    return [ganze_plaetze(emsr_b_stetig(preise, momente_, j)[0], C) for j in range(len(preise) - 1)]
