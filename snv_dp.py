"""Exakte Stufen-DP des statischen Buchungsklassenmodells (Original der Linie „Revenue Management und Preise“).

Modell: eine Abfahrt, C Plätze, n Buchungsklassen. Index 0 ist die teuerste Klasse. Die Klassen buchen blockweise, die billigste (Index n-1)
vollständig zuerst, die teuerste zuletzt. Nachfragen sind ganzzahlig, unabhängig, die Verteilung ist bekannt; keine Stornos, einzelne Plätze
annehmbar, risikoneutral.

Eine Verteilung ist ein eindimensionales numpy-Array `pmf` mit pmf[d] = P(D = d). `niveaus` ist eine Folge der Länge n-1: niveaus[j] Plätze
bleiben für die Klassen mit Index 0..j gegen die Klasse mit Index j+1 frei (Schutzniveau).

Nur numpy, ohne Streamlit und ohne andere Module der Demo: Kopien sind unverändert verwendbar."""

from dataclasses import dataclass

import numpy as np

TOLERANZ = 1e-9


def kappe(pmf, C: int) -> np.ndarray:
    """Verteilung auf 0..C: alle Wahrscheinlichkeit oberhalb von C liegt auf C (mehr als C Plätze gibt es nicht)."""
    p = np.asarray(pmf, dtype=float)
    out = np.zeros(C + 1)
    m = min(len(p), C + 1)
    out[:m] = p[:m]
    out[C] += p[C + 1:].sum()
    return out


def stufe(V: np.ndarray, preis: float, pmf, schutz: int) -> np.ndarray:
    """Eine Klasse bucht, `schutz` Plätze bleiben für die teureren Klassen frei.

    V[x] ist der Wert von x freien Plätzen für die teureren (später buchenden) Klassen; Rückgabe ist der Wert vor dieser Klasse."""
    C = len(V) - 1
    q = kappe(pmf, C)
    x = np.arange(C + 1)[:, None]
    d = np.arange(C + 1)[None, :]
    verkauft = np.minimum(d, np.maximum(x - int(schutz), 0))
    return (preis * verkauft + V[x - verkauft]) @ q


def niveau_aus_wert(V: np.ndarray, preis: float) -> int:
    """Bestes Schutzniveau gegen eine Klasse mit Preis `preis`: größtes x, bei dem der x-te freie Platz mehr wert ist als `preis` (sonst 0)."""
    zuwachs = np.diff(V)
    besser = np.nonzero(zuwachs > preis + TOLERANZ * max(1.0, abs(preis)))[0]
    return int(besser[-1]) + 1 if besser.size else 0


@dataclass(frozen=True)
class DPErgebnis:
    wert: float                       # erwarteter Erlös je Abfahrt bei C freien Plätzen
    niveaus: tuple                    # optimale Schutzniveaus, Länge n-1
    werte: tuple                      # werte[j][x]: Wert von x Plätzen für die Klassen 0..j


def _pruefe(preise, pmfs):
    if len(preise) != len(pmfs) or not preise:
        raise ValueError("preise und pmfs müssen gleich lang und nicht leer sein")
    if any(b > a + TOLERANZ for a, b in zip(preise, preise[1:])):
        raise ValueError("preise müssen von Index 0 an nicht steigend sein (Index 0 = teuerste Klasse)")


def loese(preise, pmfs, C: int) -> DPErgebnis:
    """Exakte DP: Wert und optimale Schutzniveaus."""
    preise = [float(p) for p in preise]
    _pruefe(preise, pmfs)
    V = np.zeros(C + 1)
    niveaus, werte = [], []
    for j, preis in enumerate(preise):
        schutz = 0
        if j:
            schutz = niveau_aus_wert(V, preis)
            niveaus.append(schutz)
        V = stufe(V, preis, pmfs[j], schutz)
        werte.append(V)
    return DPErgebnis(float(V[C]), tuple(niveaus), tuple(werte))


def wert_der_niveaus(preise, pmfs, C: int, niveaus) -> float:
    """Erwarteter Erlös fester Schutzniveaus (Länge n-1), exakt."""
    preise = [float(p) for p in preise]
    _pruefe(preise, pmfs)
    if len(niveaus) != len(preise) - 1:
        raise ValueError("niveaus braucht die Länge n-1")
    V = np.zeros(C + 1)
    for j, preis in enumerate(preise):
        V = stufe(V, preis, pmfs[j], 0 if j == 0 else int(niveaus[j - 1]))
    return float(V[C])


def verlust_prozent(optimum: float, wert: float) -> float:
    """Verlust in Prozent des Optimums; ohne Erlös im Optimum gibt es nichts zu verlieren."""
    return 0.0 if optimum <= 0 else 100.0 * (optimum - wert) / optimum


def bid_price(V: np.ndarray, x: int) -> float:
    """Wertzuwachs durch den x-ten freien Platz (0 für x < 1)."""
    return float(V[x] - V[x - 1]) if 1 <= x < len(V) else 0.0
