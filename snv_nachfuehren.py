"""Schutzniveaus nach jeder Abfahrt nachführen (nach van Ryzin/McGill, Management Science 46, 2000; Original der Linie „Revenue Management und Preise“).

Klassen mit Index 0 (teuerste) bis m-1, die billige bucht zuerst. theta[i] ist das (stetige) Schutzniveau für die Klassen 0..i gegen Klasse i+1.
Ereignis i: die Nachfrage der Klasse 0 erreichte das benutzte Niveau 0, UND die der Klassen 0 und 1 zusammen das Niveau 1, ... bis Niveau i.
Nach der Abfahrt k (k = 1, 2, ...):  theta[i] <- theta[i] + gamma_k * (1[Ereignis i] - p[i+1]/p[0]),  begrenzt auf [0, C].
Ganze Plätze: zwischen Ab- und Aufrunden wird je Niveau gelost (Rundung per Los); gesteuert wird mit dem laufenden Maximum der Niveaus.

Die Schrittfolge gamma_k ist ein Parameter; ihr Name sagt die Folge (z. B. „Schritt 200/(k+10)“). Zufall kommt als fertige Gleichverteilungswerte
in [0, 1) herein. Keine Zusage je Abfahrt; die Konvergenz in der Quelle setzt stationäre, unabhängige Nachfrage und weitere Bedingungen voraus.

Form der Arrays: theta (..., m-1), nachfrage (..., m) oder (..., m-1), r (..., m-1). Nur numpy, ohne Streamlit und ohne andere Module der Demo:
Kopien sind unverändert verwendbar."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Schrittfolge:
    """gamma_k als Folge: art 'a/(k+b)' -> a/(k+b), 'a*k^-e' -> a*k^(-b), 'konstant' -> a. `a` darf ein Array sein (je Aufgabe ein Wert)."""

    art: str
    a: object
    b: float = 0.0
    name: str = ""

    def __call__(self, k: int):
        if k < 1:
            raise ValueError("k zählt die Abfahrten ab 1")
        if self.art == "a/(k+b)":
            return self.a / (k + self.b)
        if self.art == "a*k^-e":
            return self.a * float(k) ** (-self.b)
        if self.art == "konstant":
            return self.a
        raise ValueError(f"unbekannte Schrittfolge {self.art!r}")


def _zahl(x) -> str:
    return f"{x:g}".replace(".", ",")


def schritt_a_durch_k_plus_b(a, b: float, name: str = "") -> Schrittfolge:
    return Schrittfolge("a/(k+b)", a, float(b), name or (f"Schritt {_zahl(a)}/(k+{_zahl(b)})" if np.isscalar(a) else f"Schritt A/(k+{_zahl(b)})"))


def schritt_potenz(a, exponent: float, name: str = "") -> Schrittfolge:
    return Schrittfolge("a*k^-e", a, float(exponent), name or (f"Schritt {_zahl(a)} · k^(−{_zahl(exponent)})" if np.isscalar(a) else f"Schritt a · k^(−{_zahl(exponent)})"))


def schritt_konstant(a, name: str = "") -> Schrittfolge:
    return Schrittfolge("konstant", a, 0.0, name or (f"konstanter Schritt {_zahl(a)}" if np.isscalar(a) else "konstanter Schritt"))


def preisverhaeltnisse(preise) -> np.ndarray:
    """r[i] = p[i+1] / p[0]."""
    p = np.asarray(preise, dtype=float)
    return p[..., 1:] / p[..., :1]


def runde_los(theta, u) -> np.ndarray:
    """Ganze Niveaus: aufrunden mit Wahrscheinlichkeit des Nachkommaanteils (u gleichverteilt in [0, 1), Form wie theta)."""
    theta = np.asarray(theta, dtype=float)
    ab = np.floor(theta)
    return (ab + (np.asarray(u) < theta - ab)).astype(np.int64)


def steuerniveaus(niveaus) -> np.ndarray:
    """Gesteuert wird mit dem laufenden Maximum: die Niveaus sollen von Klasse zu Klasse nicht fallen."""
    return np.maximum.accumulate(np.asarray(niveaus), axis=-1)


def ereignisse(niveaus, nachfrage) -> np.ndarray:
    """Verschachtelte Ereignisse: i ist wahr, wenn für alle h <= i die Nachfrage der Klassen 0..h das Niveau h erreicht (Gleichstand zählt)."""
    niveaus = np.asarray(niveaus)
    kumuliert = np.cumsum(np.asarray(nachfrage)[..., : niveaus.shape[-1]], axis=-1)
    return np.logical_and.accumulate(kumuliert >= niveaus, axis=-1)


def lernschritt(theta, r, ereignis, gamma, C) -> np.ndarray:
    """theta <- theta + gamma * (ereignis - r), begrenzt auf [0, C]. gamma und C: Skalar oder zu theta passend."""
    neu = np.asarray(theta, dtype=float) + gamma * (np.asarray(ereignis, dtype=float) - np.asarray(r, dtype=float))
    return np.clip(neu, 0.0, C)


def abfahrt_nachfuehren(theta, r, nachfrage, los, gamma, C):
    """Eine Abfahrt: ganze Niveaus losen, Ereignisse an diesen Niveaus prüfen, theta nachführen.

    Rückgabe (benutzte Steuerniveaus, neues theta). Die Ereignisse hängen nur davon ab, ob die geschützten Plätze verlangt wurden; sie sind aus
    den Verkäufen ablesbar, solange die Kapazität nicht vorher durch billigere Klassen belegt ist."""
    ganz = runde_los(theta, los)
    benutzt = steuerniveaus(ganz)
    return benutzt, lernschritt(theta, r, ereignisse(ganz, nachfrage), gamma, C)
