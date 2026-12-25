"""Feste Buchungsgrenzen aus den Preisen allein (nach Ball/Queyranne 2009, Form wie bei Lan, Dissertation 2008, Korollar 1) und ihre Zusage.

Index 0 ist die teuerste Klasse. `grenzen[i]` (Buchungsgrenze, booking limit) ist die Höchstzahl der Annahmen aus den Klassen i..m-1 zusammen
(Standard-Verschachtelung); grenzen[0] = C. „Zusage“ = schlechtester Quotient aus Erlös und Erlös bei Vorwissen über alle Anfragefolgen."""

import math

TOLERANZ = 1e-9


def _g(preise) -> list:
    return [1.0 - preise[i + 1] / preise[i] for i in range(len(preise) - 1)] + [1.0]


def zusage_stetig(preise) -> float:
    """Zusage bei teilbaren Plätzen: 1 / Summe g_i mit g_i = 1 - p[i+1]/p[i] und g_m = 1."""
    return 1.0 / sum(_g(preise))


def schutz_stetig(preise, C: float) -> list:
    """Stetige Schutzniveaus y_i = C (g_1 + ... + g_i) / Summe g für die Klassen 0..i-1."""
    g = _g(preise)
    s = sum(g)
    teil, aus = 0.0, []
    for i in range(len(preise) - 1):
        teil += g[i]
        aus.append(C * teil / s)
    return aus


def grenzen_stetig(preise, C: float) -> list:
    return [float(C)] + [C - y for y in schutz_stetig(preise, C)]


def ganze_grenzen(preise, C: int, art: str = "gerundet") -> list:
    """Ganze Buchungsgrenzen: kaufmännisch gerundet, abgerundet oder aufgerundet; grenzen[0] = C."""
    rund = {
        "gerundet": lambda v: math.floor(v + 0.5 + TOLERANZ),
        "abgerundet": lambda v: math.floor(v + TOLERANZ),
        "aufgerundet": lambda v: math.ceil(v - TOLERANZ),
    }[art]
    return [int(C)] + [int(min(max(rund(v), 0), C)) for v in grenzen_stetig(preise, C)[1:]]


def niveaus_aus_grenzen(grenzen, C: int) -> list:
    """Schutzniveaus (Länge m-1) zu den Buchungsgrenzen."""
    return [C - b for b in grenzen[1:]]


def verkaeufe(folge, grenzen, C: int) -> list:
    """folge: Klassenindizes in Ankunftsreihenfolge; Rückgabe: Annahmen je Klasse unter Standard-Verschachtelung."""
    n = [0] * len(grenzen)
    for k in folge:
        if sum(n) < C and all(sum(n[i:]) < grenzen[i] for i in range(1, k + 1)):
            n[k] += 1
    return n


def erloes_vorwissen(anzahl, preise, C: float) -> float:
    """Bester Erlös, wenn die ganze Nachfrage (Anzahl je Klasse) vorab bekannt ist."""
    rest, e = C, 0.0
    for a, p in zip(anzahl, preise):
        v = min(a, rest)
        rest -= v
        e += v * p
    return e


def quote_der_folge(folge, grenzen, preise, C: int) -> float:
    m = len(preise)
    best = erloes_vorwissen([folge.count(k) for k in range(m)], preise, C)
    if best <= 0:
        return 1.0
    return sum(n * p for n, p in zip(verkaeufe(folge, grenzen, C), preise)) / best


def stufenquoten(grenzen, preise, C: float) -> list:
    """Für jede Klasse j: Quote, wenn alle Klassen m-1, ..., j (billig zuerst) je C Anfragen stellen und sonst niemand.

    Dann verkauft die Regel grenzen[k] - grenzen[k+1] Plätze der Klasse k >= j, bei Vorwissen gäbe es C Plätze der Klasse j.
    Das Minimum über j ist die Zusage verschachtelter Grenzen (Ball/Queyranne); die Tests zählen dagegen alle Folgen auf."""
    if C <= 0:
        return [1.0] * len(preise)
    m = len(preise)
    b = list(grenzen) + [0]
    return [sum(preise[k] * (b[k] - b[k + 1]) for k in range(j, m)) / (preise[j] * C) for j in range(m)]


def zusage(grenzen, preise, C: float) -> tuple:
    """(Zusage fester Grenzen, Index j der schlechtesten Stufe)."""
    q = stufenquoten(grenzen, preise, C)
    j = min(range(len(q)), key=lambda i: (q[i], i))
    return q[j], j


def schlechteste_folge(j: int, m: int, C: int) -> list:
    """Anfragen je Klasse (Index 0..m-1) der schlechtesten Folge; sie kommen billig zuerst."""
    return [C if k >= j else 0 for k in range(m)]


def los_grenzen(preise, C: int) -> list:
    """Ein gemeinsames Los u in [0, 1) für alle Grenzen: b_i = floor(b_i* + u). Rückgabe: [(Wahrscheinlichkeit, Grenzen), ...].

    Jede Grenze wird mit der Wahrscheinlichkeit ihres Nachkommaanteils aufgerundet."""
    stetig = grenzen_stetig(preise, C)[1:]
    rest = [v - math.floor(v + TOLERANZ) for v in stetig]
    schnitte = sorted({0.0, 1.0} | {1.0 - r for r in rest if r > TOLERANZ})
    aus = []
    for lo, hi in zip(schnitte, schnitte[1:]):
        u = 0.5 * (lo + hi)
        grenzen = [int(C)] + [int(min(max(math.floor(v + u + TOLERANZ), 0), C)) for v in stetig]
        aus.append((hi - lo, grenzen))
    return aus


def zusage_los(preise, C: int) -> float:
    """Zusage im Erwartungswert über das Los: das Minimum über die Stufen der gemittelten Stufenquoten."""
    mittel = [0.0] * len(preise)
    for w, grenzen in los_grenzen(preise, C):
        for j, q in enumerate(stufenquoten(grenzen, preise, C)):
            mittel[j] += w * q
    return min(mittel)


def nachgerechnete_quote(preise, C: float, k: int, verkauft: float, erloes: float) -> tuple:
    """Vor Klasse k (billig zuerst; verkauft/erlöst sind die schon gebuchten billigeren): (höchste noch zusagbare Quote z, Annahmegrenze für k).

    Eigene Spezialisierung des Neulösens auf „billig zuerst“; in der App nur als Satz erwähnt."""
    summe = sum(1.0 - preise[i + 1] / preise[i] for i in range(k))
    z = (C - verkauft + erloes / preise[k]) / (C * (1.0 + summe))
    return z, min(max(z * C - erloes / preise[k], 0.0), C - verkauft)
