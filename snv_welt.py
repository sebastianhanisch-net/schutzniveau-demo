"""Aufgaben: die festen Beispielaufgaben der App und die Zufallsaufgaben der Raster."""

from dataclasses import dataclass

import snv_verteilung as V
from snv_rng import SplitMix64, exact_log


@dataclass(frozen=True)
class Aufgabe:
    preise: tuple            # Index 0 = teuerste Klasse
    mittel: tuple            # bei 'normal': Mittel der Normalverteilung vor dem Runden
    familie: str
    streuung: tuple          # je Klasse; Bedeutung siehe snv_verteilung.baue
    C: int

    @property
    def n(self) -> int:
        return len(self.preise)


def pmfs(a: Aufgabe, faktoren=None) -> list:
    """Verteilungen der Aufgabe; `faktoren` verfälscht die Mittel (Familie, Variationskoeffizient bzw. Varianz/Mittel bleiben)."""
    f = faktoren if faktoren is not None else (1.0,) * a.n
    return [V.baue(a.familie, m * k, s) for m, k, s in zip(a.mittel, f, a.streuung)]


_LIT_SD = (5.8, 15.0, 17.4, 6.6)
_LIT_MU = (17.3, 45.1, 73.6, 19.8)

# Feste Aufgaben: Schlüssel -> (Anzeigename, Aufgabe mit Standardkapazität)
AUFGABEN = {
    "drei": ("Drei Klassen (Poisson)", Aufgabe((1000.0, 600.0, 300.0), (6.0, 9.0, 15.0), "poisson", (0.0, 0.0, 0.0), 20)),
    "zwei": ("Zwei Klassen (Poisson)", Aufgabe((1000.0, 400.0), (10.0, 30.0), "poisson", (0.0, 0.0), 30)),
    "vier": ("Vier Klassen (Zahlen nach van Ryzin/McGill)",
             Aufgabe((1050.0, 567.0, 527.0, 350.0), _LIT_MU, "normal", tuple(s / m for s, m in zip(_LIT_SD, _LIT_MU)), 164)),
    "gleich": ("Zwei gleiche untere Preise, ungleiche Streuung", Aufgabe((1000.0, 265.0, 265.0), (12.6, 60.0, 60.0), "normal", (0.15, 0.6, 0.15), 60)),
}


def aufgabe(schluessel: str, C: int | None = None) -> Aufgabe:
    a = AUFGABEN[schluessel][1]
    return a if C is None else Aufgabe(a.preise, a.mittel, a.familie, a.streuung, int(C))


def gleiche_preise(p2: float = 265.0, p3: float = 265.0, cv2: float = 0.6, cv: tuple | None = None) -> Aufgabe:
    """Die Falle: Aufgabe „gleich“ mit veränderlichem Preis der zweiten und dritten Klasse und Streuung der zweiten."""
    streuung = cv if cv is not None else (0.15, cv2, 0.15)
    return Aufgabe((1000.0, float(p2), float(p3)), (12.6, 60.0, 60.0), "normal", tuple(streuung), 60)


def _gleich(rng: SplitMix64, lo: float, hi: float) -> float:
    return lo + (hi - lo) * rng.random()


def _ganz(rng: SplitMix64, lo: int, hi: int) -> int:
    return lo + rng.below(hi - lo + 1)


def _dirichlet2(rng: SplitMix64, n: int) -> list:
    """Dirichlet mit allen Parametern 2: je Anteil eine Summe zweier Exponentialzahlen (Gamma mit Form 2), normiert."""
    g = [-exact_log(1.0 - rng.random()) - exact_log(1.0 - rng.random()) for _ in range(n)]
    s = sum(g)
    return [x / s for x in g]


def zufallsaufgabe(rng: SplitMix64) -> Aufgabe:
    """Raster „mit Prognose“: 3 bis 6 Klassen, C 20 bis 200, erwartete Nachfrage / C 0,7 bis 2,0, billigere Preise 0,15 bis 0,95 des höchsten,
    eine Familie je Aufgabe (Poisson, negativ binomial mit Varianz/Mittel 1,5 bis 6, gerundete Normalverteilung mit Variationskoeffizient 0,2 bis 0,6)."""
    n = _ganz(rng, 3, 6)
    C = _ganz(rng, 20, 200)
    verh = sorted((_gleich(rng, 0.15, 0.95) for _ in range(n - 1)), reverse=True)
    preise = (1000.0,) + tuple(1000.0 * v for v in verh)
    last = _gleich(rng, 0.7, 2.0)
    mittel = tuple(a * last * C for a in _dirichlet2(rng, n))
    familie = V.FAMILIEN[rng.below(3)]
    if familie == "poisson":
        s = 0.0
    elif familie == "negbin":
        s = _gleich(rng, 1.5, 6.0)
    else:
        s = _gleich(rng, 0.2, 0.6)
    return Aufgabe(preise, mittel, familie, (s,) * n, C)


def zufallsaufgabe_reiter(rng: SplitMix64, m: int) -> Aufgabe:
    """Raster „ohne Prognose“ (gerundete Normalverteilung, Variationskoeffizient je Klasse 0,15 bis 0,7; Preis der teuersten Klasse 1000).
    m = 2: C 10 bis 100, Preisverhältnis 0,15 bis 0,9, Nachfragemittel teuer 0,1 bis 1,0 C, billig 0,3 bis 1,5 C.
    m = 4: C 20 bis 100, billigere Preise 0,15 bis 0,95 mit Abstand über 0,03, Summe der Mittel 0,6 bis 1,8 C."""
    if m == 2:
        C = _ganz(rng, 10, 100)
        preise = (1000.0, 1000.0 * _gleich(rng, 0.15, 0.9))
        mittel = (C * _gleich(rng, 0.1, 1.0), C * _gleich(rng, 0.3, 1.5))
    else:
        C = _ganz(rng, 20, 100)
        while True:
            rest = sorted((_gleich(rng, 0.15, 0.95) for _ in range(m - 1)), reverse=True)
            verh = [1.0] + rest
            if min(a - b for a, b in zip(verh, verh[1:])) > 0.03:
                break
        preise = tuple(1000.0 * v for v in verh)
        gesamt = C * _gleich(rng, 0.6, 1.8)
        mittel = tuple(gesamt * a for a in _dirichlet2(rng, m))
    return Aufgabe(preise, mittel, "normal", tuple(_gleich(rng, 0.15, 0.7) for _ in range(m)), C)
