"""Orakel gegen die Definition (kein Rechenweg der Demo wird wiederverwendet):

  - Erlös fester Schutzniveaus: jede Nachfragekombination aufzählen und Anfrage für Anfrage buchen; zwei Lesarten (Schwelle auf den freien Plätzen
    und Standard-Verschachtelung) müssen im statischen Modell gleich sein.
  - Optimum: Maximum über alle Niveauvektoren der Aufzählung.
  - EMSR: die Wahrscheinlichkeitsgleichung der Definition, mit der Fehlerfunktion eingesetzt.
  - Zusage fester Grenzen: alle Anfragefolgen bis zur Länge 2C + 1 (kleine C) bzw. alle Anzahlen je Klasse, billig zuerst.
  - Keine ganzzahlige Grenze liegt über der stetigen Zusage.
  - Nachführen: bei zwei Klassen pendelt das Niveau um Littlewoods Wert."""

import math
from itertools import product

import numpy as np
import pytest

import snv_bq as BQ
import snv_dp as DP
import snv_nachfuehren as N
import snv_ohne as O
import snv_regeln as R
import snv_rng


def _buchen(preise, nachfrage, cap, niveaus, lesart):
    """Eine Nachfragekombination Platz für Platz, billigste Klasse zuerst."""
    frei, erloes, angenommen = cap, 0.0, [0] * len(preise)
    for j in range(len(preise) - 1, -1, -1):
        for _ in range(nachfrage[j]):
            if j == 0:
                ok = frei > 0
            elif lesart == "schwelle":
                ok = frei > niveaus[j - 1]
            else:                                       # verschachtelte Buchungsgrenzen
                ok = frei > 0 and all(sum(angenommen[k:]) < cap - niveaus[k - 1] for k in range(1, j + 1))
            if ok:
                frei -= 1
                angenommen[j] += 1
                erloes += preise[j]
    return erloes


def _aufzaehlen(preise, pmfs, cap, niveaus, lesart="schwelle"):
    summe = 0.0
    for d in product(*[range(len(p)) for p in pmfs]):
        w = math.prod(float(p[k]) for p, k in zip(pmfs, d))
        if w:
            summe += w * _buchen(preise, d, cap, niveaus, lesart)
    return summe


def _mini_instanz(rng, n):
    cap = 2 + rng.below(3)
    preise = sorted((100 + 900 * rng.random() for _ in range(n)), reverse=True)
    pmfs = []
    for _ in range(n):
        g = np.array([-math.log(1 - rng.random()) for _ in range(4)])
        pmfs.append(g / g.sum())
    return preise, pmfs, cap


@pytest.mark.parametrize("n", [2, 3])
def test_dp_ist_das_beste_niveau_der_aufzaehlung(n):
    rng = snv_rng.SplitMix64(100 + n)
    for _ in range(30):
        preise, pmfs, cap = _mini_instanz(rng, n)
        alle = [y for y in product(range(cap + 1), repeat=n - 1) if list(y) == sorted(y)]
        werte = {y: _aufzaehlen(preise, pmfs, cap, y) for y in alle}
        erg = DP.loese(preise, pmfs, cap)
        assert erg.wert == pytest.approx(max(werte.values()), abs=1e-8)
        assert werte[erg.niveaus] == pytest.approx(erg.wert, abs=1e-8)


def test_wert_fester_niveaus_und_beide_lesarten():
    rng = snv_rng.SplitMix64(7)
    for _ in range(30):
        preise, pmfs, cap = _mini_instanz(rng, 3)
        for y in product(range(cap + 1), repeat=2):
            if y[0] > y[1]:
                continue
            soll = _aufzaehlen(preise, pmfs, cap, y)
            assert DP.wert_der_niveaus(preise, pmfs, cap, y) == pytest.approx(soll, abs=1e-8)
            assert _aufzaehlen(preise, pmfs, cap, y, "grenzen") == pytest.approx(soll, abs=1e-8)


def test_fallende_niveaus_rechnet_die_dp_als_schwellen():
    # EMSR kann fallende Niveaus liefern: die DP bewertet sie als Schwellen auf den freien Plätzen
    rng = snv_rng.SplitMix64(8)
    for _ in range(15):
        preise, pmfs, cap = _mini_instanz(rng, 3)
        y = (cap, 0)
        assert DP.wert_der_niveaus(preise, pmfs, cap, y) == pytest.approx(_aufzaehlen(preise, pmfs, cap, y), abs=1e-8)


def test_littlewood_ist_ein_bestes_niveau_der_aufzaehlung():
    rng = snv_rng.SplitMix64(9)
    for _ in range(40):
        preise, pmfs, cap = _mini_instanz(rng, 2)
        werte = [_aufzaehlen(preise, pmfs, cap, (y,)) for y in range(cap + 1)]
        y = R.littlewood(pmfs[0], preise[0], preise[1], cap)
        assert werte[y] == pytest.approx(max(werte), abs=1e-8)
        assert DP.loese(preise, pmfs, cap).niveaus == (y,)


def _phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def test_emsr_erfuellt_die_wahrscheinlichkeitsgleichung():
    rng = snv_rng.SplitMix64(11)
    for _ in range(200):
        n = 2 + rng.below(4)
        preise = sorted((100 + 900 * rng.random() for _ in range(n)), reverse=True)
        mom = [(20 + 40 * rng.random(), (3 + 10 * rng.random()) ** 2) for _ in range(n)]
        for j in range(n - 1):
            # EMSR-b: Mittelpreis * P(Summe der Klassen 0..j > y) = Preis der nächsten Klasse
            y, mu, sd, mittelpreis = R.emsr_b_stetig(preise, mom, j)
            assert mittelpreis * (1 - _phi((y - mu) / sd)) == pytest.approx(preise[j + 1], rel=1e-9)
            assert mu == pytest.approx(sum(m for m, _ in mom[: j + 1])) and sd**2 == pytest.approx(sum(v for _, v in mom[: j + 1]))
            # EMSR-a: je höhere Klasse einzeln dieselbe Gleichung, negative Teile zählen als 0, dann addieren
            summe = 0.0
            for k in range(j + 1):
                m, v = mom[k]
                lo, hi = m - 40 * math.sqrt(v), m + 40 * math.sqrt(v)
                for _ in range(200):
                    mitte = 0.5 * (lo + hi)
                    lo, hi = (mitte, hi) if preise[k] * (1 - _phi((mitte - m) / math.sqrt(v))) > preise[j + 1] else (lo, mitte)
                summe += max(lo, 0.0)
            assert R.emsr_a_stetig(preise, mom, j) == pytest.approx(summe, abs=1e-5)


# --- Zusage ------------------------------------------------------------------------------------------------------------------------------------------

def _quote(folge, grenzen, preise, cap):
    angenommen, erloes = [0] * len(preise), 0.0
    for k in folge:
        if sum(angenommen) < cap and all(sum(angenommen[i:]) < grenzen[i] for i in range(1, k + 1)):
            angenommen[k] += 1
            erloes += preise[k]
    beste = sum(sorted((preise[k] for k in folge), reverse=True)[:cap])
    return 1.0 if beste == 0 else erloes / beste


@pytest.mark.parametrize("m, cap", [(2, 1), (2, 2), (2, 3), (2, 4), (3, 1), (3, 2), (3, 3)])
def test_zusage_gegen_alle_anfragefolgen(m, cap):
    """Alle Reihenfolgen, nicht nur billig zuerst, für jede monoton fallende Grenze."""
    laenge = 2 * cap + 1 if m == 2 else cap + 3
    preislisten = [(1.0, 0.5), (1.0, 0.25), (1.0, 0.8)] if m == 2 else [(1.0, 0.6, 0.3), (1.0, 0.8, 0.2)]
    folgen = [f for n in range(laenge + 1) for f in product(range(m), repeat=n)]
    for preise in preislisten:
        for rest in product(range(cap + 1), repeat=m - 1):
            grenzen = [cap, *rest]
            if grenzen != sorted(grenzen, reverse=True):
                continue
            exakt = min(_quote(f, grenzen, preise, cap) for f in folgen)
            q = BQ.zusage(grenzen, preise, cap)[0]
            assert q <= exakt + 1e-9, (preise, grenzen, q, exakt)
            if m == 2:
                assert q == pytest.approx(exakt), (preise, grenzen)           # Länge 2C + 1 reicht für den schlechtesten Fall


@pytest.mark.parametrize("m, cap", [(3, 4), (3, 6), (4, 4), (4, 5)])
def test_zusage_gegen_alle_anzahlen_billig_zuerst(m, cap):
    rng = snv_rng.SplitMix64(31 * m + cap)
    for _ in range(12):
        preise = (1.0,) + tuple(sorted((0.05 + 0.9 * rng.random() for _ in range(m - 1)), reverse=True))
        for art in ("gerundet", "abgerundet", "aufgerundet"):
            g = BQ.ganze_grenzen(preise, cap, art)
            exakt = min(_quote([k for k in range(m - 1, -1, -1) for _ in range(a[k])], g, preise, cap) for a in product(range(cap + 1), repeat=m))
            q, j = BQ.zusage(g, preise, cap)
            assert q == pytest.approx(exakt), (preise, g)
            folge = BQ.schlechteste_folge(j, m, cap)
            assert _quote([k for k in range(m - 1, -1, -1) for _ in range(folge[k])], g, preise, cap) == pytest.approx(q)


def test_los_zusage_gegen_alle_anzahlen():
    for preise, cap in (((1.0, 0.5), 4), ((1.0, 0.25), 3), ((1.0, 0.75, 0.5, 0.25), 3), ((1.0, 0.6, 0.3), 5)):
        m = len(preise)
        los = BQ.los_grenzen(preise, cap)
        assert sum(w for w, _ in los) == pytest.approx(1.0)
        mittel_grenze = [sum(w * g[i] for w, g in los) for i in range(m)]
        assert mittel_grenze == pytest.approx(BQ.grenzen_stetig(preise, cap))
        exakt = min(sum(w * _quote([k for k in range(m - 1, -1, -1) for _ in range(a[k])], g, preise, cap) for w, g in los)
                    for a in product(range(cap + 1), repeat=m))
        assert exakt == pytest.approx(BQ.zusage_los(preise, cap))
        assert exakt == pytest.approx(BQ.zusage_stetig(preise))            # das gemeinsame Los erreicht den stetigen Wert


def test_keine_ganze_grenze_liegt_ueber_der_stetigen_zusage():
    rng = snv_rng.SplitMix64(17)
    for _ in range(200):
        m = 2 + rng.below(3)
        cap = 2 + rng.below(7)
        preise = (1.0,) + tuple(sorted((0.05 + 0.9 * rng.random() for _ in range(m - 1)), reverse=True))
        beste = max(BQ.zusage([cap, *rest], preise, cap)[0] for rest in product(range(cap + 1), repeat=m - 1)
                    if list(rest) == sorted(rest, reverse=True))
        assert beste <= BQ.zusage_stetig(preise) + 1e-9


def test_stetige_grenze_ist_die_beste_der_feinen_suche():
    """Zwei Preise, teilbare Plätze: keine Grenze auf einem feinen Raster hat eine höhere Zusage als 1 / (2 - r)."""
    for r in (0.1, 0.25, 0.5, 0.9):
        werte = [BQ.zusage([1.0, b], (1.0, r), 1.0)[0] for b in np.linspace(0, 1, 2001)]
        assert max(werte) <= 1 / (2 - r) + 1e-9 and max(werte) == pytest.approx(1 / (2 - r), abs=1e-3)


# --- Erlöse, Nachführen -------------------------------------------------------------------------------------------------------------------------

def test_vektorisierte_erloese_gegen_platzweises_buchen():
    rng = snv_rng.SplitMix64(23)
    for _ in range(200):
        m = 2 + rng.below(3)
        cap = rng.below(7)
        preise = sorted((100 + 900 * rng.random() for _ in range(m)), reverse=True)
        d = [rng.below(7) for _ in range(m)]
        y = sorted(rng.below(cap + 1) for _ in range(m - 1))
        assert float(O.erloese(preise, y, np.array(d), cap)) == pytest.approx(_buchen(preise, d, cap, y, "schwelle"))
        assert float(O.erloese(preise, y, np.array(d), cap)) == pytest.approx(_buchen(preise, d, cap, y, "grenzen"))
        beste = sum(sorted((p for p, k in zip(preise, d) for _ in range(k)), reverse=True)[:cap])
        assert float(O.erloese_vorwissen(preise, np.array(d), cap)) == pytest.approx(beste)


def test_nachfuehren_pendelt_um_littlewood():
    """Zwei Klassen, stationär: mit abnehmender Schrittweite liegt theta am Ende um das Niveau, bei dem P(D1 >= y) = r wechselt."""
    pmf = np.array([0.05, 0.05, 0.1, 0.1, 0.2, 0.2, 0.1, 0.1, 0.05, 0.05])
    r = 0.45
    ziel = R.littlewood(pmf, 1.0, r)                       # P(D1 >= 5) = 0,5 > 0,45 > P(D1 >= 6) = 0,3
    assert ziel == 5
    D1 = np.searchsorted(np.cumsum(pmf), snv_rng.uniform_block(1, 20000 * 50), side="right").reshape(20000, 50)
    los = snv_rng.uniform_block(2, 20000 * 50).reshape(20000, 50, 1)
    theta = np.zeros((50, 1))
    folge = N.schritt_a_durch_k_plus_b(20, 10)
    for k in range(20000):
        _, theta = N.abfahrt_nachfuehren(theta, np.array([r]), D1[k][:, None], los[k], folge(k + 1), 9.0)
    # Rundung per Los: P(Ereignis) = (1 - a) P(D1 >= 5) + a P(D1 >= 6) = r liegt bei a = (0,5 - 0,45) / 0,2 = 0,25 über 5
    assert float(np.median(theta)) == pytest.approx(5.25, abs=0.1)
    assert abs(float(np.median(theta)) - ziel) < 1.0


def test_sprung_zaehlt_wie_die_einzelrechnung():
    a = O.welt(5, 2, 0.5, 0.5, 1.0, 0.4)
    s = O.sprung(a, 2.0, 20, "standard", "grenze", 3, folgen=7, danach=10, fenster=5)
    q = BQ.zusage(BQ.ganze_grenzen(a.preise, a.C), a.preise, a.C)[0]
    assert s.q == q and s.gesamt == 30 * 7
    assert s.unter["feste Grenze"] == 0                 # die feste Grenze fällt nie unter ihre Zusage
    assert s.unter["Nachführen"] == int(np.sum(s.quote["Nachführen"] < q - 1e-9))
    assert s.nach["Nachführen"] == pytest.approx(float(s.erloes["Nachführen"][20:25].mean()))
