"""Eigenschaften, Randfälle und Zweige (jede Wahl der App ändert irgendwo etwas)."""

import numpy as np
import pytest

import snv_bq as BQ
import snv_constants as C
import snv_dp as DP
import snv_evaluation as E
import snv_nachfuehren as N
import snv_ohne as O
import snv_prognose as P
import snv_regeln as R
import snv_rng
import snv_visualization as VIS
import snv_welt as W


def _zufall(anzahl, seed=41):
    rng = snv_rng.SplitMix64(seed)
    return [W.zufallsaufgabe(rng) for _ in range(anzahl)]


# --- Eigenschaften -------------------------------------------------------------------------------------------------------------------------------

def test_keine_regel_ist_besser_als_die_dp_und_niveaus_fallen_in_der_dp_nicht():
    for a in _zufall(60):
        an = E.analysiere(a)
        for name, erg in an.richtig.items():
            assert erg.wert <= an.optimum.wert * (1 + 1e-9), name
            assert all(0 <= y <= a.C for y in erg.niveaus)
        assert list(an.optimum.niveaus) == sorted(an.optimum.niveaus)


def test_alle_preise_skalieren_aendert_nichts_an_den_niveaus():
    for a in _zufall(20, 42):
        b = W.Aufgabe(tuple(3.7 * p for p in a.preise), a.mittel, a.familie, a.streuung, a.C)
        x, y = E.analysiere(a), E.analysiere(b)
        for name in E.REGELN:
            assert x.richtig[name].niveaus == y.richtig[name].niveaus
            assert x.richtig[name].verlust == pytest.approx(y.richtig[name].verlust, abs=1e-9)
        assert y.optimum.wert == pytest.approx(3.7 * x.optimum.wert)


def test_mehr_plaetze_heben_den_wert_und_senken_den_bid_price():
    for a in _zufall(15, 43):
        erg = DP.loese(a.preise, W.pmfs(a), a.C)
        letzte = erg.werte[-1]
        zuwachs = np.diff(letzte)
        assert (zuwachs >= -1e-7).all() and (np.diff(zuwachs) <= 1e-7).all()


def test_feste_grenze_faellt_auf_keiner_folge_unter_ihre_zusage():
    rng = snv_rng.SplitMix64(44)
    for _ in range(300):
        m = 2 + rng.below(3)
        cap = 1 + rng.below(30)
        preise = (1.0,) + tuple(sorted((0.05 + 0.9 * rng.random() for _ in range(m - 1)), reverse=True))
        g = BQ.ganze_grenzen(preise, cap)
        folge = [rng.below(m) for _ in range(rng.below(3 * cap + 1))]
        assert BQ.quote_der_folge(folge, g, preise, cap) >= BQ.zusage(g, preise, cap)[0] - 1e-9


# --- Randfälle ------------------------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("key", list(W.AUFGABEN))
@pytest.mark.parametrize("cap", [C.C_MIN, 2, C.C_MAX])
def test_alle_aufgaben_an_den_kapazitaetsgrenzen(key, cap):
    for fehler in (C.FEHLER_MIN, 0, C.FEHLER_MAX):
        a = W.aufgabe(key, cap)
        an = E.analysiere(a, P.faktoren_gemeinsam(a.n, fehler))
        assert all(r.verlust >= -1e-9 and all(0 <= y <= cap for y in r.niveaus) for r in an.geglaubt.values())


def test_kapazitaet_null_und_keine_nachfrage():
    erg = DP.loese((1000.0, 400.0), [np.array([1.0]), np.array([1.0])], 0)
    assert erg.wert == 0.0 and erg.niveaus == (0,) and DP.verlust_prozent(0.0, 0.0) == 0.0
    erg = DP.loese((1000.0, 400.0), [np.array([1.0]), np.array([0.0, 1.0])], 3)
    assert erg.niveaus == (0,) and erg.wert == pytest.approx(400)


def test_gleiche_preise_schuetzen_nichts():
    pm = [np.array([0.2, 0.3, 0.5]), np.array([0.1, 0.4, 0.5])]
    assert DP.loese((500.0, 500.0), pm, 3).niveaus == (0,)


def test_niveaus_ueber_der_kapazitaet_werden_begrenzt():
    mom = [(500.0, 100.0), (5.0, 5.0)]
    assert R.emsr_b((1000.0, 100.0), mom, 20) == [20] and R.emsr_a((1000.0, 100.0), mom, 20) == [20]


@pytest.mark.parametrize("cap", [C.O_C_MIN, 2, C.O_C_MAX])
@pytest.mark.parametrize("m", [2, 3, 4])
def test_ohne_prognose_an_den_reglergrenzen(cap, m):
    for rmin in (C.O_RMIN[0] / 100, C.O_RMIN[1] / 100):
        a = O.welt(cap, m, rmin, C.O_MU_TEUER[0], C.O_MU_BILLIG[1], C.O_CV[1])
        z = O.zusage_rechnen(a.preise, cap)
        assert 0 <= z.arten["abgerundet"][1] <= z.stetig + 1e-9 and z.arten["gerundet"][1] <= z.stetig + 1e-9
        assert z.los == pytest.approx(z.stetig)
        for start in C.STARTS:
            v = O.verlauf(a, start, 10, 1, folgen=5)
            assert all(((w >= 0) & (w <= cap)).all() for w in v.wege.values())


def test_theta_bleibt_an_den_raendern():
    theta = np.array([0.0, 10.0])
    for ereignis in (False, True):
        neu = N.lernschritt(theta, np.array([0.5, 0.5]), np.array([ereignis, ereignis]), 1e6, 10)
        assert list(neu) == ([10.0, 10.0] if ereignis else [0.0, 0.0])


def test_segmente_zerlegen_die_kapazitaet():
    assert VIS.segmente((5, 16), 20) == [5, 11, 4]
    assert VIS.segmente((16, 5), 20) == [16, 0, 4]            # fallende Niveaus zählen als 0 Plätze
    assert VIS.segmente((0, 0), 7) == [0, 0, 7] and VIS.segmente((9, 30), 20) == [9, 11, 0]


# --- Zweige -----------------------------------------------------------------------------------------------------------------------------------------

def test_emsr_a_und_b_unterscheiden_sich():
    an = E.analysiere(W.aufgabe("vier", 124))
    assert an.richtig["EMSR-a"].niveaus != an.richtig["EMSR-b"].niveaus != an.richtig["Exakte DP"].niveaus


def test_prognosefehler_aendert_die_niveaus_und_der_zufaellige_haengt_am_seed():
    a = W.aufgabe("drei", 20)
    ohne = E.analysiere(a)
    assert E.analysiere(a, P.faktoren_gemeinsam(3, -20)).geglaubt["Exakte DP"].niveaus != ohne.optimum.niveaus
    assert E.analysiere(a, P.faktoren_gemeinsam(3, 0)).geglaubt is not None
    assert P.faktoren_gemeinsam(3, 25) == (1.25, 1.25, 1.25)
    f7, f8 = P.faktoren_zufaellig(3, 7), P.faktoren_zufaellig(3, 8)
    assert f7 != f8 and f7 == P.faktoren_zufaellig(3, 7) and len(set(f7)) == 3 and min(f7) > 0


def test_jede_verteilungsfamilie_gibt_andere_niveaus():
    niveaus = set()
    for familie, streuung in (("poisson", 0.0), ("negbin", 4.0), ("normal", 0.6)):
        a = W.Aufgabe((1000.0, 300.0), (20.0, 40.0), familie, (streuung, streuung), 50)
        niveaus.add(E.analysiere(a).optimum.niveaus)
    assert len(niveaus) == 3


def test_rundungsarten_unterscheiden_sich():
    assert BQ.ganze_grenzen((1.0, 0.25), 4, "gerundet") != BQ.ganze_grenzen((1.0, 0.25), 4, "aufgerundet") or \
        BQ.ganze_grenzen((1.0, 0.25), 4, "gerundet") != BQ.ganze_grenzen((1.0, 0.25), 4, "abgerundet")
    assert len({tuple(BQ.ganze_grenzen((1.0, 0.25), 3, art)) for art in ("gerundet", "abgerundet")}) == 2


def test_startwerte_schrittfolgen_und_seed_aendern_den_verlauf():
    a = O.welt(40, 2, 0.5, 0.4, 0.9, 0.35)
    v = {s: O.verlauf(a, s, 30, 35, folgen=10) for s in C.STARTS}
    assert len({float(v[s].summen["standard"][-1]) for s in v}) == 3
    assert not np.array_equal(v["grenze"].summen["standard"], v["grenze"].summen["abgestimmt"])
    assert v["grenze"].bq[-1] == v["ohne"].bq[-1]               # die feste Grenze hängt nicht am Start
    assert not np.array_equal(v["grenze"].summen["standard"], O.verlauf(a, "grenze", 30, 36, folgen=10).summen["standard"])
    wiederholt = O.verlauf(a, "grenze", 30, 35, folgen=10)
    assert np.array_equal(v["grenze"].summen["standard"], wiederholt.summen["standard"])


def test_sprung_und_konstanter_schritt_aendern_das_ergebnis():
    a = O.welt(40, 2, 0.5, 0.4, 0.9, 0.35)
    ohne = O.sprung(a, 1.0, 40, "standard", "grenze", 35, folgen=10, danach=20, fenster=10)
    mit = O.sprung(a, 2.0, 40, "standard", "grenze", 35, folgen=10, danach=20, fenster=10)
    konstant = O.sprung(a, 2.0, 40, "konstant", "grenze", 35, folgen=10, danach=20, fenster=10)
    assert ohne.nach["feste Grenze"] != mit.nach["feste Grenze"]
    assert mit.nach["Nachführen"] != konstant.nach["Nachführen"] and konstant.name.startswith("konstanter Schritt")
    assert np.array_equal(ohne.quote["feste Grenze"][:40], mit.quote["feste Grenze"][:40])   # vor dem Sprung dieselben Folgen


def test_gegenfolge_haengt_an_der_zahl_der_leeren_abfahrten():
    a = O.welt(30, 2, 0.5, 0.4, 0.9, 0.35)
    assert O.gegenfolge(a, "abgestimmt", "grenze", 1).theta != O.gegenfolge(a, "abgestimmt", "grenze", 5).theta


def test_histogramm_filtert_nach_klassen_und_familie():
    zeilen = [[3, 20, "poisson", 0.5, 0.0, 0.0], [3, 20, "normal", 1.5, 0.0, 0.0], [4, 20, "poisson", 0.1, 0.0, 0.0]]
    assert E.histogramm_auswahl(zeilen, None, None)["m"] == 3 and E.histogramm_auswahl(zeilen, 3, None)["unter"] == 1
    h = E.histogramm_auswahl(zeilen, 3, "normal")
    assert (h["m"], h["unter"], h["max"]) == (1, 0, 1.5)
    assert E.histogramm_auswahl(zeilen, 6, None) == {"werte": [], "m": 0, "unter": 0, "max": 0.0, "median": 0.0, "p95": 0.0}


def test_falle_misst_den_mittelpreis_und_das_zuviel():
    f = E.falle(265, 265, 0.6)
    # Gewichtet mit den Mitteln der Verteilungen, mit denen die Regel rechnet (Stutzen bei null hebt das Mittel der zweiten Klasse).
    mittel = [float(sum(k * p for k, p in enumerate(pm))) for pm in W.pmfs(W.gleiche_preise(265, 265, 0.6))[:2]]
    assert f["mittelpreis"] == pytest.approx((1000 * mittel[0] + 265 * mittel[1]) / sum(mittel))
    assert f["mittelpreis"] == pytest.approx(391.32, abs=0.005)
    assert f["zuviel"] == f["analyse"].richtig["EMSR-b"].niveaus[1] - f["analyse"].optimum.niveaus[1] > 0


def test_platzwert_ist_p1_mal_der_wahrscheinlichkeit():
    d = E.platzwert(0.4, 10.0, 1.0, 20)
    import snv_verteilung as V

    pmf = V.poisson(10.0)
    assert list(d["wert"]) == pytest.approx([1000 * pmf[x:].sum() for x in range(1, 21)])
    assert d["y"] == max(x for x in range(1, 21) if 1000 * pmf[x:].sum() > 400)


# --- Feste Sätze neben beweglichen Reglern ----------------------------------------------------------------------------------------------------------

def test_satz_zur_gleichen_streuung_ueber_das_preisraster():
    """Der Deutungssatz steht nur dort, wo die drei Verluste wirklich streng wachsen und der größte mindestens 0,5 % ist."""
    mit = ohne = 0
    for p2 in range(C.E4_P2[0], C.E4_P2[1] + 1, 15):
        for p3 in range(C.E4_P3[0], C.E4_P3[1] + 1, 5):
            g = [E.analysiere(W.gleiche_preise(p2, p3, cv=(c, c, c))).richtig["EMSR-b"].verlust for c in (0.15, 0.3, 0.6)]
            deutet = "größer als" in E.text_gleiche_streuung(g)
            assert deutet == (g[0] < g[1] < g[2] and g[2] >= 0.5), (p2, p3, g)
            mit += deutet
            ohne += not deutet
    assert mit > 0 and ohne > mit
