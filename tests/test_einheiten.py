"""Kleine Einheiten an Mini-Instanzen mit Handrechnung: DP, Regeln, feste Grenzen, Nachführen, Verteilungen, Zufall."""

import math

import numpy as np
import pytest

import snv_bq as BQ
import snv_dp as DP
import snv_nachfuehren as N
import snv_ohne as O
import snv_regeln as R
import snv_rng
import snv_verteilung as V
import snv_welt as W
from snv_format import plaetze, z

NIVEAUS_MU = (17.3, 45.1, 73.6, 19.8)
NIVEAUS_SD = (5.8, 15.0, 17.4, 6.6)
PREISE_LIT = (1050.0, 567.0, 527.0, 350.0)


# --- DP -----------------------------------------------------------------------------------------------------------------------------------------

def test_erloes_je_schutzniveau_der_mini_instanz(mini):
    preise, pmfs, cap = mini
    assert [DP.wert_der_niveaus(preise, pmfs, cap, [y]) for y in range(5)] == pytest.approx([1825, 2000, 2050, 1900, 1500])
    erg = DP.loese(preise, pmfs, cap)
    assert erg.niveaus == (2,) and erg.wert == pytest.approx(2050)
    assert DP.verlust_prozent(erg.wert, 1825.0) == pytest.approx(10.9756, abs=1e-4)


def test_grenzwerte_der_plaetze_und_bid_price(mini):
    preise, pmfs, cap = mini
    erg = DP.loese(preise, pmfs, cap)
    teuer = erg.werte[0]                       # Wert für die teure Klasse allein: Zuwächse 750, 500, 250, 0
    assert [DP.bid_price(teuer, x) for x in range(1, 5)] == pytest.approx([750, 500, 250, 0])
    assert DP.bid_price(teuer, 0) == 0.0 and DP.bid_price(teuer, 5) == 0.0


def test_kappe_legt_die_masse_oberhalb_auf_c():
    assert DP.kappe([0.1, 0.2, 0.3, 0.4], 2) == pytest.approx([0.1, 0.2, 0.7])
    assert DP.kappe([1.0], 3) == pytest.approx([1, 0, 0, 0])


def test_eine_klasse_eine_stufe():
    # C = 2, eine Klasse zu 10, Nachfrage 0 oder 3 je zur Hälfte, ein Platz ist geschützt: höchstens ein Verkauf
    V0 = np.zeros(3)
    assert DP.stufe(V0, 10.0, [0.5, 0, 0, 0.5], 1) == pytest.approx([0, 0, 5])


def test_dp_prueft_die_eingaben(mini):
    preise, pmfs, cap = mini
    with pytest.raises(ValueError):
        DP.loese((400.0, 1000.0), pmfs, cap)          # steigende Preise
    with pytest.raises(ValueError):
        DP.loese(preise, pmfs[:1], cap)
    with pytest.raises(ValueError):
        DP.wert_der_niveaus(preise, pmfs, cap, [1, 2])


# --- Regeln -------------------------------------------------------------------------------------------------------------------------------------

def test_littlewood_mini_und_gleichstand():
    d1 = [0.25, 0.25, 0.25, 0.25]                     # P(D1 >= 1, 2, 3) = 0,75, 0,5, 0,25
    assert R.littlewood(d1, 1000, 400) == 2
    assert R.littlewood(d1, 1000, 500) == 1           # Gleichstand bei y = 2: nur "größer" schützt
    assert R.littlewood(d1, 1000, 1000) == 0
    assert R.littlewood(d1, 1000, 0) == 3
    assert R.littlewood(d1, 1000, 0, C=2) == 2
    assert R.littlewood([0.5, 0.5], 1000, 400) == 1   # falscher Glaube der Mini-Instanz


def test_littlewood_stichprobe_ist_littlewood_auf_den_haeufigkeiten():
    assert R.littlewood_stichprobe([0, 1, 2, 3], 1000, 400) == 2
    with pytest.raises(ValueError):
        R.littlewood_stichprobe([], 1000, 400)


def test_momente():
    assert R.momente([0.25, 0.25, 0.25, 0.25]) == pytest.approx((1.5, 1.25))


def test_emsr_stetig_der_literaturaufgabe():
    mom = [(m, s * s) for m, s in zip(NIVEAUS_MU, NIVEAUS_SD)]
    b = [R.emsr_b_stetig(PREISE_LIT, mom, j) for j in range(3)]
    assert [x[0] for x in b] == pytest.approx([16.72, 51.46, 131.41], abs=0.01)
    assert b[1][1:3] == pytest.approx((62.4, 16.08), abs=0.01) and b[1][3] == pytest.approx(700.9, abs=0.05)
    assert b[2][1] == pytest.approx(136.0) and b[2][3] == pytest.approx(606.8, abs=0.05)
    assert R.emsr_a_stetig(PREISE_LIT, mom, 1) == pytest.approx(40.28, abs=0.02)
    assert R.emsr_a_stetig(PREISE_LIT, mom, 0) == pytest.approx(b[0][0])      # eine höhere Klasse: dieselbe Formel


def test_ganze_plaetze_runden_halbe_aufwaerts_und_begrenzen():
    assert [R.ganze_plaetze(v, 10) for v in (-3.0, 0.49, 0.5, 2.5, 3.5, 9.6, 12.0, math.inf)] == [0, 0, 1, 3, 4, 10, 10, 10]


def test_gleiche_und_hoehere_preise_geben_kein_niveau():
    mom = [(10.0, 4.0), (10.0, 4.0)]
    assert R.emsr_b((100.0, 100.0), mom, 50) == [0] and R.emsr_a((100.0, 100.0), mom, 50) == [0]
    assert R.emsr_b((100.0, 0.0), mom, 50) == [50]                          # kostenlose Klasse: alles schützen
    assert R.emsr_b((100.0, 50.0), [(0.0, 0.0), (5.0, 1.0)], 50) == [0]      # keine teure Nachfrage


# --- Feste Grenzen --------------------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("r, soll", [(0.25, 4 / 7), (0.5, 2 / 3), (0.75, 4 / 5)])
def test_zwei_preise_zusage_1_durch_2_minus_r(r, soll):
    assert BQ.zusage_stetig((1.0, r)) == pytest.approx(soll)
    assert BQ.grenzen_stetig((1.0, r), 1)[1] == pytest.approx(soll)          # Buchungsgrenze der billigen Klasse = Zusage mal C


def test_vier_preise_niveaus_und_zusage():
    p = (1.0, 0.75, 0.5, 0.25)
    assert BQ.schutz_stetig(p, 100) == pytest.approx([12, 28, 52])
    assert BQ.zusage_stetig(p) == pytest.approx(12 / 25)
    assert BQ.ganze_grenzen(p, 3) == [3, 3, 2, 1]
    assert BQ.zusage(BQ.ganze_grenzen(p, 3), p, 3)[0] == pytest.approx(1 / 3)


def test_runden_und_abrunden_der_grenze():
    p = (1.0, 0.25)
    assert BQ.ganze_grenzen(p, 1) == [1, 1] and BQ.ganze_grenzen(p, 1, "abgerundet") == [1, 0]
    assert BQ.zusage([1, 1], p, 1)[0] == pytest.approx(0.25) and BQ.zusage([1, 0], p, 1)[0] == 0.0
    assert BQ.niveaus_aus_grenzen([9, 6], 9) == [3]
    assert BQ.zusage([3, 3], (1.0, 0.75), 3)[0] == pytest.approx(0.75)


def test_verkaeufe_und_vorwissen():
    # C = 4, Grenze 3 für die billige Klasse: erst 5 billige, dann 5 teure Anfragen
    assert BQ.verkaeufe([1] * 5 + [0] * 5, [4, 3], 4) == [1, 3]
    assert BQ.verkaeufe([0] * 5 + [1] * 5, [4, 3], 4) == [4, 0]
    assert BQ.erloes_vorwissen([5, 5], (1.0, 0.5), 4) == pytest.approx(4.0)
    assert BQ.erloes_vorwissen([1, 5], (1.0, 0.5), 4) == pytest.approx(2.5)
    assert BQ.quote_der_folge([], [4, 3], (1.0, 0.5), 4) == 1.0
    assert BQ.quote_der_folge([1] * 4 + [0] * 4, [4, 3], (1.0, 0.5), 4) == pytest.approx(5 / 8)
    assert BQ.schlechteste_folge(1, 3, 7) == [0, 7, 7]


def test_los_zwischen_zwei_grenzen_erreicht_den_stetigen_wert():
    p = (1.0, 0.5)
    los = BQ.los_grenzen(p, 4)                         # stetige Grenze 8/3: 2 mit 1/3, 3 mit 2/3
    assert {g[1]: w for w, g in los} == pytest.approx({2: 1 / 3, 3: 2 / 3})
    assert BQ.zusage_los(p, 4) == pytest.approx(2 / 3)
    assert BQ.zusage([4, 2], p, 4)[0] == pytest.approx(0.5)


def test_nachgerechnete_quote_an_der_klassengrenze():
    vier = (1.0, 0.75, 0.5, 0.25)
    assert BQ.nachgerechnete_quote(vier, 100, 3, 0, 0.0) == pytest.approx((12 / 25, 48))
    assert BQ.nachgerechnete_quote(vier, 100, 2, 0, 0.0) == pytest.approx((12 / 19, 1200 / 19))
    assert BQ.nachgerechnete_quote((1.0, 0.5), 9, 0, 4, 2.0)[1] == pytest.approx(5)


def test_folge_text_in_den_drei_faellen():
    assert O.folge_text(2, 3, 1) == "1 Anfrage der billigsten Klasse 3, sonst nichts."
    assert O.folge_text(0, 3, 5) == "je 5 Anfragen aller 3 Klassen, billig zuerst."
    assert O.folge_text(1, 3, 5) == "je 5 Anfragen der Klassen 3 bis 2, billig zuerst, teurere kommen nicht."


# --- Nachführen ----------------------------------------------------------------------------------------------------------------------------------

def test_lernschritt_hinauf_und_hinunter():
    assert N.lernschritt([3.0], [0.5], [True], 4.0, 10) == pytest.approx([5.0])
    assert N.lernschritt([5.0], [0.5], [False], 4.0, 10) == pytest.approx([3.0])
    assert N.lernschritt([9.0], [0.5], [True], 4.0, 10) == pytest.approx([10.0])        # oben begrenzt
    assert N.lernschritt([1.0], [0.5], [False], 4.0, 10) == pytest.approx([0.0])        # unten begrenzt


def test_verschachtelte_ereignisse_und_gleichstand():
    theta, r = np.array([5.0, 12.0]), np.array([0.6, 0.3])
    ev = N.ereignisse(theta, np.array([6, 5, 20]))
    assert list(ev) == [True, False]
    assert N.lernschritt(theta, r, ev, 2.0, 30) == pytest.approx([29 / 5, 57 / 5])
    assert list(N.ereignisse([5, 12], [5, 7, 0])) == [True, True]          # Gleichstand zählt
    assert list(N.ereignisse([5, 12], [4, 20, 0])) == [False, False]       # ohne Ereignis 1 kein Ereignis 2


def test_rundung_per_los_und_laufendes_maximum():
    assert list(N.runde_los([2.25, 2.25, 3.0], [0.2, 0.3, 0.0])) == [3, 2, 3]
    assert list(N.steuerniveaus([4, 2, 7])) == [4, 4, 7]


def test_eine_abfahrt_lost_prueft_und_fuehrt_nach():
    benutzt, neu = N.abfahrt_nachfuehren(np.array([2.5, 6.0]), np.array([0.6, 0.3]), np.array([3, 3, 9]), np.array([0.4, 0.9]), 1.0, 10)
    assert list(benutzt) == [3, 6]                    # 2,5 wird mit Los 0,4 aufgerundet
    assert neu == pytest.approx([2.9, 6.7])           # beide Ereignisse: 3 >= 3 und 6 >= 6


def test_schrittfolgen_und_ihre_namen():
    std = N.schritt_a_durch_k_plus_b(200, 10)
    assert std(1) == pytest.approx(200 / 11) and std.name == "Schritt 200/(k+10)"
    assert N.schritt_potenz(2.0, 0.5)(4) == pytest.approx(1.0)
    assert N.schritt_konstant(0.5)(99) == 0.5 and N.schritt_konstant(0.5).name == "konstanter Schritt 0,5"
    with pytest.raises(ValueError):
        std(0)
    with pytest.raises(ValueError):
        N.Schrittfolge("unbekannt", 1.0)(1)
    assert O.schrittfolge("abgestimmt", 100, 2).name == "Schritt C/(k+1)" and O.schrittfolge("abgestimmt", 100, 2)(1) == 50
    assert O.schrittfolge("konstant", 100, 2).name == "konstanter Schritt 0,1·C" and O.schrittfolge("konstant", 100, 4)(3) == 5
    assert O.schrittfolge("standard", 100, 2)(1) == pytest.approx(200 / 11)
    with pytest.raises(ValueError):
        O.schrittfolge("x", 1, 2)


def test_preisverhaeltnisse_zur_teuersten_klasse():
    assert N.preisverhaeltnisse((1000, 750, 250)) == pytest.approx([0.75, 0.25])


def test_gegenfolge_eine_abfahrt_ohne_teure_nachfrage():
    p, cap = (1.0, 0.5), 9
    assert BQ.schutz_stetig(p, cap) == pytest.approx([3])
    assert N.lernschritt([3.0], [0.5], [False], 200 / 11, cap) == pytest.approx([0.0])
    folge = [1] * 9 + [0] * 9
    assert BQ.quote_der_folge(folge, [9, 9], p, cap) == pytest.approx(0.5)
    assert BQ.quote_der_folge(folge, [9, 6], p, cap) == pytest.approx(2 / 3)
    g = O.gegenfolge(O.welt(9, 2, 0.5, 0.4, 0.9, 0.35), "standard", "grenze", 1)
    assert g.theta_start == pytest.approx((3.0,)) and g.theta == (0.0,)
    assert (g.quote_lern, g.quote_bq) == pytest.approx((0.5, 2 / 3))
    g2 = O.gegenfolge(O.welt(9, 2, 0.5, 0.4, 0.9, 0.35), "abgestimmt", "grenze", 1)   # Schritt 9/2: 3 - 2,25 = 0,75
    assert g2.theta == pytest.approx((0.75,)) and g2.quote_lern == pytest.approx(0.25 * 0.5 + 0.75 * 5 / 9)


# --- Erlöse und Kennzahlen -------------------------------------------------------------------------------------------------------------------------

def test_erloese_billig_zuerst_und_bei_vorwissen():
    D = np.array([[3, 4], [0, 9]])                     # (teuer, billig)
    assert O.erloese((1000, 400), [2], D, 4) == pytest.approx([2800, 800])   # 2 billige + 2 teure; 2 billige, keine teure
    assert O.erloese_vorwissen((1000, 400), D, 4) == pytest.approx([3400, 1600])


def test_ertragssumme_und_erste_dauerhaft_vorn():
    e = np.array([[90.0, 110.0], [100.0, 100.0]])
    e_opt = np.full((2, 2), 110.0)
    assert O.ertragssumme(e, e_opt, 100.0) == pytest.approx([90.0, 90.0])
    assert O.erste_dauerhaft_vorn(np.array([1.0, 3.0, 2.0, 3.0]), np.array([2.0, 2.0, 2.0, 2.0])) == 2
    assert O.erste_dauerhaft_vorn(np.array([3.0, 1.0]), np.array([2.0, 2.0])) is None
    assert O.erste_dauerhaft_vorn(np.array([3.0, 3.0]), np.array([2.0, 2.0])) == 1


def test_welt_der_ansicht_ohne_prognose():
    a = O.welt(100, 4, 0.25, 0.4, 0.9, 0.35)
    assert a.preise == pytest.approx((1000, 750, 500, 250)) and a.mittel == pytest.approx((40, 30, 30, 30)) and a.C == 100


def test_startwerte():
    assert O.startwert("grenze", (1.0, 0.5), 9) == pytest.approx([3])
    assert list(O.startwert("ohne", (1.0, 0.5), 9)) == [0] and list(O.startwert("alles", (1.0, 0.5), 9)) == [9]
    with pytest.raises(ValueError):
        O.startwert("x", (1.0, 0.5), 9)


# --- Verteilungen und Zufall ---------------------------------------------------------------------------------------------------------------------

def test_verteilungen_summieren_zu_eins_und_haben_die_momente():
    for pmf, mittel, var in ((V.poisson(7.0), 7.0, 7.0), (V.negbin(10.0, 3.0), 10.0, 30.0), (V.normal_gerundet(100.0, 10.0), 100.0, 100.0 + 1 / 12)):
        assert pmf.min() >= -1e-15 and pmf.sum() == pytest.approx(1.0)
        m, v = R.momente(pmf)
        assert m == pytest.approx(mittel, rel=1e-6) and v == pytest.approx(var, rel=1e-4)
    assert V.poisson(1.0)[:3] == pytest.approx([math.exp(-1), math.exp(-1), math.exp(-1) / 2])


def test_verteilungen_in_den_randfaellen():
    assert list(V.poisson(0.0)) == [1.0] and list(V.negbin(0.0, 3.0)) == [1.0]
    assert V.negbin(5.0, 1.0) == pytest.approx(V.poisson(5.0))
    assert list(V.normal_gerundet(2.5, 0.0)) == [0, 0, 0, 1]
    p = V.normal_gerundet(1.0, 3.0)                    # Masse unter 0 liegt auf 0
    assert p[0] == pytest.approx(0.5 * (1 + math.erf((0.5 - 1.0) / (3.0 * math.sqrt(2)))))
    with pytest.raises(ValueError):
        V.baue("x", 1.0)


def test_ziehe_ist_die_inverse_der_verteilungsfunktion():
    pmf = np.array([0.25, 0.0, 0.5, 0.25])
    assert list(V.ziehe(pmf, np.array([0.0, 0.24, 0.25, 0.74, 0.75, 0.999999]))) == [0, 0, 2, 2, 3, 3]


def test_uniform_block_liefert_den_strom_von_splitmix64():
    for seed in (0, 1, 35, 999999, 2**63 + 5):
        g = snv_rng.SplitMix64(seed)
        assert list(snv_rng.uniform_block(seed, 50)) == [g.random() for _ in range(50)], seed


def test_splitmix64_bekannte_erste_ausgabe():
    g = snv_rng.SplitMix64(0)                          # Referenzwert der Veröffentlichung: 0xE220A8397B1DCDAF
    assert g.random() == (0xE220A8397B1DCDAF >> 11) / 2.0**53


def test_zahlformat():
    assert z(1234.56) == "1.234,6" and z(-0.5, 2) == "-0,50" and z(7, 0) == "7"
    assert plaetze(1) == "1 Platz" and plaetze(0) == "0 Plätze" and plaetze(200) == "200 Plätze"


def test_aufgaben_und_zufallsaufgaben_liegen_in_ihren_bereichen():
    for key in W.AUFGABEN:
        a = W.aufgabe(key)
        assert list(a.preise) == sorted(a.preise, reverse=True) and a.n == len(a.mittel) == len(a.streuung)
        assert W.aufgabe(key, 7).C == 7
    rng = snv_rng.SplitMix64(5)
    for _ in range(100):
        a = W.zufallsaufgabe(rng)
        assert 3 <= a.n <= 6 and 20 <= a.C <= 200 and 0.7 - 1e-9 <= sum(a.mittel) / a.C <= 2.0 + 1e-9
        assert a.preise[0] == 1000 and all(150 - 1e-6 <= p <= 950 + 1e-6 for p in a.preise[1:])
    for m in (2, 4):
        for _ in range(100):
            a = W.zufallsaufgabe_reiter(rng, m)
            assert a.n == m and (10 if m == 2 else 20) <= a.C <= 100 and all(0.15 <= s <= 0.7 for s in a.streuung)
            assert list(a.preise) == sorted(a.preise, reverse=True)
