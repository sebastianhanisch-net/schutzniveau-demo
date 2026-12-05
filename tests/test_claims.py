"""Jede Zahl aus README und App: neu gerechnet (feste Aufgaben) bzw. aus den eingefrorenen Rastern, die hier stichprobenweise oder ganz neu gerechnet
werden (plattformabhängige Werte als Bänder; vollständig: tools/snv_make_tables.py --check). Keine Laufzeit-Schwellen."""

import importlib.util
import json
from itertools import combinations_with_replacement
from pathlib import Path

import pytest

import snv_bq as BQ
import snv_constants as C
import snv_evaluation as E
import snv_ohne as O
import snv_prognose as P
import snv_rng
import snv_welt as W
from snv_format import z

ROOT = Path(__file__).resolve().parent.parent
TAB = json.loads((ROOT / "snv_tabellen.json").read_text(encoding="utf-8"))
README = (ROOT / "README.md").read_text(encoding="utf-8")
APP = (ROOT / "app.py").read_text(encoding="utf-8")

_spec = importlib.util.spec_from_file_location("snv_make_tables", ROOT / "tools" / "snv_make_tables.py")
MT = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(MT)

S1, S2 = (str(s) for s in MT.SEEDS_MIT)


def steht(*teile):
    for t in teile:
        assert t in README, t


def nah(neu, alt):
    abweichungen = MT.gleich(alt, json.loads(json.dumps(neu)))
    assert not abweichungen, abweichungen[:10]


# --- Raster „mit Prognose“ ------------------------------------------------------------------------------------------------------------------------

def test_raster_ist_reproduzierbar_in_der_stichprobe():
    for seed in MT.SEEDS_MIT:
        neu = MT.raster_mit(seed, 120)["zeilen"]
        nah(neu, TAB["mit"][str(seed)]["zeilen"][:120])


def test_raster_zusammenfassungen_passen_zu_den_zeilen():
    for s in (S1, S2):
        zeilen = TAB["mit"][s]["zeilen"]
        assert len(zeilen) == MT.N_MIT
        for name, spalte in (("emsr_b", 3), ("emsr_a", 4), ("ohne", 5)):
            neu = E.zusammenfassung([r[spalte] for r in zeilen])
            for k, v in TAB["mit"][s]["regeln"][name].items():
                assert neu[k] == pytest.approx(v, abs=2e-3), (s, name, k)


def test_raster_emsr():
    r1, r2 = TAB["mit"][S1]["regeln"], TAB["mit"][S2]["regeln"]
    unter = r1["emsr_b"]["unter1"] + r2["emsr_b"]["unter1"]
    assert min(r1["emsr_b"]["unter1"], r2["emsr_b"]["unter1"]) >= 0.99 * MT.N_MIT          # vorab festgelegtes Kriterium
    steht(f"In {unter:.0f} von 3000 Zufallsaufgaben unter 1 % Verlust")
    steht(f"Median {z(r1['emsr_b']['median'], 3)} / {z(r2['emsr_b']['median'], 3)} %")
    steht(f"95-%-Wert {z(r1['emsr_b']['p95'], 2)} / {z(r2['emsr_b']['p95'], 2)} %")
    steht(f"schlechteste {z(r1['emsr_b']['max'], 2)} / {z(r2['emsr_b']['max'], 2)} %")
    steht(f"Unter 1 % in {r1['emsr_a']['unter1']:.0f} / {r2['emsr_a']['unter1']:.0f} von je 1500",
          f"Median {z(r1['emsr_a']['median'], 3)} / {z(r2['emsr_a']['median'], 3)} %",
          f"95-%-Wert {z(r1['emsr_a']['p95'], 2)} / {z(r2['emsr_a']['p95'], 2)} %, schlechteste {z(r1['emsr_a']['max'], 2)} / {z(r2['emsr_a']['max'], 2)} %")
    h = E.histogramm_auswahl(TAB["mit"][S1]["zeilen"] + TAB["mit"][S2]["zeilen"], None, None)
    assert (h["unter"], h["m"]) == (unter, 3000)


def test_raster_prognosefehler():
    f = [TAB["mit"][s]["fehler"] for s in (S1, S2)]
    teurer = [TAB["mit"][s]["regel_teurer"] for s in (S1, S2)]

    def med(*arten):
        return [x[e]["dp"]["median"] for x in f for e in arten]

    assert z(min(med("+20", "-20")), 1) == "1,6" and z(max(med("+20", "-20")), 1) == "2,0"
    assert all(z(v, 1) == "0,1" for v in med("+5", "-5"))
    assert z(min(med("+10", "-10")), 2) == "0,43" and z(max(med("+10", "-10")), 2) == "0,49"
    assert z(min(med("+30", "-30")), 1) == "3,3" and z(max(med("+30", "-30")), 1) == "4,4"
    steht("Median 1,6 bis 2,0 %", "bei 5 % Fehler etwa 0,1 %, bei 10 % 0,43 bis 0,49 %, bei 30 % 3,3 bis 4,4 %")
    spannen = {}
    for p in (5, 10, 20, 30):
        werte = [t[e] for t in teurer for e in (f"+{p}", f"-{p}")]
        spannen[p] = f"{min(werte)} bis {max(werte)}"
    steht(f"bei 5 % {spannen[5]}, bei 10 % {spannen[10]}, bei 20 % {spannen[20]}, bei 30 % {spannen[30]}")
    steht(f"Median {z(f[0]['zufall']['dp']['median'], 2)} / {z(f[1]['zufall']['dp']['median'], 2)} %, 95-%-Wert "
          f"{z(f[0]['zufall']['dp']['p95'], 1)} / {z(f[1]['zufall']['dp']['p95'], 1)} %; in {teurer[0]['zufall']} / {teurer[1]['zufall']} Aufgaben")


# --- Feste Aufgaben --------------------------------------------------------------------------------------------------------------------------------

def test_falle():
    a = W.aufgabe("gleich", 60)
    an = E.analysiere(a)
    assert an.richtig["EMSR-b"].verlust == pytest.approx(6.936, abs=0.002) and an.richtig["EMSR-a"].verlust == pytest.approx(0.0, abs=1e-3)
    minus = E.analysiere(a, P.faktoren_gemeinsam(3, -20)).geglaubt["Exakte DP"].verlust
    plus = E.analysiere(a, P.faktoren_gemeinsam(3, 20)).geglaubt["Exakte DP"].verlust
    assert max(minus, plus) < an.richtig["EMSR-b"].verlust
    steht(f"EMSR-b verliert {z(an.richtig['EMSR-b'].verlust, 2)} %", f"({z(minus, 2)} und {z(plus, 2)} %)")
    gleich = [E.analysiere(W.gleiche_preise(cv=(c, c, c))).richtig["EMSR-b"].verlust for c in (0.15, 0.3, 0.6)]
    steht(f"(Variationskoeffizient 0,15 / 0,3 / 0,6) bei denselben Preisen: {z(gleich[0], 2)} / {z(gleich[1], 2)} / {z(gleich[2], 2)} % Verlust",
          f"({z(gleich[2], 2)} % bei Variationskoeffizient 0,6)")
    assert E.analysiere(W.gleiche_preise(p3=180)).richtig["EMSR-b"].verlust < 0.1


def test_suche():
    for key, nachbar in (("gleich_erlaubt", 1.0), ("nachbar_0_7", 0.7)):
        r = TAB["suche"][key]
        x = r["parameter"]
        preise = (1000.0, 1000.0 * x[0], 1000.0 * x[0] * x[1])
        a = W.Aufgabe(preise, tuple(x[2:5]), "normal", tuple(x[5:8]), 60)
        assert E.analysiere(a).richtig["EMSR-b"].verlust == pytest.approx(r["max_verlust"], abs=0.05)     # der Fund selbst, neu gerechnet
        assert x[1] <= nachbar + 1e-9 and 0.15 <= x[0] <= 0.6 and all(0.1 <= v <= 0.8 for v in x[5:8])
    a, b = TAB["suche"]["gleich_erlaubt"]["max_verlust"], TAB["suche"]["nachbar_0_7"]["max_verlust"]
    assert a > 6.94 and b > 1.9
    steht(f"Bis {z(a, 1)} %", f"noch {z(b, 1)} %", f"fand bis {z(a, 1)} %", f"noch {z(b, 1)} %")


def test_beispielaufgaben():
    drei = E.analysiere(W.aufgabe("drei"))
    assert drei.optimum.niveaus == drei.richtig["EMSR-a"].niveaus == drei.richtig["EMSR-b"].niveaus == (5, 16)
    falsch = E.analysiere(W.aufgabe("drei"), P.faktoren_gemeinsam(3, -20)).geglaubt
    assert len({round(falsch[k].verlust, 6) for k in ("Exakte DP", "EMSR-a", "EMSR-b")}) == 1
    steht(f"(5 und 16); ohne Schutz gingen {z(drei.richtig['Ohne Schutz'].verlust, 1)} % verloren; Mittel 20 % zu niedrig: {z(falsch['Exakte DP'].verlust, 2)} % bei allen drei")
    knapp, reich = E.analysiere(W.aufgabe("vier", 124)).richtig, E.analysiere(W.aufgabe("vier", 164)).richtig
    assert knapp["Exakte DP"].niveaus == (17, 44, 124) and reich["Exakte DP"].niveaus == (17, 44, 133)
    steht(f"124 Plätze: EMSR-b {z(knapp['EMSR-b'].verlust, 3)} %, EMSR-a {z(knapp['EMSR-a'].verlust, 3)} %; 164 Plätze: "
          f"{z(reich['EMSR-b'].verlust, 3)} % und {z(reich['EMSR-a'].verlust, 3)} %")


# --- Ohne Prognose --------------------------------------------------------------------------------------------------------------------------------

def test_zusage():
    neu = MT.zusage_tabelle()
    nah(neu, TAB["zusage"])
    zellen = {(r, c): (g, ab, s) for r, c, g, ab, _, s in TAB["zusage"]["zellen"]}
    steht(f"r = 0,5: {z(100 * zellen[(0.5, 1)][0])} % bei C = 1, {z(100 * zellen[(0.5, 3)][0])} % bei C = 3, {z(100 * zellen[(0.5, 4)][0])} % bei C = 4, "
          f"{z(100 * zellen[(0.5, 50)][0])} % bei C = 50 (stetig {z(100 * zellen[(0.5, 50)][2])} %)")
    zz = TAB["zusage"]["zufall"]
    assert zz["unter"] == zz["anzahl"] == 400 and zz["ueber"] == 0 and zellen[(0.5, 1)][1] == 0.0
    steht(f"In {zz['anzahl']} Zufallsaufgaben mit C 2 bis 12", f"höchstens {z(zz['groesste_luecke_punkte'])} Punkte")
    steht(f"mit den jeweils besten ganzen Grenzen höchstens {z(100 * _luecke_beste_ganze_grenzen(zz['anzahl']))}")


def _luecke_beste_ganze_grenzen(n):
    """Dieselben Zufallsaufgaben wie in MT.zusage_tabelle, aber je Aufgabe die besten ganzen Grenzen (Vollsuche)."""
    rng, groesste = snv_rng.SplitMix64(4301), 0.0
    for _ in range(n):
        m = 2 + rng.below(3)
        cap = 2 + rng.below(11)
        preise = (1000.0,) + tuple(sorted((1000.0 * (0.1 + 0.85 * rng.random()) for _ in range(m - 1)), reverse=True))
        beste = max(BQ.zusage([cap] + sorted(t, reverse=True), preise, cap)[0] for t in combinations_with_replacement(range(cap + 1), m - 1))
        groesste = max(groesste, BQ.zusage_stetig(preise) - beste)
    return groesste


def test_nachfuehren():
    neu = {str(m): MT.lernen(m) for m in (2, 4)}
    nah(neu, TAB["lernen"])
    l2, l4 = TAB["lernen"]["2"], TAB["lernen"]["4"]

    def s(m, k, n):
        return z(TAB["lernen"][m]["summen"][k][n], 1)

    steht(f"feste Grenze {s('2', 'BQ', '100')}; Nachführen {s('2', 'standard_grenze', '10')} (n = 10), {s('2', 'standard_grenze', '100')} (n = 100), "
          f"{s('2', 'standard_grenze', '1000')} (n = 1000)")
    steht(f"Vier Preise: {s('4', 'BQ', '100')} gegen {s('4', 'standard_grenze', '10')} / {s('4', 'standard_grenze', '100')} / {s('4', 'standard_grenze', '1000')}")
    steht(f"in {z(l2['extra']['standard_grenze']['aufgaben']['10']['schlechter'], 0)} % (zwei Preise) bzw. "
          f"{z(l4['extra']['standard_grenze']['aufgaben']['10']['schlechter'], 0)} % (vier Preise)")
    steht(f"feste Grenze {z(l2['extra']['BQ']['q05_n100'], 1)} / {z(l4['extra']['BQ']['q05_n100'], 1)}, Nachführen (Standard) "
          f"{z(l2['extra']['standard_grenze']['q05_n100'], 1)} / {z(l4['extra']['standard_grenze']['q05_n100'], 1)}")
    u2, u4 = l2["unter_zusage"], l4["unter_zusage"]
    assert u2["BQ"]["ganzzahlig"] == 0.0 == u4["BQ"]["ganzzahlig"]
    steht(f"Standard {z(u2['standard_grenze']['ganzzahlig'], 2)} % (zwei Preise) und {z(u4['standard_grenze']['ganzzahlig'], 2)} % (vier)")
    steht(f"({z(u2['standard_grenze']['stetig'], 1)} gegen {z(u2['BQ']['stetig'], 1)} %)",
          f"gegen die ganzzahlige Zusage sind es {z(u2['standard_grenze']['ganzzahlig'], 2)} %")
    for m in ("2", "4"):                                     # Kernbotschaft: Start an der Grenze, im Mittel vorn ab wenigen Abfahrten
        summen = TAB["lernen"][m]["summen"]
        assert all(summen["standard_grenze"][n] > summen["BQ"][n] for n in ("5", "10", "50", "100", "1000"))


def test_abstimmung_waehlt_die_konstanten():
    for m in ("2", "4"):
        a = TAB["abstimmen"][m]
        assert (a["a"], a["b"]) == (C.ABGESTIMMT_A, C.ABGESTIMMT_B)
        assert a["wert"] == max(v for k, v in a["gitter"].items() if k != "BQ")
        assert a["konstant"] == C.KONSTANT_C[int(m)]
    assert C.KONSTANT_C[3] == C.KONSTANT_C[4]


def test_gegen_prognose():
    neu = {str(m): MT.mittel_vergleich(m) for m in (2, 4)}
    nah(neu, TAB["mittel"])
    d2, d4 = TAB["mittel"]["2"]["diff"], TAB["mittel"]["4"]["diff"]
    for d in (d2, d4):
        assert all(d[str(e)] < 0 for e in (-50, -25, 0, 25, 50)) and d["-75"] > 0 and d["100"] > 0
    steht(f"zwei Preise {z(d2['-50'], 1).replace('-', '−')} bis {z(d2['0'], 1).replace('-', '−')} Punkte")
    assert abs(d2["75"]) < 0.1 and d4["75"] < 0
    steht(f"(+{z(d2['75'], 2)} Punkte)", f"({z(d4['75'], 2).replace('-', '−')})")


def test_sprung():
    neu = {str(m): MT.sprung_tabelle(m) for m in (2, 4)}
    nah(neu, TAB["sprung"])

    def w(m, sp, k):
        return z(TAB["sprung"][m][sp][k]["201-225"], 1)

    steht(f"zwei Preise: feste Grenze {w('2', 'x0,5', 'BQ')}, Standard {w('2', 'x0,5', 'standard')}, abgestimmt {w('2', 'x0,5', 'abgestimmt')}, "
          f"konstant {w('2', 'x0,5', 'konstant')}")
    vier = {k: v["201-225"] for k, v in TAB["sprung"]["4"]["x0,5"].items()}
    assert min(vier["standard"], vier["abgestimmt"], vier["konstant"]) > vier["BQ"]           # bei vier Preisen kein Gegenfall
    steht(f"bei vier Preisen bleibt das Nachführen vorn: {w('4', 'x0,5', 'BQ')} / {w('4', 'x0,5', 'standard')} / {w('4', 'x0,5', 'abgestimmt')} / {w('4', 'x0,5', 'konstant')}")
    halb = {k: v["201-225"] for k, v in TAB["sprung"]["2"]["x0,5"].items()}    # Zeile in „Wo die Annahmen enden“
    assert halb["standard"] < halb["BQ"] and halb["abgestimmt"] < halb["BQ"] and halb["konstant"] > halb["BQ"]
    assert "mit konstanter Schrittweite (auf Sprüngen ×2 und ×0,5 gewählt) nicht (Experiment 3)" in APP
    steht(f"zwei Preise: feste Grenze {w('2', 'x2', 'BQ')}, Standard {w('2', 'x2', 'standard')}; vier Preise: {w('4', 'x2', 'BQ')} und {w('4', 'x2', 'standard')}")


def _preset(name):
    w = C.PRESETS_OHNE[name]
    return w, O.welt(w["C"], w["m"], w["rmin"] / 100, w["mu_teuer"], w["mu_billig"], w["cv"])


def test_presets_ohne():
    w, a = _preset("Gegenfolge")
    g = O.gegenfolge(a, w["schritt"], w["start"], 1)
    assert (a.C, a.preise) == (9, (1000.0, 500.0))
    steht(f"{z(100 * g.quote_lern)} % des Erlöses bei Vorwissen, die feste Grenze {z(100 * g.quote_bq)} %")
    abg = O.gegenfolge(a, "abgestimmt", "grenze", 1)
    alles = O.gegenfolge(a, "abgestimmt", "alles", 1)
    assert alles.quote_lern > alles.quote_bq
    steht(f"Mit abgestimmter Folge {z(100 * abg.quote_lern)} %; abgestimmt und Start „alles geschützt“ {z(100 * alles.quote_lern)} %")
    w, a = _preset("Winzige Abfahrt")
    v = O.verlauf(a, w["start"], w["abfahrten"], w["seed"])
    assert a.C == 3 and a.preise == (1000.0, 250.0) and w["abfahrten"] == 200
    assert O.verlauf_kennzahlen(v, "standard")["n_star"] is None and O.verlauf_kennzahlen(v, "abgestimmt")["n_star"] is None
    steht(f"das Nachführen {z(float(v.summen['standard'][-1]))} % (abgestimmt {z(float(v.summen['abgestimmt'][-1]))} %), die feste Grenze {z(float(v.bq[-1]))} %")


def test_readme_hat_den_befunde_abschnitt():
    assert "\n## Befunde und Korrekturen\n" in README.replace("\r\n", "\n")


def test_zahlen_der_app_texte():
    assert "höchstens 0,42 %" in APP and "höchstens 0,42 %" in README
    assert "200/(k+10)" in APP and (O.STANDARD_A, O.STANDARD_B) == (200.0, 10.0)
    assert "Seeds 7001 und 7002" in README and MT.SEEDS_MIT == (7001, 7002)
    assert "je 400 Zufallsaufgaben mit 40 Folgen" in APP and all(TAB["lernen"][m]["aufgaben"] == 400 and TAB["lernen"][m]["folgen"] == 40 for m in ("2", "4"))
    assert "150 getrennten" in APP and "1500 Zufallsaufgaben" in APP and TAB["mittel"]["2"]["anzahl"] == 1500


def test_splitmix_ist_der_einzige_zufall():
    quellen = [p.read_text(encoding="utf-8") for p in ROOT.glob("snv_*.py")] + [(ROOT / "tools" / "snv_make_tables.py").read_text(encoding="utf-8")]
    assert not any("np.random" in q or "default_rng" in q or "hash(" in q for q in quellen)
    assert snv_rng.SplitMix64(1).random() == snv_rng.SplitMix64(1).random()


def test_testzahl_in_der_readme(request):
    gesammelt = getattr(request.session, "testscollected", 0)
    if len({i.fspath for i in request.session.items}) < len(list((ROOT / "tests").glob("test_*.py"))):
        pytest.skip("nur beim Lauf der ganzen Suite")
    assert f"{gesammelt} Tests (`pytest tests`)" in README
