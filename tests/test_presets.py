"""Presets und Permalink: vollständig, in den Reglergrenzen, und jedes Preset zeigt, was sein Name sagt."""

import pytest

import snv_constants as C
import snv_evaluation as E
import snv_ohne as O
import snv_presets as P
import snv_prognose as PG
import snv_welt as W


def test_jedes_preset_hat_hilfe_und_alle_schluessel():
    assert set(C.PRESETS) == set(C.PRESET_HELP) and not set(C.PRESETS_MIT) & set(C.PRESETS_OHNE)
    for ansicht, presets in P.PRESETS_JE_ANSICHT.items():
        for name, werte in presets.items():
            assert set(werte) == set(P.PRESET_KEYS[ansicht]), name
            assert C.PRESET_HELP[name]


def test_presets_decken_genau_die_regler_der_seitenleiste():
    for ansicht, keys in P.PRESET_KEYS.items():
        assert set(keys.values()) == {k for k, s in P.SETTING_SPECS.items() if s.ansicht == ansicht}


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_presetwerte_liegen_in_den_grenzen_und_auf_dem_raster(name):
    for key, v in P.preset_werte(name).items():
        spec = P.ALLE_SPECS[key]
        if spec.auswahl is not None:
            assert v in spec.auswahl, key
        if spec.lo is not None:
            assert spec.lo <= v <= spec.hi, key
            schritte = (v - spec.lo) / spec.schritt
            assert abs(schritte - round(schritte)) < 1e-9, key
        assert P._aus_text(spec, str(int(v)) if isinstance(v, bool) else str(v)) == v, key


def test_erstes_preset_je_ansicht_ist_die_voreinstellung():
    for presets in (C.PRESETS_MIT, C.PRESETS_OHNE):
        for key, v in P.preset_werte(next(iter(presets))).items():
            assert P.SETTING_SPECS[key].default == v, key


def test_url_parameter_sind_eindeutig():
    namen = [s.url_param for s in P.ALLE_SPECS.values()]
    assert len(set(namen)) == len(namen) and "ansicht" not in namen


def test_permalink_werte_werden_begrenzt_und_gerastert():
    assert P._aus_text(P.ALLE_SPECS["snv_C"], "9999") == C.C_MAX
    assert P._aus_text(P.ALLE_SPECS["snv_fehler"], "-17") == -15
    assert P._aus_text(P.ALLE_SPECS["snv_o_faktor"], "0.6") == 0.5
    assert P._aus_text(P.ALLE_SPECS["snv_o_gegenfolge"], "1") is True and P._aus_text(P.ALLE_SPECS["snv_o_gegenfolge"], "0") is False
    with pytest.raises(ValueError):
        P._aus_text(P.ALLE_SPECS["snv_aufgabe"], "keine")


def _mit(name):
    w = C.PRESETS_MIT[name]
    a = W.aufgabe(w["aufgabe"], w["C"])
    return E.analysiere(a, PG.faktoren_gemeinsam(a.n, w["fehler"]))


def test_presets_mit_prognose_zeigen_was_ihr_name_sagt():
    drei = _mit("Drei Klassen")                              # der Fall ohne Unterschied
    assert drei.optimum.niveaus == drei.richtig["EMSR-a"].niveaus == drei.richtig["EMSR-b"].niveaus
    assert len(W.aufgabe("drei").preise) == 3
    zwei = _mit("Zwei Klassen")
    assert zwei.aufgabe.n == 2 and zwei.richtig["EMSR-a"].niveaus == zwei.richtig["EMSR-b"].niveaus
    knapp, reich = _mit("Vier Klassen, knapp"), _mit("Vier Klassen, reichlich")
    assert knapp.aufgabe.n == reich.aufgabe.n == 4 and knapp.aufgabe.C < reich.aufgabe.C
    assert knapp.optimum.niveaus[2] == knapp.aufgabe.C and reich.optimum.niveaus[2] < reich.aufgabe.C
    gleich = _mit("Gleiche Preise unten")
    assert gleich.aufgabe.preise[1] == gleich.aufgabe.preise[2] and gleich.richtig["EMSR-b"].verlust > 5
    falsch = _mit("Prognose 20 % zu niedrig")
    assert falsch.faktoren == (0.8, 0.8, 0.8) and falsch.geglaubt["Exakte DP"].verlust > 1


def _ohne(name):
    w = C.PRESETS_OHNE[name]
    a = O.welt(w["C"], w["m"], w["rmin"] / 100, w["mu_teuer"], w["mu_billig"], w["cv"])
    return w, a


def test_presets_ohne_prognose_zeigen_was_ihr_name_sagt():
    w, a = _ohne("Zwei Preise")
    assert a.n == 2 and w["faktor"] == 1.0 and a.preise == (1000.0, 500.0)
    w4, a4 = _ohne("Vier Preise")
    assert a4.preise == pytest.approx((1000, 750, 500, 250))
    w, a = _ohne("Winzige Abfahrt")
    z = O.zusage_rechnen(a.preise, a.C)
    assert a.C == 3 and z.stetig - z.arten["gerundet"][1] > 0.05
    w, a = _ohne("Nachfrage bricht ein")
    s = O.sprung(a, w["faktor"], w["zeit"], w["schritt"], w["start"], w["seed"])
    assert w["faktor"] < 1 and s.nach["feste Grenze"] > s.nach["Nachführen"] + 0.5         # Gegenfall: die feste Grenze liegt vorn
    w, a = _ohne("Gegenfolge")
    g = O.gegenfolge(a, w["schritt"], w["start"], 1)
    assert w["gegenfolge"] and g.quote_lern < g.quote_bq


def test_nachfuehren_ist_in_den_ersten_beiden_presets_am_ende_vorn():
    for name in ("Zwei Preise", "Vier Preise"):
        w, a = _ohne(name)
        v = O.verlauf(a, w["start"], w["abfahrten"], w["seed"])
        k = O.verlauf_kennzahlen(v, w["schritt"])
        assert k["n_star"] is not None and k["ende"] > k["bq_ende"], name
