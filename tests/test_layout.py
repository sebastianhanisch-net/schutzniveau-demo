"""Layout: fester Kopf, Umschalter in der Hauptfläche, Schnellstart in der Seitenleiste je Ansicht, aktives Preset hervorgehoben, Permalink.

Die Hervorhebung ist zustandslos (`aktives_preset` vergleicht jeden Regler der Ansicht mit dem Preset). Ein Test stellt sicher, dass wirklich
jeder Regler der Seitenleiste in SETTING_SPECS steht."""

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import snv_constants as C
import snv_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))
REGLER_ARTEN = ("slider", "number_input", "selectbox", "radio", "toggle")


def _app(ansicht=C.ANSICHT_MIT, query=None) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    for k, v in (query or {}).items():
        at.query_params[k] = v
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    if ansicht != at.radio(key="snv_ansicht").value:
        at.radio(key="snv_ansicht").set_value(ansicht).run()
        assert not at.exception, [str(e) for e in at.exception]
    return at


def _typen(at) -> dict:
    return {b.label: b.proto.type for b in at.sidebar.button if b.label in C.PRESETS}


def _regler(at, key):
    for art in REGLER_ARTEN:
        try:
            return getattr(at.sidebar, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(f"Regler {key} steht nicht in der Seitenleiste")


def test_titel_steht_im_festen_kopf_und_der_umschalter_in_der_hauptflaeche():
    at = _app()
    assert "st-key-kopf" in " ".join(h.proto.body for h in at.get("html"))
    assert at.title[0].value.endswith("Wie viel Platz freihalten?")
    assert [r.label for r in at.main.radio][0] == "Ansicht" and not [r for r in at.sidebar.radio if r.label == "Ansicht"]
    assert not at.tabs                                                   # Umschalter, keine st.tabs: nur die sichtbare Ansicht rechnet


@pytest.mark.parametrize("ansicht", list(C.ANSICHTEN))
def test_schnellstart_zeigt_nur_die_presets_der_ansicht(ansicht):
    at = _app(ansicht)
    namen = list(P.PRESETS_JE_ANSICHT[ansicht])
    assert [b.label for b in at.sidebar.button][: len(namen)] == namen
    assert set(_typen(at)) == set(namen)
    assert not [b for b in at.main.button if b.label in C.PRESETS]
    assert [n for n, t in _typen(at).items() if t == "primary"] == [namen[0]]


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_angeklicktes_preset_ist_hervorgehoben_und_bleibt_es(name):
    ansicht = C.ANSICHT_MIT if name in C.PRESETS_MIT else C.ANSICHT_OHNE
    at = _app(ansicht)
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    assert [n for n, t in _typen(at).items() if t == "primary"] == [name]
    at.run()
    assert [n for n, t in _typen(at).items() if t == "primary"] == [name]
    for key, v in P.preset_werte(name).items():
        assert _regler(at, key).value == v, key


@pytest.mark.parametrize("ansicht", list(C.ANSICHTEN))
def test_jeder_regler_der_seitenleiste_steht_in_setting_specs(ansicht):
    at = _app(ansicht)
    schluessel = {w.key for art in REGLER_ARTEN for w in getattr(at.sidebar, art) if w.key}
    soll = {k for k, s in P.SETTING_SPECS.items() if s.ansicht == ansicht}
    assert schluessel == soll


@pytest.mark.parametrize("key", list(P.SETTING_SPECS))
def test_jede_aenderung_eines_reglers_hebt_die_hervorhebung_auf(key):
    spec = P.SETTING_SPECS[key]
    at = _app(spec.ansicht)
    w = _regler(at, key)
    if isinstance(w.value, bool):
        neu = not w.value
    elif spec.auswahl is not None:
        neu = next(v for v in spec.auswahl if v != w.value)
    else:
        neu = spec.hi if w.value != spec.hi else spec.lo
    w.set_value(neu).run()
    assert not at.exception, [str(e) for e in at.exception]
    name = next(iter(P.PRESETS_JE_ANSICHT[spec.ansicht]))
    assert _typen(at)[name] == "secondary"
    if key == "snv_aufgabe":
        # die Wahl einer anderen Aufgabe setzt deren Standardkapazität und kann damit genau ein anderes Preset treffen
        assert [n for n, t in _typen(at).items() if t == "primary"] == ["Zwei Klassen"]
    else:
        assert "primary" not in _typen(at).values()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert _typen(at)[name] == "primary"


def test_ansichtswechsel_behaelt_die_einstellungen_beider_ansichten():
    at = _app()
    at.sidebar.slider(key="snv_C").set_value(33).run()
    at.radio(key="snv_ansicht").set_value(C.ANSICHT_OHNE).run()
    at.sidebar.slider(key="snv_o_C").set_value(44).run()
    at.radio(key="snv_ansicht").set_value(C.ANSICHT_MIT).run()
    assert at.sidebar.slider(key="snv_C").value == 33
    at.radio(key="snv_ansicht").set_value(C.ANSICHT_OHNE).run()
    assert at.sidebar.slider(key="snv_o_C").value == 44 and not at.exception


def test_experimentregler_ueberleben_den_ansichtswechsel():
    at = _app()
    at.slider(key="snv_e4_p2").set_value(400).run()
    at.radio(key="snv_ansicht").set_value(C.ANSICHT_OHNE).run()
    at.radio(key="snv_ansicht").set_value(C.ANSICHT_MIT).run()
    assert at.slider(key="snv_e4_p2").value == 400


def test_permalink_merkt_ansicht_und_einstellungen():
    at = _app(C.ANSICHT_OHNE)
    at.sidebar.slider(key="snv_o_C").set_value(44).run()
    assert at.query_params["ansicht"] in ("ohne", ["ohne"]) and at.query_params["oc"] in ("44", ["44"])
    assert "c" not in at.query_params                                    # nur die Parameter der sichtbaren Ansicht


def test_permalink_laedt_ansicht_und_begrenzt_die_werte():
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.query_params["ansicht"] = "ohne"
    at.query_params["oc"] = "9999"
    at.query_params["m"] = "4"
    at.query_params["start"] = "unfug"
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    assert at.radio(key="snv_ansicht").value == C.ANSICHT_OHNE
    assert at.sidebar.slider(key="snv_o_C").value == C.O_C_MAX and at.sidebar.slider(key="snv_o_m").value == 4
    assert at.sidebar.selectbox(key="snv_o_start").value == "grenze"


def test_wahl_der_aufgabe_setzt_ihre_standardkapazitaet():
    at = _app()
    at.sidebar.selectbox(key="snv_aufgabe").set_value("vier").run()
    assert at.sidebar.slider(key="snv_C").value == 164
