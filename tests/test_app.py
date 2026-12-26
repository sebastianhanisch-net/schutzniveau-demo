"""End-to-end Smoke-Test via Streamlits offiziellem AppTest-Framework: laedt app.py mit den
Standardeinstellungen, klickt jeden Preset-Button und faehrt jeden Slider an seine Grenzen und prueft, dass
kein Python-Fehler auftritt - insbesondere `streamlit.errors.StreamlitDuplicateElementId` (mehrere
st.plotly_chart-Aufrufe ohne eindeutiges key= koennen zufaellig identischen Inhalt rendern und kollidieren)
und `StreamlitAPIException` bei Slidern mit berechneten Grenzen (min == max)."""

import os

from streamlit.testing.v1 import AppTest

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))  # unter Last (parallele Läufe) reichen 180 s nicht immer; Umgebungsvariable zum Anpassen
AUTOPLAY_MARKER = "\u25b6"  # Auto-Play-Buttons (Animation mit sleep) im Smoke-Test auslassen


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_loads_without_exception():
    _fresh_app()


def test_every_button_click_does_not_raise():
    labels = [b.label for b in _fresh_app().button]
    assert labels, "keine Buttons gefunden"
    for index, label in enumerate(labels):
        if AUTOPLAY_MARKER in label:
            continue
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


def test_every_slider_at_its_min_and_max_does_not_raise():
    labels = [s.label for s in _fresh_app().slider]
    assert labels, "keine Slider gefunden"
    for index, label in enumerate(labels):
        for edge in ("min", "max"):
            at = _fresh_app()
            slider = at.slider[index]
            value = slider.min if edge == "min" else slider.max
            if isinstance(slider.value, int):
                value = int(value)
            slider.set_value(value).run(timeout=TIMEOUT)
            assert not at.exception, (label, edge, [str(e) for e in at.exception])


# --- Zusätzliche Tests dieser Demo: beide Ansichten, alle Auswahlen, jedes Preset ------------------------------------------------------------------

import pytest  # noqa: E402

import snv_constants as C  # noqa: E402
import snv_presets as P  # noqa: E402


def _ansicht(ansicht) -> AppTest:
    at = _fresh_app()
    if ansicht != C.ANSICHT_MIT:
        at.radio(key="snv_ansicht").set_value(ansicht).run(timeout=TIMEOUT)
        assert not at.exception, [str(e) for e in at.exception]
    return at


def _sauber(at, was=""):
    assert not at.exception, (was, [str(e) for e in at.exception])
    assert not at.error, (was, [e.value for e in at.error])               # st.error = verletzte Prüfung in der App


@pytest.mark.parametrize("ansicht", list(C.ANSICHTEN))
def test_aufbau_der_ansicht(ansicht):
    at = _ansicht(ansicht)
    _sauber(at)
    unter = [s.value for s in at.subheader]
    assert unter[-1] == "🚧 Wo die Annahmen enden"
    experimente = [u for u in unter if u.startswith("🔬 Experiment")]
    assert len(experimente) == (5 if ansicht == C.ANSICHT_MIT else 3)
    labels = [e.label for e in at.expander]
    assert labels[:2] == ["💬 In einfachen Worten", "So funktioniert Littlewood" if ansicht == C.ANSICHT_MIT else "So funktioniert die Grenze aus den Preisen"]
    assert labels[-1] == "📐 Mathematische Formulierung"
    assert len(at.get("plotly_chart")) == (5 if ansicht == C.ANSICHT_MIT else 7)


def test_nur_die_sichtbare_ansicht_wird_gezeichnet():
    mit, ohne = _ansicht(C.ANSICHT_MIT), _ansicht(C.ANSICHT_OHNE)
    assert not [s for s in mit.subheader if "zusagen" in s.value] and not [s for s in ohne.subheader if "Platz wert" in s.value]


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_jedes_preset_laeuft_ohne_fehler(name):
    at = _ansicht(C.ANSICHT_MIT if name in C.PRESETS_MIT else C.ANSICHT_OHNE)
    at.sidebar.button(key=f"preset_{name}").click().run(timeout=TIMEOUT)
    _sauber(at, name)


def _regler_listen(at):
    return [("slider", i) for i in range(len(at.slider))] + [("number_input", i) for i in range(len(at.number_input))]


def test_alle_regler_der_ansicht_ohne_prognose_an_den_grenzen():
    anzahl = _regler_listen(_ansicht(C.ANSICHT_OHNE))
    assert len(anzahl) >= 9
    for art, index in anzahl:
        for rand in ("min", "max"):
            at = _ansicht(C.ANSICHT_OHNE)
            w = getattr(at, art)[index]
            wert = getattr(w, rand)
            w.set_value(int(wert) if isinstance(w.value, int) else wert).run(timeout=TIMEOUT)
            _sauber(at, (art, w.label, rand))


@pytest.mark.parametrize("ansicht", list(C.ANSICHTEN))
def test_alle_auswahlen_schalter_und_knoepfe(ansicht):
    start = _ansicht(ansicht)
    anzahl = {art: len(getattr(start, art)) for art in ("toggle", "button")}
    schluessel = [(art, w.key) for art in ("selectbox", "radio") for w in getattr(start, art) if w.key != "snv_ansicht"]
    assert schluessel
    for art, key in schluessel:
        for wert in P.ALLE_SPECS[key].auswahl:
            at = _ansicht(ansicht)
            getattr(at, art)(key=key).set_value(wert).run(timeout=TIMEOUT)
            _sauber(at, (key, wert))
            assert getattr(at, art)(key=key).value == wert
    for index in range(anzahl["toggle"]):
        at = _ansicht(ansicht)
        at.toggle[index].set_value(True).run(timeout=TIMEOUT)
        _sauber(at, ("toggle", index))
    for index in range(anzahl["button"]):
        at = _ansicht(ansicht)
        at.button[index].click().run(timeout=TIMEOUT)
        _sauber(at, ("button", index))


def test_gegenfolge_erscheint_nur_mit_dem_schalter():
    at = _ansicht(C.ANSICHT_OHNE)
    assert not [s for s in at.slider if s.key == "snv_o_leer"]
    at.toggle(key="snv_o_gegenfolge").set_value(True).run(timeout=TIMEOUT)
    _sauber(at)
    for leer in (C.LEER[0], C.LEER[1]):
        at.slider(key="snv_o_leer").set_value(leer).run(timeout=TIMEOUT)
        _sauber(at, leer)


def test_zufaellige_prognosefehler_und_neuer_seed():
    at = _ansicht(C.ANSICHT_MIT)
    at.radio(key="snv_e3_art").set_value("zufall").run(timeout=TIMEOUT)
    _sauber(at)
    vorher = at.number_input(key="snv_e3_seed").value
    at.button(key="e3_wuerfeln").click().run(timeout=TIMEOUT)
    _sauber(at)
    assert at.number_input(key="snv_e3_seed").value != vorher
