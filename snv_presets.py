"""Zwei Ansichten, ihre Regler, Presets und der Permalink.

Jede Ansicht zeichnet nur ihre eigenen Regler. Streamlit verwirft den Zustand nicht gezeichneter Regler, deshalb wird jeder Wert zusätzlich unter
`_kept_<Schlüssel>` gehalten: `stash()` am Anfang jedes Laufs, `seed_widget(key)` unmittelbar vor jedem Regler."""

import random
from dataclasses import dataclass

import streamlit as st

import snv_constants as C
import snv_welt as W

ANSICHT_KEY = "snv_ansicht"
ANSICHT_URL = {C.ANSICHT_MIT: "mit", C.ANSICHT_OHNE: "ohne"}


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    ansicht: str
    lo: float | None = None
    hi: float | None = None
    schritt: float | None = None
    auswahl: tuple | None = None


def _bool(v) -> bool:
    return str(v) in ("1", "True", "true")


def _mit(url, caster, default, **kw):
    return SettingSpec(url, caster, default, C.ANSICHT_MIT, **kw)


def _ohne(url, caster, default, **kw):
    return SettingSpec(url, caster, default, C.ANSICHT_OHNE, **kw)


def _bereich(t):
    lo, hi, default, schritt = t
    return {"default": default, "lo": lo, "hi": hi, "schritt": schritt}


_B = C.PRESETS_OHNE["Zwei Preise"]

# Regler der Seitenleiste (sie legen das Preset fest)
SETTING_SPECS = {
    "snv_aufgabe": _mit("aufgabe", str, "drei", auswahl=tuple(W.AUFGABEN)),
    "snv_C": _mit("c", int, 20, lo=C.C_MIN, hi=C.C_MAX, schritt=1),
    "snv_fehler": _mit("fehler", int, 0, lo=C.FEHLER_MIN, hi=C.FEHLER_MAX, schritt=C.FEHLER_SCHRITT),
    "snv_o_C": _ohne("oc", int, _B["C"], lo=C.O_C_MIN, hi=C.O_C_MAX, schritt=1),
    "snv_o_m": _ohne("m", int, _B["m"], lo=C.O_KLASSEN[0], hi=C.O_KLASSEN[1], schritt=1),
    "snv_o_rmin": _ohne("rmin", int, _B["rmin"], lo=C.O_RMIN[0], hi=C.O_RMIN[1], schritt=5),
    "snv_o_mu_teuer": _ohne("mut", int, 40, lo=10, hi=100, schritt=5),
    "snv_o_mu_billig": _ohne("mub", int, 90, lo=30, hi=150, schritt=5),
    "snv_o_cv": _ohne("cv", int, 35, lo=15, hi=70, schritt=5),
    "snv_o_start": _ohne("start", str, _B["start"], auswahl=tuple(C.STARTS)),
    "snv_o_schritt": _ohne("schritt", str, _B["schritt"], auswahl=tuple(C.SCHRITTE)),
    "snv_o_abfahrten": _ohne("n", int, _B["abfahrten"], lo=C.ABFAHRTEN[0], hi=C.ABFAHRTEN[1], schritt=C.ABFAHRTEN[3]),
    "snv_o_faktor": _ohne("faktor", float, _B["faktor"], lo=C.SPRUNG_FAKTOR[0], hi=C.SPRUNG_FAKTOR[1], schritt=C.SPRUNG_FAKTOR[3]),
    "snv_o_zeit": _ohne("zeit", int, _B["zeit"], lo=C.SPRUNG_ZEIT[0], hi=C.SPRUNG_ZEIT[1], schritt=C.SPRUNG_ZEIT[3]),
    "snv_o_konstant": _ohne("konstant", _bool, _B["konstant"]),
    "snv_o_gegenfolge": _ohne("gegen", _bool, _B["gegenfolge"]),
    "snv_o_seed": _ohne("seed", int, _B["seed"], lo=0, hi=C.SEED_MAX, schritt=1),
}

# Regler in den Experimenten (Hauptfläche); sie gehören nicht zum Preset
EXPERIMENT_SPECS = {
    "snv_e1_verh": _mit("e1r", int, 40, lo=5, hi=95, schritt=5),
    "snv_e1_mittel": _mit("e1m", int, **_bereich(C.E1_MITTEL)),
    "snv_e1_streuung": _mit("e1s", float, **_bereich(C.E1_STREUUNG)),
    "snv_e1_C": _mit("e1c", int, **_bereich(C.E1_C)),
    "snv_e3_art": _mit("e3art", str, "gemeinsam", auswahl=("gemeinsam", "zufall")),
    "snv_e3_seed": _mit("e3seed", int, C.SEED_FEHLER, lo=0, hi=C.SEED_MAX, schritt=1),
    "snv_e4_p2": _mit("p2", int, **_bereich(C.E4_P2)),
    "snv_e4_p3": _mit("p3", int, **_bereich(C.E4_P3)),
    "snv_e4_cv2": _mit("cv2", int, 60, lo=15, hi=80, schritt=5),
    "snv_e5_klassen": _mit("klassen", str, "alle", auswahl=C.KLASSEN_FILTER),
    "snv_e5_familie": _mit("familie", str, "alle", auswahl=C.FAMILIE_FILTER),
    "snv_o_leer": _ohne("leer", int, **_bereich(C.LEER)),
}
ALLE_SPECS = {**SETTING_SPECS, **EXPERIMENT_SPECS}
KEPT = {key: f"_kept_{key}" for key in ALLE_SPECS}

PRESET_KEYS = {
    C.ANSICHT_MIT: {"aufgabe": "snv_aufgabe", "C": "snv_C", "fehler": "snv_fehler"},
    C.ANSICHT_OHNE: {
        "C": "snv_o_C", "m": "snv_o_m", "rmin": "snv_o_rmin", "mu_teuer": "snv_o_mu_teuer", "mu_billig": "snv_o_mu_billig", "cv": "snv_o_cv",
        "start": "snv_o_start", "schritt": "snv_o_schritt", "abfahrten": "snv_o_abfahrten", "faktor": "snv_o_faktor", "zeit": "snv_o_zeit",
        "konstant": "snv_o_konstant", "gegenfolge": "snv_o_gegenfolge", "seed": "snv_o_seed",
    },
}
PRESETS_JE_ANSICHT = {C.ANSICHT_MIT: C.PRESETS_MIT, C.ANSICHT_OHNE: C.PRESETS_OHNE}


def preset_werte(name: str) -> dict:
    """Preset als {Reglerschlüssel: Wert}; die Anteile der Ansicht „Ohne Prognose“ stehen in den Reglern in Prozent."""
    ansicht = C.ANSICHT_MIT if name in C.PRESETS_MIT else C.ANSICHT_OHNE
    werte = {}
    for kurz, key in PRESET_KEYS[ansicht].items():
        v = PRESETS_JE_ANSICHT[ansicht][name][kurz]
        if kurz in ("mu_teuer", "mu_billig", "cv"):
            v = int(round(100 * v))
        werte[key] = v
    return werte


def bounds(key):
    spec = ALLE_SPECS[key]
    return spec.lo, spec.hi


def wert(key):
    """Aktueller Wert eines Reglers, auch wenn er in diesem Lauf (noch) nicht gezeichnet ist."""
    return st.session_state.get(key, st.session_state.get(KEPT[key], ALLE_SPECS[key].default))


def stash():
    """Am Anfang jedes Laufs: die Werte der zuletzt gezeichneten Regler sichern."""
    for key, kept in KEPT.items():
        if key in st.session_state:
            st.session_state[kept] = st.session_state[key]


def seed_widget(key):
    """Unmittelbar vor dem Zeichnen: fehlt der Zustand, kommt der zuletzt gewählte (oder der Standard-) Wert."""
    if key not in st.session_state:
        st.session_state[key] = st.session_state.get(KEPT[key], ALLE_SPECS[key].default)


def _aus_text(spec: SettingSpec, text):
    value = spec.caster(text)
    if spec.auswahl is not None and value not in spec.auswahl:
        raise ValueError(value)
    if spec.lo is not None:
        value = min(max(value, spec.lo), spec.hi)
        if spec.schritt:
            value = spec.caster(spec.lo + round((value - spec.lo) / spec.schritt) * spec.schritt)
    return value


def load_permalink_settings():
    """Einmal je Sitzung: Ansicht und Werte aus der Adresszeile übernehmen, auf die Reglergrenzen begrenzt."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for name, url in ANSICHT_URL.items():
        if qp.get("ansicht") == url:
            st.session_state[ANSICHT_KEY] = name
    for key, spec in ALLE_SPECS.items():
        if spec.url_param in qp:
            try:
                st.session_state[KEPT[key]] = _aus_text(spec, qp[spec.url_param])
            except (ValueError, TypeError, OverflowError):
                continue
    st.session_state["permalink_loaded"] = True


def sync_query_params(ansicht: str):
    """Die Adresszeile merkt die Ansicht und ihre Einstellungen."""
    werte = {"ansicht": ANSICHT_URL[ansicht]}
    for key, spec in ALLE_SPECS.items():
        if spec.ansicht == ansicht:
            v = wert(key)
            werte[spec.url_param] = str(int(v)) if isinstance(v, bool) else str(v)
    try:
        st.query_params.from_dict(werte)
    except Exception:
        pass


def apply_preset(name):
    for key, v in preset_werte(name).items():
        st.session_state[key] = v
        st.session_state[KEPT[key]] = v


def aktives_preset(ansicht: str):
    """Name des Presets der Ansicht, dessen Werte genau den Reglern der Seitenleiste entsprechen, sonst None."""
    for name in PRESETS_JE_ANSICHT[ansicht]:
        if all(wert(key) == v for key, v in preset_werte(name).items()):
            return name
    return None


def sidebar_presets(ansicht: str):
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset(ansicht)
    for name in PRESETS_JE_ANSICHT[ansicht]:
        st.button(name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
                  type="primary" if aktiv == name else "secondary")


def aufgabe_gewechselt():
    """Wahl einer anderen Aufgabe setzt ihre Standardkapazität."""
    c = W.AUFGABEN[st.session_state["snv_aufgabe"]][1].C
    st.session_state["snv_C"] = c
    st.session_state[KEPT["snv_C"]] = c


def _neuer_seed(key):
    v = random.randint(0, C.SEED_MAX)
    st.session_state[key] = v
    st.session_state[KEPT[key]] = v


def randomize_seed():
    _neuer_seed("snv_o_seed")


def randomize_fehler_seed():
    _neuer_seed("snv_e3_seed")
