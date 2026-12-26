"""Wie viel Platz freihalten? - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Zwei Ansichten: „Mit Prognose“ (Littlewood, EMSR-a, EMSR-b gegen die exakte Stufen-DP) und „Ohne Prognose“ (feste Buchungsgrenzen aus den
Preisen gegen nachgeführte Schutzniveaus). Nur die gewählte Ansicht wird gezeichnet und gerechnet.

Lauffähig mit: streamlit run app.py
"""
# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)

import json
from pathlib import Path

import streamlit as st

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import snv_bq as BQ
import snv_constants as C
import snv_evaluation as E
import snv_ohne as O
import snv_presets as PR
import snv_prognose as P
import snv_regeln as R
import snv_verteilung as V
import snv_visualization as VIS
import snv_welt as W
from snv_format import z
from snv_layout import dunkles_design, kopf_css

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Wie viel Platz freihalten? – Sebastian Hanisch", layout="wide")

ONLINE_ALLOKATION = "https://sebastianhanisch-online-allokation-demo.streamlit.app/"
VORHERSAGEN = "https://sebastianhanisch-vorhersagen-demo.streamlit.app/"
REVENUE = "https://sebastianhanisch-revenue-management-demo.streamlit.app/"
TEILSTRECKEN = "https://sebastianhanisch-teilstrecken-buchung-demo.streamlit.app/"


@st.cache_data(show_spinner=False)
def _tabellen():
    return json.loads((Path(__file__).resolve().parent / "snv_tabellen.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def _analyse(a, faktoren):
    return E.analysiere(a, faktoren)


@st.cache_data(show_spinner=False)
def _kurve(a):
    return E.fehlerkurve(a)


@st.cache_data(show_spinner=False, max_entries=20)
def _verlauf(a, start, abfahrten, seed):
    return O.verlauf(a, start, abfahrten, seed)


@st.cache_data(show_spinner=False, max_entries=20)
def _sprung(a, faktor, zeit, art, start, seed):
    return O.sprung(a, faktor, zeit, art, start, seed)


def _tabelle(zeilen: list):
    st.dataframe(zeilen, width="stretch", hide_index=True)


def _regler(kind: str, label: str, key: str, **kw):
    """Regler mit gehaltenem Wert (die andere Ansicht darf ihn nicht verlieren)."""
    PR.seed_widget(key)
    spec = PR.ALLE_SPECS[key]
    if kind == "slider":
        return st.slider(label, spec.lo, spec.hi, step=spec.schritt, key=key, **kw)
    if kind == "zahl":
        return st.number_input(label, spec.lo, spec.hi, step=1, key=key, **kw)
    if kind == "auswahl":
        return st.selectbox(label, spec.auswahl, key=key, **kw)
    if kind == "radio":
        return st.radio(label, spec.auswahl, key=key, **kw)
    if kind == "schalter":
        return st.toggle(label, key=key, **kw)
    raise ValueError(kind)


PR.load_permalink_settings()
PR.stash()

# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in snv_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧩 Wie viel Platz freihalten?")
st.markdown(
    """
**Wie viele Plätze einer Abfahrt hält man für Kunden frei, die später buchen und mehr zahlen?** Ein Containerschiff hat **C Slots**, verkauft in
**Buchungsklassen** mit verschiedenen Preisen; hier buchen die **billigen Klassen zuerst**. Das **Schutzniveau** sagt, wie viele Slots die billigeren
Klassen nicht bekommen. Zwei Ansichten: **Mit Prognose** (die Verteilung der Nachfrage ist bekannt) und **Ohne Prognose** (nur Preise, oder Lernen
von Abfahrt zu Abfahrt). Alle Daten sind erfunden; ein Anwendungsbeispiel, keine Beratung.

Weiter unten: die Experimente mit Verdikt, **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/plaetze-freihalten-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Wer eine begrenzte Zahl von Plätzen zu verschiedenen Preisen verkauft, muss entscheiden, wie viele er für später buchende, besser zahlende Kunden freihält. Hält er zu wenig frei, sind die Plätze schon billig weg. Hält er zu viel frei, bleiben sie womöglich leer. Die Zahl der freigehaltenen Plätze heißt **Schutzniveau**. Kennt man die Chancen der Nachfrage, lässt sie sich berechnen; einfache Näherungsregeln liegen in der Demo meist nah an der genauen Rechnung. Ohne Vorhersage bleiben eine feste Grenze allein aus den Preisen, die einen Mindestanteil zusagt, und das Nachbessern nach jeder Abfahrt. Es ist ein vereinfachtes Modell mit erfundenen Zahlen.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/plaetze-freihalten-erklaert.html)
        """
    )
# erklaerseite:einfach:end
if PR.ANSICHT_KEY not in st.session_state:
    st.session_state[PR.ANSICHT_KEY] = C.ANSICHT_MIT
ansicht = st.radio("Ansicht", C.ANSICHTEN, horizontal=True, key=PR.ANSICHT_KEY)

with st.sidebar:
    PR.sidebar_presets(ansicht)
    st.header("⚙️ Einstellungen")
    if ansicht == C.ANSICHT_MIT:
        _regler("auswahl", "Aufgabe", "snv_aufgabe", format_func=lambda k: W.AUFGABEN[k][0], on_change=PR.aufgabe_gewechselt,
                help="Preise, Nachfrage und Verteilung der Klassen. Die Wahl setzt auch die Standardkapazität.")
        _regler("slider", "Kapazität C (Slots)", "snv_C", help="Plätze der Abfahrt.")
        _regler("slider", "Prognosefehler aller Nachfragemittel (%)", "snv_fehler",
                help="Die Regeln rechnen mit verfälschten Mitteln, bewertet wird mit den wahren. −20 heißt: alle Mittel 20 % zu niedrig.")
    else:
        st.markdown("**Abfahrt und Preise**")
        _regler("slider", "Kapazität C (Slots)", "snv_o_C")
        _regler("slider", "Zahl der Preise", "snv_o_m", help="2 bis 4 Preise, gleichmäßig zwischen dem höchsten (1000) und dem niedrigsten.")
        _regler("slider", "niedrigster Preis (% des höchsten)", "snv_o_rmin")
        st.markdown("**Wahre Nachfrage** (nur das Nachführen sieht ihre Folgen)")
        _regler("slider", "teure Klasse: erwartete Nachfrage (% von C)", "snv_o_mu_teuer")
        _regler("slider", "billigere Klassen zusammen (% von C)", "snv_o_mu_billig")
        _regler("slider", "Variationskoeffizient (%)", "snv_o_cv", help="Streuung je Klasse im Verhältnis zum Mittel (gerundete Normalverteilung).")
        st.markdown("**Nachführen**")
        _regler("auswahl", "Start der Schutzniveaus", "snv_o_start", format_func=C.STARTS.get)
        _regler("radio", "Schrittweite", "snv_o_schritt", format_func=C.SCHRITTE.get,
                help="Schritt in Abfahrt k. „abgestimmt“: auf 150 getrennten Zufallsaufgaben gewählt.")
        _regler("slider", "Zahl der Abfahrten (Experiment 2)", "snv_o_abfahrten")
        st.markdown("**Wenn die Welt kippt (Experiment 3)**")
        _regler("slider", "teure Nachfrage mal …", "snv_o_faktor", help="1 = kein Sprung.")
        _regler("slider", "Sprung nach Abfahrt", "snv_o_zeit")
        _regler("schalter", "konstante Schrittweite statt der gewählten", "snv_o_konstant",
                help="Wirkt nur in Experiment 3. Je Zahl der Klassen ein Wert, gewählt auf Aufgaben mit Sprüngen ×2 und ×0,5 gemeinsam.")
        _regler("schalter", "Gegenfolge zeigen", "snv_o_gegenfolge", help="Eine Anfragefolge, die gegen das Nachführen konstruiert ist.")
        st.markdown("**Zufall**")
        _regler("zahl", "Zufalls-Seed der Abfahrten", "snv_o_seed")
        st.button("🎲 Neue Abfahrten würfeln", width="stretch", on_click=PR.randomize_seed)

PR.sync_query_params(ansicht)
st.caption("🔗 Die Adresszeile oben spiegelt Ansicht und Einstellungen wider – einfach kopieren, um ein Szenario zu teilen.")


# ============================================================================================================================================
# Ansicht „Mit Prognose“
# ============================================================================================================================================

def ansicht_mit():
    tab = _tabellen()
    with st.expander("So funktioniert Littlewood", expanded=True):
        st.markdown(
            """
1. **Zwei Klassen:** Der x-te für die teure Klasse freigehaltene Slot bringt p1 nur, wenn mindestens x teure Anfragen kommen, im Mittel also
   p1 · P(D1 ≥ x). Man hält ihn frei, solange das **mehr** ist als der billige Preis p2. Das größte solche x ist das Schutzniveau y.
2. **Mehr Klassen:** Die **exakte Rechnung** (Stufen-DP) geht die Klassen von der teuersten zur billigsten durch und liefert je Grenze ein Niveau.
3. **EMSR-a** (Expected Marginal Seat Revenue) rechnet Littlewood für jedes Paar aus höherer und nächstbilligerer Klasse und addiert die Niveaus.
   **EMSR-b** fasst die höheren Klassen zu **einer** zusammen (Nachfragen addiert, Preise nachfragegewichtet gemittelt) und rechnet dann einmal Littlewood.
   Beide hier in der Normalformel, auf ganze Plätze gerundet.
            """
        )

    aufgabe = W.aufgabe(PR.wert("snv_aufgabe"), PR.wert("snv_C"))
    fehler = PR.wert("snv_fehler")
    an = _analyse(aufgabe, P.faktoren_gemeinsam(aufgabe.n, fehler))

    st.markdown("## 🎯 Ergebnis")
    pm = W.pmfs(aufgabe)
    _tabelle([
        {"Klasse": f"{j + 1}", "Preis": z(aufgabe.preise[j], 0), "erwartete Nachfrage": z(R.momente(pm[j])[0]),
         "Standardabweichung": z(R.momente(pm[j])[1] ** 0.5), "Verteilung": V.FAMILIEN_NAMEN[aufgabe.familie], "bucht": "zuletzt" if j == 0 else ("zuerst" if j == aufgabe.n - 1 else "dazwischen")}
        for j in range(aufgabe.n)
    ])
    werte = an.geglaubt
    if any(r.wert > an.optimum.wert * (1 + 1e-9) or any(not 0 <= y <= aufgabe.C for y in r.niveaus) for r in werte.values()):
        st.error("Prüfung verletzt: Eine Regel liegt über der exakten Rechnung oder ein Schutzniveau außerhalb von 0 bis C.")
    m1, m2, m3 = st.columns(3)
    m1.metric("Exakte DP, richtige Verteilung", z(an.optimum.wert, 0), delta="erwarteter Erlös je Abfahrt", delta_color="off")
    m2.metric("Verlust EMSR-b", f"{z(werte['EMSR-b'].verlust, 2)} %", delta="gegen die exakte DP", delta_color="off")
    m3.metric("Verlust ohne jeden Schutz", f"{z(werte['Ohne Schutz'].verlust, 1)} %", delta="gegen die exakte DP", delta_color="off")
    if fehler:
        st.caption(f"Alle Regeln, auch die exakte Rechnung, rechnen mit Nachfragemitteln, die um {abs(fehler)} % zu {'niedrig' if fehler < 0 else 'hoch'} sind; "
                   "bewertet wird mit den wahren.")
    st.plotly_chart(VIS.build_niveaus({k: werte[k].niveaus for k in ("Exakte DP", "EMSR-a", "EMSR-b")}, aufgabe.C, aufgabe.n), width="stretch", key="mit_niveaus")
    st.caption("Je Regel die Zerlegung der Slots: Der Abschnitt „nur Klasse 1“ ist das erste Schutzniveau; grau ist, was jede Klasse buchen darf.")
    st.plotly_chart(VIS.build_verluste({k: werte[k].verlust for k in E.REGELN}), width="stretch", key="mit_verluste")

    st.markdown("---")
    # --- Experiment 1 ---------------------------------------------------------------------------------------------------------------------
    st.subheader("🔬 Experiment 1: Was ist ein Platz wert?")
    st.caption("Zwei Klassen, unabhängig von der Aufgabe links: teure Klasse zum Preis 1000, negativ binomial (Streuung = Varianz / Mittel; 1 = Poisson).")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        verh = _regler("slider", "Preis p2 in % von p1", "snv_e1_verh")
    with c2:
        mittel = _regler("slider", "erwartete teure Nachfrage", "snv_e1_mittel")
    with c3:
        streuung = _regler("slider", "Streuung (Varianz / Mittel)", "snv_e1_streuung")
    with c4:
        cap1 = _regler("slider", "Kapazität (Experiment 1)", "snv_e1_C")
    d = E.platzwert(verh / 100, float(mittel), float(streuung), int(cap1))
    st.plotly_chart(VIS.build_platzwert(d), width="stretch", key="e1_chart")
    kind, text = E.verdict_platz(d["y"], d["mittel"], d["C"])
    getattr(st, kind)(text)

    st.markdown("---")
    # --- Experiment 2 ---------------------------------------------------------------------------------------------------------------------
    st.subheader("🔬 Experiment 2: Viele Klassen: EMSR gegen die exakte Rechnung")
    st.caption("Aufgabe und Kapazität aus der Seitenleiste, **richtige** Verteilung (der Prognosefehler wirkt hier nicht).")
    r = an.richtig
    _tabelle([
        {"Regel": name, **{f"Niveau {j + 1}": str(r[name].niveaus[j]) for j in range(aufgabe.n - 1)}, "Verlust gegen die exakte DP": f"{z(r[name].verlust, 3)} %"}
        for name in E.REGELN
    ])
    kind, text = E.verdict_viele(r["Exakte DP"].niveaus, r["EMSR-a"].niveaus, r["EMSR-b"].niveaus, r["EMSR-a"].verlust, r["EMSR-b"].verlust)
    getattr(st, kind)(text)
    st.caption("Niveau j: Plätze, die für die Klassen 1 bis j gegen Klasse j+1 frei bleiben. In den gelesenen Quellen wurde keine Gütegarantie für EMSR gefunden.")

    st.markdown("---")
    # --- Experiment 3 ---------------------------------------------------------------------------------------------------------------------
    st.subheader("🔬 Experiment 3: Regel oder Prognose?")
    c1, c2 = st.columns([2, 1])
    with c1:
        art = _regler("radio", "Art des Prognosefehlers", "snv_e3_art", horizontal=True,
                      format_func={"gemeinsam": "alle Mittel gemeinsam (Regler links)", "zufall": "je Klasse zufällig"}.get)
    if art == "zufall":
        with c2:
            seed = _regler("zahl", "Zufalls-Seed der Fehler", "snv_e3_seed")
            st.button("🎲 Neue Fehler würfeln", on_click=PR.randomize_fehler_seed, key="e3_wuerfeln")
        faktoren = P.faktoren_zufaellig(aufgabe.n, int(seed))
        st.caption("Faktoren auf die Mittel (lognormal, Erwartungswert 1, Standardabweichung des Logarithmus 0,2): "
                   + ", ".join(f"Klasse {j + 1}: {z(f, 2)}" for j, f in enumerate(faktoren)))
        ohne = False
    else:
        faktoren = P.faktoren_gemeinsam(aufgabe.n, fehler)
        ohne = fehler == 0
    a3 = _analyse(aufgabe, faktoren)
    m1, m2, m3 = st.columns(3)
    m1.metric("exakte DP mit dieser Prognose", f"{z(a3.geglaubt['Exakte DP'].verlust, 2)} %")
    m2.metric("EMSR-b mit dieser Prognose", f"{z(a3.geglaubt['EMSR-b'].verlust, 2)} %")
    m3.metric("Regelwahl: EMSR-b, richtige Verteilung", f"{z(a3.richtig['EMSR-b'].verlust, 2)} %")
    kind, text = E.verdict_prognose(a3.geglaubt["Exakte DP"].verlust, a3.richtig["EMSR-b"].verlust, a3.geglaubt["EMSR-b"].verlust, ohne,
                                    a3.geglaubt["Exakte DP"].niveaus == a3.optimum.niveaus)
    getattr(st, kind)(text)
    st.markdown("**Dieselbe Aufgabe über alle gemeinsamen Fehler**")
    st.plotly_chart(VIS.build_fehlerkurve(_kurve(aufgabe)), width="stretch", key="e3_kurve")
    raster = tab["mit"]
    seeds = list(raster)
    st.markdown("**Auf je 1500 Zufallsaufgaben (zwei Raster, vorgerechnet): Median des Verlusts der exakten DP mit falscher Prognose**")
    namen = {"+5": "alle Mittel 5 % zu hoch", "-5": "5 % zu niedrig", "+10": "10 % zu hoch", "-10": "10 % zu niedrig", "+20": "20 % zu hoch",
             "-20": "20 % zu niedrig", "+30": "30 % zu hoch", "-30": "30 % zu niedrig", "zufall": "je Klasse zufällig (σ 0,2)"}
    _tabelle([
        {"Fehler": namen[e], "Median Raster 1 / 2": " / ".join(f"{z(raster[s]['fehler'][e]['dp']['median'], 2)} %" for s in seeds),
         "95-%-Wert": " / ".join(f"{z(raster[s]['fehler'][e]['dp']['p95'], 1)} %" for s in seeds),
         "Aufgaben, in denen die Regelwahl mehr kostet": " / ".join(str(raster[s]["regel_teurer"][e]) for s in seeds)}
        for e in namen
    ])
    st.caption("3 bis 6 Klassen, billig zuerst, C von 20 bis 200, erwartete Nachfrage / C von 0,7 bis 2,0. „Regelwahl“: EMSR-b statt exakter DP bei richtiger Verteilung. "
               f"Anderes Modell, anderer Befund: In der [Teilstrecken-Demo]({TEILSTRECKEN}) (Netz, nur lange Fahrten verfälscht) verliert die exakte Rechnung in vier Szenarien bei bis zu 50 % Fehler höchstens 0,42 %.")

    st.markdown("---")
    # --- Experiment 4 ---------------------------------------------------------------------------------------------------------------------
    st.subheader("🔬 Experiment 4: Eine Falle für EMSR-b")
    st.caption("Eigene Aufgabe: C = 60, Klasse 1 zum Preis 1000 (µ = 12,6, Variationskoeffizient 0,15), Klassen 2 und 3 mit µ = 60, "
               "Klasse 3 mit Variationskoeffizient 0,15 (gerundete Normalverteilung; µ ist der Mittelwert vor dem Runden und dem Abschneiden bei 0). "
               "Die Aufgabe wurde gezielt gesucht.")
    c1, c2, c3 = st.columns(3)
    with c1:
        p2 = _regler("slider", "Preis der zweiten Klasse", "snv_e4_p2")
    with c2:
        p3 = _regler("slider", "Preis der dritten Klasse", "snv_e4_p3")
    with c3:
        cv2 = _regler("slider", "Variationskoeffizient Klasse 2 (%)", "snv_e4_cv2")
    f = E.falle(p2, p3, cv2 / 100)
    r4 = f["analyse"].richtig
    m1, m2, m3 = st.columns(3)
    m1.metric("Mittelpreis der Klassen 1 und 2", z(f["mittelpreis"], 1), delta="Rechengröße von EMSR-b", delta_color="off")
    m2.metric("Preis der Klasse 3", z(p3, 0))
    m3.metric("Verlust EMSR-b", f"{z(f['verlust_b'], 2)} %", delta=f"EMSR-a: {z(f['verlust_a'], 2)} %", delta_color="off")
    _tabelle([{"Regel": n, "Niveau 1": str(r4[n].niveaus[0]), "Niveau 2": str(r4[n].niveaus[1]), "Verlust": f"{z(r4[n].verlust, 3)} %"} for n in ("Exakte DP", "EMSR-a", "EMSR-b")])
    kind, text = E.verdict_falle(f["verlust_b"], f["zuviel"])
    getattr(st, kind)(text)
    gleiche = [E.analysiere(W.gleiche_preise(p2, p3, cv=(c, c, c))).richtig["EMSR-b"].verlust for c in (0.15, 0.3, 0.6)]
    st.markdown("**Zum Vergleich: gleiche Streuung in allen drei Klassen** (dieselben Preise, Variationskoeffizient jeweils 0,15 / 0,3 / 0,6): "
                + E.text_gleiche_streuung(gleiche))
    such = tab["suche"]
    st.caption(f"Zufallssuche mit lokaler Verbesserung (drei Klassen, C = 60, p2 / p1 von 0,15 bis 0,6, p3 / p2 von 0,3 bis 1, Variationskoeffizient 0,1 bis 0,8; kein bewiesenes "
               f"Maximum): größter gefundener Verlust von EMSR-b {z(such['gleich_erlaubt']['max_verlust'], 1)} %. Auch wenn der dritte Preis höchstens das 0,7-Fache des zweiten "
               f"ist, wurden noch {z(such['nachbar_0_7']['max_verlust'], 1)} % gefunden: Gleiche Preise sind also keine Voraussetzung für einen großen Verlust.")

    st.markdown("---")
    # --- Experiment 5 ---------------------------------------------------------------------------------------------------------------------
    st.subheader("🔬 Experiment 5: Wie oft kommt das vor?")
    c1, c2 = st.columns(2)
    with c1:
        klassen = _regler("auswahl", "Zahl der Klassen", "snv_e5_klassen")
    with c2:
        familie = _regler("auswahl", "Verteilungsfamilie", "snv_e5_familie", format_func=lambda k: V.FAMILIEN_NAMEN.get(k, "alle"))
    zeilen = [zeile for s in seeds for zeile in raster[s]["zeilen"]]
    h = E.histogramm_auswahl(zeilen, None if klassen == "alle" else int(klassen), None if familie == "alle" else familie)
    st.plotly_chart(VIS.build_histogramm(h["werte"]), width="stretch", key="e5_hist")
    st.caption(f"Vorgerechnet: {z(len(zeilen), 0)} Zufallsaufgaben (zwei Raster), richtige Verteilung, billig zuerst. Median {z(h['median'], 3)} %, 95-%-Wert {z(h['p95'], 2)} %.")
    kind, text = E.verdict_haeufig(h["unter"], h["m"], h["max"])
    getattr(st, kind)(text)

    st.markdown("---")
    st.subheader("🚧 Wo die Annahmen enden")
    st.markdown(
        f"""
| Annahme | Wenn sie nicht gilt | Wer setzt an |
|---|---|---|
| Die Klassen buchen blockweise, billig zuerst | Bei gemischten Ankünften ist dieses Modell nicht mehr exakt, und es zählt, wie man ein Niveau liest. | `annahme-ueber-zeit-demo`; zwei Klassen gemischt in der [Slot-Vergabe-Demo]({REVENUE}) |
| Alle Gebuchten erscheinen | No-Shows und Stornos lassen Slots leer; ob und wie weit sich Überbuchen lohnt, ist eigens zu rechnen. | `ueberbuchung-demo` |
| Die Verteilung ist bekannt | Wird sie aus Verkäufen geschätzt, schneidet die eigene Buchungsgrenze die Daten ab. | `buchungsdaten-entzensieren-demo` |
| Nachfrage je Klasse ist unabhängig | Greifen Kunden zum billigsten offenen Preis, stimmt das Verhaltensmodell der Regel nicht. | `spiral-down-demo`, `grenzerloes-demo` |
| Es gibt eine Prognose | Dann bleiben die Preise oder das Lernen über Abfahrten. | Ansicht „Ohne Prognose“ oben |
| Feste Klassen und Preise | Man kann auch den Preis selbst steuern. | `dynamischer-preis-demo` |
        """
    )
    st.markdown("---")
    with st.expander("📐 Mathematische Formulierung"):
        st.markdown(
            r"""
**Gegeben:** Kapazität $C$, Klassen $j = 1, \dots, n$ mit Preisen $p_1 \ge \dots \ge p_n$ und unabhängigen ganzzahligen Nachfragen $D_j$ mit bekannter
Verteilung; Klasse $n$ bucht vollständig zuerst, Klasse 1 zuletzt. Keine Stornos, einzelne Plätze annehmbar, risikoneutral.
**Gesucht:** Schutzniveaus $y_1 \le \dots \le y_{n-1}$, die den erwarteten Erlös maximieren.

| Symbol | Bedeutung |
|---|---|
| $x$ | freie Plätze |
| $V_j(x)$ | bester erwarteter Erlös der Klassen $1..j$ aus $x$ Plätzen |
| $y_j$ | Plätze, die für die Klassen $1..j$ gegen Klasse $j+1$ frei bleiben |
| $C - y_j$ | Buchungsgrenze für die Klassen $j+1$ und billiger |
            """
        )
        st.latex(r"V_j(x) = \mathbb{E}\left[\, p_j \, u + V_{j-1}(x - u) \right], \quad u = \min\{D_j,\ \max(x - y_{j-1}, 0)\}, \quad V_0 = 0,\ y_0 = 0")
        st.latex(r"y_j = \max\{x : V_j(x) - V_j(x-1) > p_{j+1}\} \quad (\text{sonst } 0)")
        st.markdown("**Littlewood** (zwei Klassen):")
        st.latex(r"y = \max\{x : p_1 \cdot P(D_1 \ge x) > p_2\}")
        st.markdown(r"**EMSR-a** und **EMSR-b** (Normalformel, $\Phi$ Verteilungsfunktion der Standardnormalverteilung, $\mu_k, \sigma_k$ Mittel und Standardabweichung von $D_k$):")
        st.latex(r"y_j^{a} = \sum_{k \le j} \max\!\left(\mu_k + \sigma_k\,\Phi^{-1}\!\left(1 - \tfrac{p_{j+1}}{p_k}\right), 0\right)")
        st.latex(r"y_j^{b} = \mu + \sigma\,\Phi^{-1}\!\left(1 - \tfrac{p_{j+1}}{\bar p}\right), \quad \mu = \sum_{k \le j}\mu_k,\ \ \sigma^2 = \sum_{k \le j}\sigma_k^2,\ \ \bar p = \frac{\sum_{k \le j} p_k \mu_k}{\mu}")
        st.markdown(
            """
Gerundet wird auf ganze Plätze (halbe aufwärts), begrenzt auf 0 bis C; ist der Preisbruch 1 oder größer, ist das Niveau 0.

**Literatur:** van Ryzin und Talluri, *An Introduction to Revenue Management*, INFORMS Tutorials in Operations Research 2005 (Abschnitt 2.3; dort zitiert:
Littlewood 1972 zur Zwei-Klassen-Regel, Belobaba zu EMSR-a und EMSR-b, Brumelle und McGill 1993 zu den Optimalitätsbedingungen im statischen Modell);
Zahlenbeispiel mit vier Klassen nach van Ryzin und McGill, Management Science 46 (2000).
            """
        )


# ============================================================================================================================================
# Ansicht „Ohne Prognose“
# ============================================================================================================================================

def ansicht_ohne():
    tab = _tabellen()
    with st.expander("So funktioniert die Grenze aus den Preisen", expanded=True):
        st.markdown(
            """
1. **Die Frage:** Ohne jede Prognose, was lässt sich **für jede Anfragefolge** zusagen? Maßstab ist der Erlös **bei Vorwissen**: der beste Erlös, wenn man alle
   Anfragen vorab kennte.
2. **Die feste Regel** (nach Ball und Queyranne) setzt Buchungsgrenzen allein aus Preisen und Kapazität. Bei zwei Preisen mit r = billig / teuer bekommt die billige
   Klasse höchstens C / (2 − r) Plätze; zugesagt sind dann mindestens 1 / (2 − r) des Erlöses bei Vorwissen, bei teilbaren Plätzen.
3. **Das Gegenstück** führt die Schutzniveaus nach jeder Abfahrt nach (nach van Ryzin und McGill): hinauf, wenn die geschützten Plätze verlangt wurden, sonst
   hinunter. Es braucht keine Prognose, aber die Verkäufe früherer Abfahrten, und gibt **keine** Zusage je Abfahrt.
            """
        )
    m = PR.wert("snv_o_m")
    cap = PR.wert("snv_o_C")
    a = O.welt(cap, m, PR.wert("snv_o_rmin") / 100, PR.wert("snv_o_mu_teuer") / 100, PR.wert("snv_o_mu_billig") / 100, PR.wert("snv_o_cv") / 100)
    zus = O.zusage_rechnen(a.preise, cap)
    q_g, j_g = zus.arten["gerundet"][1], zus.arten["gerundet"][2]
    start, art, seed = PR.wert("snv_o_start"), PR.wert("snv_o_schritt"), int(PR.wert("snv_o_seed"))

    st.markdown("## 🎯 Ergebnis")
    st.markdown("Preise: " + ", ".join(f"Klasse {k + 1}: **{z(p, 0)}**" for k, p in enumerate(a.preise)) + f"; **{cap}** Slots.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Zusage, ganze Plätze", f"{z(100 * q_g)} %", delta="gegen Vorwissen, gerundete Grenzen", delta_color="off")
    c2.metric("Zusage, teilbare Plätze", f"{z(100 * zus.stetig)} %", delta="gegen Vorwissen, 1 / Summe g", delta_color="off")
    c3.metric("Zusage mit Rundungslos", f"{z(100 * zus.los)} %", delta="gegen Vorwissen, im Mittel über das Los", delta_color="off")
    st.plotly_chart(VIS.build_grenzen({"feste Grenze": zus.arten["gerundet"][0]}, cap), width="stretch", key="ohne_grenzen")
    _tabelle([{"Klasse": str(k + 1), "Preis": z(a.preise[k], 0), "Buchungsgrenze (diese und billigere zusammen)": str(zus.arten["gerundet"][0][k]),
               "stetig": z(zus.grenzen_stetig[k], 2)} for k in range(m)])

    st.markdown("---")
    # --- Experiment 1 -----------------------------------------------------------------------------------------------------------------
    st.subheader("🔬 Experiment 1: Was sich zusagen lässt")
    kind, text = E.verdict_zusage(q_g, zus.stetig, O.folge_text(j_g, m, cap))
    getattr(st, kind)(text)
    folge = BQ.schlechteste_folge(j_g, m, cap)
    verkauft = BQ.verkaeufe([k for k in range(m - 1, -1, -1) for _ in range(folge[k])], list(zus.arten["gerundet"][0]), cap)
    beste, rest = [], cap
    for k in range(m):
        beste.append(min(folge[k], rest))
        rest -= beste[-1]
    st.plotly_chart(VIS.build_folge(verkauft, beste, cap), width="stretch", key="o1_folge")
    st.markdown("**Rundung auf ganze Plätze**")
    _tabelle([{"Buchungsgrenzen": name, "Grenzen": " / ".join(str(b) for b in zus.arten[key][0]), "Zusage": f"{z(100 * zus.arten[key][1])} %"}
              for key, name in (("gerundet", "kaufmännisch gerundet"), ("abgerundet", "abgerundet"), ("aufgerundet", "aufgerundet"))]
             + [{"Buchungsgrenzen": "Los zwischen Auf- und Abrunden", "Grenzen": "mal so, mal so", "Zusage": f"{z(100 * zus.los)} % (Erwartungswert über das Los)"}])
    zt = tab["zusage"]
    st.markdown("**Vorgerechnet: zwei Preise, billig = r · teuer**")
    _tabelle([{"r": z(r, 2), "C": str(c), "gerundet": f"{z(100 * g)} %", "abgerundet": f"{z(100 * ab)} %", "stetig": f"{z(100 * s)} %"}
              for r, c, g, ab, _, s in zt["zellen"]])
    zz = zt["zufall"]
    st.caption(f"{zz['anzahl']} Zufallsaufgaben (2 bis 4 Preise, C 2 bis 12): In {zz['unter']} liegt die Zusage der gerundeten Grenzen unter der stetigen, "
               f"um höchstens {z(zz['groesste_luecke_punkte'])} Prozentpunkte; in {zz['ueber']} darüber.")

    st.markdown("---")
    # --- Experiment 2 -----------------------------------------------------------------------------------------------------------------
    st.subheader("🔬 Experiment 2: Nachführen über Abfahrten")
    st.info("**Was jede Seite kennt.** Feste Grenze: nur die Preise und die Kapazität. Nachführen: die Preise, die Kapazität **und** nach jeder Abfahrt, ob die "
            "geschützten Plätze verlangt wurden; es setzt eine gleichbleibende Welt voraus und dass die billigen Klassen zuerst buchen.")
    n = PR.wert("snv_o_abfahrten")
    v = _verlauf(a, start, n, seed)
    k = O.verlauf_kennzahlen(v, art)
    farben = {"standard": C.FARBE_STANDARD, "abgestimmt": C.FARBE_ABGESTIMMT}
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Ertragssumme nach {n} Abfahrten, Nachführen", f"{z(k['ende'], 2)} %", delta=v.namen[art], delta_color="off")
    c2.metric("dieselbe Summe, feste Grenze", f"{z(k['bq_ende'], 2)} %", delta="Anteil an der exakten DP", delta_color="off")
    c3.metric("bestes festes Niveau für Klasse 1", f"{v.optimum[0]}", delta=f"feste Grenze schützt {v.bq_niveaus[0]}", delta_color="off")
    st.plotly_chart(VIS.build_wege(v.wege, v.namen, farben, v.optimum[0], v.bq_niveaus[0]), width="stretch", key="o2_wege")
    st.caption(f"Linie: Median über {C.FOLGEN} Folgen, Band: 10 bis 90 %. Angezeigt ist das Schutzniveau für Klasse 1.")
    st.plotly_chart(VIS.build_summen(v.bq, v.summen, v.namen, farben), width="stretch", key="o2_summen")
    st.plotly_chart(VIS.build_verteilung({"feste Grenze": v.bq_je_folge, v.namen["standard"]: v.je_folge["standard"], v.namen["abgestimmt"]: v.je_folge["abgestimmt"]},
                                         {"feste Grenze": C.FARBE_BQ, v.namen["standard"]: C.FARBE_STANDARD, v.namen["abgestimmt"]: C.FARBE_ABGESTIMMT}),
                    width="stretch", key="o2_box")
    kind, text = E.verdict_nachfuehren(k["n_star"], k["vorn"], C.FOLGEN, n, k["gleich"])
    getattr(st, kind)(text)
    st.caption(f"Ertragssumme nach {n} Abfahrten in dieser Aufgabe: {v.namen['standard']} {z(float(v.summen['standard'][-1]), 2)} %, "
               f"{v.namen['abgestimmt']} {z(float(v.summen['abgestimmt'][-1]), 2)} %, feste Grenze {z(float(v.bq[-1]), 2)} %.")
    if cap < O.schrittfolge("standard", cap, m)(1):
        st.caption(f"Kleine Abfahrt: Der erste Standardschritt (200/11 ≈ {z(200 / 11)} Plätze) ist größer als die Kapazität {cap}; das Niveau kann "
                   "dann an die Ränder 0 oder C springen. Die Standardfolge stammt aus einem Zahlenbeispiel in Plätzen und ist nicht an C angepasst.")
    st.markdown("**Vorgerechnet: je 400 Zufallsaufgaben mit 40 Folgen, Ertragssumme der Abfahrten 1 bis n in % der exakten DP (Mittel über die Aufgaben)**")
    zeilen = []
    for mm in ("2", "4"):
        for key, name in (("BQ", "feste Grenze"), ("standard_grenze", "Standard, Start an der Grenze"), ("abgestimmt_grenze", "abgestimmt, Start an der Grenze"),
                          ("standard_ohne", "Standard, Start ohne Schutz"), ("standard_alles", "Standard, Start alles geschützt")):
            zeilen.append({"Preise": mm, "Regel": name, **{f"n = {p}": z(w, 1) for p, w in tab["lernen"][mm]["summen"][key].items()}})
    _tabelle(zeilen)
    l2, l4 = tab["lernen"]["2"], tab["lernen"]["4"]
    st.caption(f"„Standard“: Schritt 200/(k+10) wie im Zahlenbeispiel der Quelle; „abgestimmt“: Schritt C/(k+1), auf 150 getrennten Aufgaben gewählt (aus denselben Bereichen). "
               f"Nicht jede Aufgabe: Nach 10 Abfahrten (Standard, Start an der Grenze) liegt das Nachführen in {z(l2['extra']['standard_grenze']['aufgaben']['10']['schlechter'], 0)} % der Aufgaben mit zwei und in "
               f"{z(l4['extra']['standard_grenze']['aufgaben']['10']['schlechter'], 0)} % der Aufgaben mit vier Preisen noch um mehr als 0,5 Punkte hinter der festen Grenze.")
    d = tab["mittel"]["2"]["diff"]
    d4 = tab["mittel"]["4"]["diff"]
    st.markdown(f"**Gegen eine Prognose:** Auf je {z(tab['mittel']['2']['anzahl'], 0)} Zufallsaufgaben (exakte Erwartungswerte) liegt die feste Grenze im Mittel hinter EMSR-b, "
                f"solange alle Mittel gemeinsam um höchstens 50 % falsch sind (zwei Preise: {z(d['-50'], 1)} Punkte bei −50 %, {z(d['0'], 1)} ohne Fehler, {z(d['50'], 1)} bei +50 %; "
                f"vier Preise: {z(d4['-50'], 1)} / {z(d4['0'], 1)} / {z(d4['50'], 1)}). Bei −75 % und bei +100 % ist sie vorn "
                f"(zwei Preise {z(d['-75'], 1)} und {z(d['100'], 1)} Punkte, vier Preise {z(d4['-75'], 1)} und {z(d4['100'], 1)}). "
                "Eine Zusage ist keine Aussage über den mittleren Erlös.")
    st.caption("An der Klassengrenze nachzurechnen kann bei mehr als zwei Preisen die zusagbare Quote heben (bleibt die billigste Klasse aus, steigt sie); "
               "was das für den mittleren Erlös bedeutet, ist hier nicht gemessen.")

    st.markdown("---")
    # --- Experiment 3 -----------------------------------------------------------------------------------------------------------------
    st.subheader("🔬 Experiment 3: Wenn die Welt kippt")
    faktor, zeit, konstant = PR.wert("snv_o_faktor"), PR.wert("snv_o_zeit"), PR.wert("snv_o_konstant")
    art3 = "konstant" if konstant else art
    s = _sprung(a, float(faktor), int(zeit), art3, start, seed)
    ab = max(s.zeitpunkt - 50, 0)
    st.plotly_chart(VIS.build_sprung(s, ab), width="stretch", key="o3_erloes")
    st.plotly_chart(VIS.build_quote(s, ab), width="stretch", key="o3_quote")
    kind, text = E.verdict_kippt(float(faktor), s.nach["feste Grenze"], s.nach["Nachführen"], s.name, s.fenster, s.q, s.unter["Nachführen"], s.unter["feste Grenze"], s.gesamt)
    getattr(st, kind)(text)
    st.caption(f"{C.FOLGEN} Folgen über {s.zeitpunkt} + {C.SPRUNG_DANACH} Abfahrten; gezählt über alle. Die feste Grenze kann unter ihre eigene Zusage nicht fallen.")
    st.markdown("**Vorgerechnet: Sprung nach 200 Abfahrten, je 400 Zufallsaufgaben, Erlös in % der DP des neuen Zustands**")
    _tabelle([{"teure Nachfrage": sp.replace("x", "×"), "Preise": mm, "Regel": name,
               "Abfahrten 201 bis 225": z(tab["sprung"][mm][sp][key]["201-225"], 1), "201 bis 300": z(tab["sprung"][mm][sp][key]["201-300"], 1)}
              for sp in ("x0,5", "x2") for mm in ("2", "4")
              for key, name in (("BQ", "feste Grenze"), ("standard", "Standard"), ("abgestimmt", "abgestimmt"), ("konstant", "konstant (auf Sprüngen ×2 und ×0,5 gewählt)"))])

    if PR.wert("snv_o_gegenfolge"):
        st.markdown("### Gegenfolge")
        leer = _regler("slider", "Abfahrten ohne teure Nachfrage davor", "snv_o_leer")
        g = O.gegenfolge(a, art, start, int(leer))
        st.markdown(f"Erst **{leer}** Abfahrt(en), in denen keine teure Anfrage kommt: Das Nachführen ({g.name}) "
                    f"{E.text_gegenfolge(g.theta_start[0], g.theta[0])}. Dann stellen alle Klassen je {cap} Anfragen, billig zuerst.")
        kind, text = E.verdict_gegenfolge(g.quote_lern, g.quote_bq, int(leer))
        getattr(st, kind)(text)
        st.caption("Wert des Nachführens im Erwartungswert über das Rundungslos. Ob und wie weit das Niveau sinkt, hängt an Startwert und Schrittweite.")
    else:
        st.caption("Der Schalter „Gegenfolge zeigen“ (Seitenleiste) blendet eine Anfragefolge ein, die gegen das Nachführen konstruiert ist.")

    st.markdown("---")
    st.subheader("🚧 Wo die Annahmen enden")
    st.markdown(
        f"""
| Annahme | Wenn sie nicht gilt | Wer setzt an |
|---|---|---|
| Ein Slot je Anfrage, keine Stornos, kein Ausweichen zwischen Klassen | Die Zusage ist so nicht gezeigt. | nicht behandelt |
| Das Nachführen sieht eine gleichbleibende Welt | Nach einem Sprung muss es neu lernen. Bei halbierter teurer Nachfrage und zwei Preisen lag es mit Standard- und abgestimmter Schrittfolge in den ersten 25 Abfahrten danach im Mittel hinter der festen Grenze, mit konstanter Schrittweite (auf Sprüngen ×2 und ×0,5 gewählt) nicht (Experiment 3). | nur ein einzelner Sprung gemessen |
| Billig bucht zuerst (Nachführen) | Bei gemischter Reihenfolge ist nichts zugesagt und hier nichts gemessen. | `annahme-ueber-zeit-demo` |
| Unabhängige Nachfrage je Klasse | Greifen Kunden zum billigsten offenen Preis, ist weder Zusage noch Lernen dafür gemacht. | `spiral-down-demo` |
| Wenige feste Preisklassen | Kommen beliebige Werte je Anfrage, braucht es Preise statt Klassen. | [Online-Allokation]({ONLINE_ALLOKATION}) |
| Prognose ganz oder gar nicht | Man kann einer Prognose teilweise vertrauen. | [Entscheiden mit Vorhersagen]({VORHERSAGEN}) |
        """
    )
    st.markdown("---")
    with st.expander("📐 Mathematische Formulierung"):
        # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/plaetze-freihalten-erklaert.json, nicht von Hand ändern)
        st.markdown(
            r"""
**Lesehilfe.** Gegeben sind eine begrenzte Zahl von Plätzen und Preisklassen, dazu in der Ansicht „Mit Prognose“ die Verteilung der Nachfrage; gesucht ist, wie viele Plätze man für die teureren Klassen freihält. In der Ansicht „Ohne Prognose“ sind nur die Preise bekannt.

| Symbol | Bedeutung |
|---|---|
| $C$ | Zahl der Plätze einer Abfahrt |
| $p_j$, $D_j$ | Preis und Nachfrage der Klasse j; die erste Klasse ist die teuerste |
| $y_j$ | Plätze, die für die Klassen bis j gegen die nächstbilligere frei bleiben |
| $V_j(x)$ | bester erwarteter Erlös der Klassen bis j aus x freien Plätzen |
| $c$ | zugesagter Anteil am Erlös, den man mit Vorwissen erzielt hätte |
| $\theta_i$ | nach jeder Abfahrt nachgeführtes Schutzniveau |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/plaetze-freihalten-erklaert.html#fachleute)
            """
        )
        # erklaerseite:lesehilfe:end
        st.markdown(
            r"""
**Gegeben:** $C$ Plätze, Preise $f_1 > \dots > f_m$, je Anfrage ein Platz, sofort und unwiderruflich. **Gesucht:** Buchungsgrenzen $b_i$ (höchstens $b_i$ Annahmen
aus den Klassen $i..m$ zusammen, $b_1 = C$), deren schlechtester Quotient aus Erlös und Erlös bei Vorwissen über alle Anfragefolgen möglichst groß ist.

| Symbol | Bedeutung |
|---|---|
| $g_i$ | $1 - f_{i+1}/f_i$ für $i < m$, $g_m = 1$ |
| $y_i$ | stetiges Schutzniveau für die Klassen $1..i$ |
| $c$ | Zusage (garantierter Anteil am Erlös bei Vorwissen) |
| $\theta_i$ | nachgeführtes Schutzniveau, $\gamma_k$ Schritt nach Abfahrt $k$ |
            """
        )
        st.latex(r"y_i = C \cdot \frac{g_1 + \dots + g_i}{g_1 + \dots + g_m}, \qquad c = \frac{1}{g_1 + \dots + g_m}")
        st.markdown(r"Für feste (auch ganze) Grenzen $b$ mit $b_{m+1} = 0$ ist die Zusage das Minimum über die Folgen „je $C$ Anfragen der Klassen $m$ bis $j$“:")
        st.latex(r"c(b) = \min_j \frac{\sum_{k \ge j} f_k \,(b_k - b_{k+1})}{f_j \, C}")
        st.markdown(r"**Nachführen** nach jeder Abfahrt, mit dem Ereignis $A_i = \{D_1 \ge \theta_1,\ D_1 + D_2 \ge \theta_2, \dots, D_1 + \dots + D_i \ge \theta_i\}$ (an den gelosten ganzen Niveaus geprüft):")
        st.latex(r"\theta_i \leftarrow \min\Big(C,\ \max\big(0,\ \theta_i + \gamma_k\,(\mathbf{1}[A_i] - f_{i+1}/f_1)\big)\Big)")
        st.markdown(
            """
Gesteuert wird mit dem laufenden Maximum der Niveaus; ganze Plätze entstehen je Niveau per Los. Konvergenz im Sinn der Quelle setzt unter anderem stationäre,
unabhängige Nachfrage, eine unbeschränkte Schrittsumme und eine endliche Quadratsumme voraus; die konstante Schrittweite erfüllt das nicht.

**Literatur:** Ball und Queyranne (erschienen in Operations Research 57, 2009), zitiert nach Lan, *Robust Revenue Management with Limited Information*,
Dissertation University of Maryland 2008 (Kapitel 3: feste Buchungsgrenzen, Los beim Runden, Anpassen während der Buchung; Lan führt das Arbeitspapier von 2006 an); van Ryzin und McGill, Management Science 46
(2000) (Nachführen, Voraussetzungen der Konvergenz, Schrittfolge 200/(k+10) aus den dortigen Versuchen).
            """
        )


if ansicht == C.ANSICHT_MIT:
    ansicht_mit()
else:
    ansicht_ohne()

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
