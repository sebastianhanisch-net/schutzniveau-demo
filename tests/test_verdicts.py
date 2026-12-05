"""Verdikte an von Hand gesetzten Werten: jede Art, jede Schwelle und jede genannte Zahl."""

import pytest

import snv_evaluation as E


def test_platzwert_in_allen_faellen():
    kind, text = E.verdict_platz(30, 10.0, 30)
    assert kind == "warning" and "Alle 30 Plätze" in text and "10,0" in text
    kind, text = E.verdict_platz(0, 10.0, 30)
    assert kind == "info" and "lohnt nicht" in text
    kind, text = E.verdict_platz(12, 10.4, 30)
    assert kind == "success" and "**12 Plätze**" in text and "mehr als ihre erwartete Nachfrage 10,4" in text
    kind, text = E.verdict_platz(8, 10.4, 30)
    assert kind == "success" and "weniger als" in text
    kind, text = E.verdict_platz(10, 10.4, 30)
    assert kind == "info" and "gerade die erwartete Nachfrage" in text
    assert E.verdict_platz(11, 10.5, 30)[0] == "info"                   # 10,5 rundet auf 11
    assert "**1 Platz**" in E.verdict_platz(1, 5.0, 30)[1]


def test_viele_klassen():
    assert E.verdict_viele((5, 16), (5, 16), (5, 16), 0.0, 0.0) == ("info", "Kein Unterschied: EMSR-a, EMSR-b und die exakte Rechnung schützen hier gleich.")
    kind, text = E.verdict_viele((17, 44), (17, 40), (17, 51), 0.015, 0.098)
    assert kind == "success" and "**7 Plätze**" in text and "0,098 %" in text
    kind, text = E.verdict_viele((14, 14), (14, 14), (14, 57), 0.0, 6.936)
    assert kind == "warning" and "**6,94 %**" in text and "**0,00 %**" in text and "43 Plätze" in text
    assert E.verdict_viele((1,), (2,), (2,), 0.5, 0.2)[0] == "warning"           # die Schwelle 0,5 gehört zur Warnung
    assert E.verdict_viele((1,), (2,), (2,), 0.49, 0.2)[0] == "success"


def test_prognose_in_allen_faellen():
    kind, text = E.verdict_prognose(0.0, 0.1, 0.1, True, True)
    assert kind == "info" and "Ohne Prognosefehler" in text and "0,10 %" in text
    kind, text = E.verdict_prognose(0.01, 0.02, 0.02, False, True)
    assert kind == "info" and "fast nichts" in text and "ändern sich durch den Fehler nicht." in text
    kind, text = E.verdict_prognose(0.0, 0.0, 0.0, False, False)
    assert "ändern sich durch den Fehler, am erwarteten Erlös ändert das hier fast nichts." in text and "durch den Fehler nicht" not in text
    kind, text = E.verdict_prognose(3.0, 0.1, 3.1, False, False)
    assert kind == "warning" and "kostet die falsche Prognose **3,00 %**" in text and "schlechter als EMSR-b" not in text
    kind, text = E.verdict_prognose(0.0, 0.49, 0.49, False, True)
    assert kind == "warning" and "Regel mehr" in text
    kind, text = E.verdict_prognose(1.0, 1.02, 1.02, False, False)
    assert kind == "info" and "etwa gleich" in text
    kind, text = E.verdict_prognose(3.0, 0.1, 2.0, False, False)
    assert "schlechter als EMSR-b mit derselben" in text and "„exakt“ heißt exakt für die geglaubte Verteilung" in text


def test_gleiche_streuung_deutet_nur_was_zutrifft():
    assert E.text_gleiche_streuung((0.2, 1.81, 4.68)).endswith("ist der Verlust bei 0,6 also größer als bei 0,3 und 0,15, auch ohne Ungleichheit.")
    for werte in ((0.0, 0.0, 0.0), (0.1, 0.2, 0.3), (0.3, 0.2, 0.1)):
        text = E.text_gleiche_streuung(werte)
        assert "größer als" not in text and "wenig (unter 0,5 %)" in text, werte
    for werte in ((2.0, 1.0, 3.0), (0.0, 0.0, 0.7), (1.0, 1.0, 1.0)):
        assert E.text_gleiche_streuung(werte).endswith(" %."), werte       # keine Deutung


def test_text_gegenfolge():
    assert E.text_gegenfolge(3.0, 0.0) == "senkt das Schutzniveau für Klasse 1 von **3,00** auf **0,00**"
    assert E.text_gegenfolge(0.0, 0.0) == "lässt das Schutzniveau für Klasse 1 bei **0,00**"
    assert E.text_gegenfolge(1.0, 2.0).startswith("hebt")


def test_falle():
    kind, text = E.verdict_falle(6.9, 43)
    assert kind == "warning" and "**43 Plätze** zu viel" in text and "**6,90 %**" in text
    assert "neben den besten Niveaus" in E.verdict_falle(1.5, 0)[1]
    assert E.verdict_falle(1.0, 3)[0] == "info" and E.verdict_falle(0.1, 3)[0] == "info"
    assert E.verdict_falle(0.099, 0)[0] == "success"


def test_haeufigkeit():
    kind, text = E.verdict_haeufig(2998, 3000, 1.36)
    assert kind == "info" and "**2998 von 3000**" in text and "1,36 %" in text
    assert "keine Aufgabe" in E.verdict_haeufig(0, 0, 0.0)[1]


def test_zusage():
    kind, text = E.verdict_zusage(2 / 3, 2 / 3, "Folge.")
    assert kind == "success" and "**66,7 %** des Erlöses bei Vorwissen" in text and "nichts" in text and text.endswith("Folge.")
    kind, text = E.verdict_zusage(0.5, 4 / 7, "Folge.")
    assert kind == "info" and "**50,0 %**" in text and "57,1 %" in text


def test_nachfuehren():
    assert E.verdict_nachfuehren(None, 3, 100, 200, True)[0] == "info"
    kind, text = E.verdict_nachfuehren(None, 3, 100, 10, False)
    assert kind == "warning" and "Am Ende der 10 Abfahrten" in text and "die feste Grenze vorn" in text and "in 3 von 100 Folgen" in text
    kind, text = E.verdict_nachfuehren(38, 100, 100, 500, False)
    assert kind == "success" and "Ab Abfahrt **38**" in text and "in 100 von 100" in text and "500" in text


def test_kippt():
    kind, text = E.verdict_kippt(0.5, 95.06, 93.38, "Schritt 200/(k+10)", 25, 0.665, 83, 0, 30000)
    assert kind == "warning" and "In den ersten 25 Abfahrten nach dem Sprung" in text and "**95,1 %**" in text and "**93,4 %**" in text
    assert "66,5 %" in text and "83 von 30.000" in text and "feste Grenze in 0." in text
    kind, text = E.verdict_kippt(2.0, 85.0, 96.0, "x", 25, 0.665, 0, 0, 100)
    assert kind == "info"
    assert E.verdict_kippt(1.0, 99.0, 99.0, "x", 25, 0.6, 1, 0, 10)[1].startswith("Ohne Sprung (Faktor 1)")
    assert E.verdict_kippt(2.0, 90.0, 89.5, "x", 25, 0.6, 1, 0, 10)[0] == "info"        # bis 0,5 Punkte keine Warnung


@pytest.mark.parametrize("lern, bq, art, wort", [(0.5, 2 / 3, "warning", "konstruiert"), (0.7, 2 / 3, "info", "schadet die Folge"),
                                                 (2 / 3, 2 / 3, "info", "gleich viel")])
def test_gegenfolge(lern, bq, art, wort):
    kind, text = E.verdict_gegenfolge(lern, bq, 1)
    assert kind == art and wort in text and "Nach einer Abfahrt" in text
    assert "Nach 3 Abfahrten" in E.verdict_gegenfolge(lern, bq, 3)[1]
