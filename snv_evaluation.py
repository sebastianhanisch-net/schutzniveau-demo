"""Auswertung der Ansicht „Mit Prognose“ und alle Verdikte (reine Funktionen: (Art, Text), die App ruft st.<Art>(Text))."""

import math
from dataclasses import dataclass

import numpy as np

import snv_dp as DP
import snv_prognose as P
import snv_regeln as R
import snv_welt as W
from snv_format import plaetze, z

SCHWELLE_ERLOES = 0.5      # Prozent: darunter heißt es „der Erlös fast nicht“ (Experiment 2; Preset-Werte liegen deutlich darunter oder darüber)
SCHWELLE_NULL = 0.05       # Prozentpunkte: „fast nichts“ bzw. „gleich“ (Experiment 3)
REGELN = ("Exakte DP", "EMSR-a", "EMSR-b", "Ohne Schutz")


@dataclass(frozen=True)
class Regelergebnis:
    niveaus: tuple
    wert: float
    verlust: float          # Prozent der exakten DP bei richtiger Verteilung


@dataclass(frozen=True)
class Analyse:
    aufgabe: W.Aufgabe
    faktoren: tuple         # Faktoren auf die geglaubten Mittel
    optimum: DP.DPErgebnis  # exakte DP bei richtiger Verteilung
    richtig: dict           # Regeln, gerechnet mit der richtigen Verteilung
    geglaubt: dict          # Regeln, gerechnet mit der verfälschten Prognose (ohne Fehler gleich `richtig`)


def regelniveaus(preise, pms, C: int) -> dict:
    """Schutzniveaus aller Regeln, gerechnet mit den Verteilungen `pms`."""
    mom = [R.momente(p) for p in pms]
    return {
        "Exakte DP": tuple(DP.loese(preise, pms, C).niveaus),
        "EMSR-a": tuple(R.emsr_a(preise, mom, C)),
        "EMSR-b": tuple(R.emsr_b(preise, mom, C)),
        "Ohne Schutz": (0,) * (len(preise) - 1),
    }


def _bewerte(preise, wahr, C, optimum, niveaus: dict) -> dict:
    aus = {}
    for name, y in niveaus.items():
        wert = DP.wert_der_niveaus(preise, wahr, C, y)
        aus[name] = Regelergebnis(tuple(y), wert, DP.verlust_prozent(optimum, wert))
    return aus


def analysiere(a: W.Aufgabe, faktoren=None) -> Analyse:
    faktoren = tuple(faktoren) if faktoren is not None else (1.0,) * a.n
    wahr = W.pmfs(a)
    opt = DP.loese(a.preise, wahr, a.C)
    richtig = _bewerte(a.preise, wahr, a.C, opt.wert, regelniveaus(a.preise, wahr, a.C))
    if all(f == 1.0 for f in faktoren):
        geglaubt = richtig
    else:
        geglaubt = _bewerte(a.preise, wahr, a.C, opt.wert, regelniveaus(a.preise, W.pmfs(a, faktoren), a.C))
    return Analyse(a, faktoren, opt, richtig, geglaubt)


def fehlerkurve(a: W.Aufgabe, fehler=tuple(range(-30, 31, 5))) -> list:
    """Verlust von exakter DP und EMSR-b mit gemeinsamem Mittelwertfehler."""
    rows = []
    for e in fehler:
        an = analysiere(a, P.faktoren_gemeinsam(a.n, e))
        rows.append({"fehler": e, "dp": an.geglaubt["Exakte DP"].verlust, "emsr_b": an.geglaubt["EMSR-b"].verlust,
                     "regel": an.richtig["EMSR-b"].verlust})
    return rows


def platzwert(p_verhaeltnis: float, mittel: float, streuung: float, C: int) -> dict:
    """Experiment 1: zwei Klassen. Wert des x-ten freigehaltenen Platzes p1 * P(D1 >= x), x = 1..C, und Littlewood."""
    import snv_verteilung as V

    p1 = 1000.0
    p2 = p1 * p_verhaeltnis
    pm = V.negbin(mittel, streuung)
    mindestens = np.cumsum(pm[::-1])[::-1]
    x = np.arange(1, C + 1)
    wert = np.array([p1 * mindestens[i] if i < len(mindestens) else 0.0 for i in x])
    return {"x": x, "wert": wert, "p2": p2, "y": R.littlewood(pm, p1, p2, C), "mittel": R.momente(pm)[0], "C": C}


def falle(p2: float, p3: float, cv2: float) -> dict:
    """Experiment 4: zwei gleiche (oder fast gleiche) untere Preise mit ungleicher Streuung."""
    a = W.gleiche_preise(p2, p3, cv2)
    an = analysiere(a)
    # Derselbe Mittelpreis wie in der Regel: gewichtet mit den Mitteln der gerundeten, gestutzten Verteilungen, nicht mit den Eingaben.
    mittelpreis = R.emsr_b_stetig(a.preise, [R.momente(p) for p in W.pmfs(a)], 1)[3]
    return {"analyse": an, "mittelpreis": mittelpreis, "verlust_b": an.richtig["EMSR-b"].verlust, "verlust_a": an.richtig["EMSR-a"].verlust,
            "zuviel": an.richtig["EMSR-b"].niveaus[1] - an.richtig["Exakte DP"].niveaus[1]}


def histogramm_auswahl(raster: list, klassen: int | None, familie: str | None) -> dict:
    """Experiment 5 auf den eingefrorenen Rasteraufgaben: Zeilen (n, C, familie, verlust_b, verlust_a, verlust_ohne)."""
    zeilen = [r for r in raster if (klassen is None or r[0] == klassen) and (familie is None or r[2] == familie)]
    werte = [r[3] for r in zeilen]
    return {"werte": werte, "m": len(werte), "unter": sum(v < 1.0 for v in werte), "max": max(werte) if werte else 0.0,
            "median": float(np.median(werte)) if werte else 0.0, "p95": float(np.quantile(werte, 0.95)) if werte else 0.0}


def zusammenfassung(werte) -> dict:
    a = np.asarray(werte, dtype=float)
    return {"median": float(np.median(a)), "mittel": float(a.mean()), "p95": float(np.quantile(a, 0.95)), "max": float(a.max()),
            "unter1": int((a < 1.0).sum()), "anzahl": int(a.size)}


# --- Verdikte ---------------------------------------------------------------------------------------------------------------------------------

def verdict_platz(y: int, mittel: float, C: int) -> tuple:
    gerundet = math.floor(mittel + 0.5)
    m = z(mittel)
    if y >= C:
        return "warning", f"Klasse 2 wird gar nicht angenommen: Alle {plaetze(C)} bleiben für die teure Klasse frei (erwartete Nachfrage {m})."
    if y == 0:
        return "info", f"Der Schutz lohnt nicht: Schon der erste freigehaltene Platz ist höchstens so viel wert wie eine sichere Buchung der Klasse 2 (erwartete Nachfrage der teuren Klasse {m})."
    if y > gerundet:
        return "success", f"Für die teure Klasse bleiben **{plaetze(y)}** frei, mehr als ihre erwartete Nachfrage {m}."
    if y < gerundet:
        return "success", f"Für die teure Klasse bleiben **{plaetze(y)}** frei, weniger als ihre erwartete Nachfrage {m}."
    return "info", f"Hier hält man gerade die erwartete Nachfrage frei: {plaetze(y)} bei erwarteten {m}."


def verdict_viele(opt, a, b, verlust_a: float, verlust_b: float) -> tuple:
    if tuple(opt) == tuple(a) == tuple(b):
        return "info", "Kein Unterschied: EMSR-a, EMSR-b und die exakte Rechnung schützen hier gleich."
    daneben = max(abs(x - y) for regel in (a, b) for x, y in zip(regel, opt))
    groesster = max(verlust_a, verlust_b)
    if groesster < SCHWELLE_ERLOES:
        return "success", f"Die Niveaus liegen bis zu **{plaetze(daneben)}** daneben, der Erlös fast nicht (höchstens {z(groesster, 3)} % Verlust)."
    return "warning", f"EMSR-b verliert **{z(verlust_b, 2)} %**, EMSR-a **{z(verlust_a, 2)} %** gegen die exakte Rechnung (Niveaus bis zu {plaetze(daneben)} daneben)."


def verdict_prognose(verlust_dp_falsch: float, verlust_regel: float, verlust_emsr_falsch: float, ohne_fehler: bool, niveaus_gleich: bool) -> tuple:
    """verlust_dp_falsch: exakte Rechnung mit falscher Prognose; verlust_regel: EMSR-b mit richtiger Verteilung;
    niveaus_gleich: die exakte Rechnung schützt mit der falschen Prognose genauso wie mit der richtigen."""
    f, r, e = z(verlust_dp_falsch, 2), z(verlust_regel, 2), z(verlust_emsr_falsch, 2)
    if ohne_fehler:
        return "info", f"Ohne Prognosefehler bleibt nur die Wahl der Regel: EMSR-b verliert {r} % gegen die exakte Rechnung."
    zusatz = f" EMSR-b mit derselben falschen Prognose verliert {e} %."
    if verlust_dp_falsch > verlust_emsr_falsch + SCHWELLE_NULL:
        zusatz += " Hier ist die exakte Rechnung mit falscher Prognose also schlechter als EMSR-b mit derselben: „exakt“ heißt exakt für die geglaubte Verteilung."
    if verlust_dp_falsch < SCHWELLE_NULL and verlust_regel < SCHWELLE_NULL:
        folge = ("die Schutzniveaus der exakten Rechnung ändern sich durch den Fehler nicht." if niveaus_gleich else
                 "die Schutzniveaus der exakten Rechnung ändern sich durch den Fehler, am erwarteten Erlös ändert das hier fast nichts.")
        return "info", f"Hier kosten Prognosefehler (exakte Rechnung: {f} %) und Regelwahl ({r} %) fast nichts; {folge}" + zusatz
    if verlust_dp_falsch > verlust_regel + SCHWELLE_NULL:
        return "warning", f"Hier kostet die falsche Prognose **{f} %** (exakte Rechnung), die Wahl der Regel {r} %." + zusatz
    if verlust_regel > verlust_dp_falsch + SCHWELLE_NULL:
        return "warning", f"Hier kostet die Regel mehr als dieser Prognosefehler: EMSR-b statt exakt {r} %, falsche Prognose {f} %." + zusatz
    return "info", f"Beide etwa gleich: falsche Prognose {f} %, Wahl der Regel {r} %." + zusatz


def verdict_falle(verlust_b: float, zuviel: int) -> tuple:
    if verlust_b > 1.0:
        was = f"EMSR-b hält **{plaetze(zuviel)}** zu viel gegen Klasse 3 frei" if zuviel > 0 else "EMSR-b liegt neben den besten Niveaus"
        return "warning", f"{was} und verliert **{z(verlust_b, 2)} %**."
    if verlust_b >= 0.1:
        return "info", f"EMSR-b verliert hier nur wenig ({z(verlust_b, 2)} %)."
    return "success", f"Hier schadet das Mitteln nicht: EMSR-b verliert {z(verlust_b, 3)} %."


def text_gleiche_streuung(verluste) -> str:
    """Experiment 4: Verluste von EMSR-b bei gleicher Streuung 0,15 / 0,3 / 0,6 in allen Klassen; ein Deutungssatz nur, wenn er zutrifft."""
    a, b, c = verluste
    text = f"EMSR-b verliert {z(a, 2)} / {z(b, 2)} / {z(c, 2)} %."
    if a < b < c and c >= SCHWELLE_ERLOES:
        return text + " Bei diesen Preisen ist der Verlust bei 0,6 also größer als bei 0,3 und 0,15, auch ohne Ungleichheit."
    if max(verluste) < SCHWELLE_ERLOES:
        return text + f" Bei diesen Preisen kostet das Mitteln bei gleicher Streuung wenig (unter {z(SCHWELLE_ERLOES)} %)."
    return text


def text_gegenfolge(niveau_vorher: float, niveau_nachher: float) -> str:
    """Was die Abfahrten ohne teure Nachfrage mit dem Schutzniveau für Klasse 1 machen."""
    if abs(niveau_vorher - niveau_nachher) < 1e-9:
        return f"lässt das Schutzniveau für Klasse 1 bei **{z(niveau_nachher, 2)}**"
    wort = "senkt" if niveau_nachher < niveau_vorher else "hebt"
    return f"{wort} das Schutzniveau für Klasse 1 von **{z(niveau_vorher, 2)}** auf **{z(niveau_nachher, 2)}**"


def verdict_haeufig(unter: int, m: int, schlimmste: float) -> tuple:
    if m == 0:
        return "info", "In dieser Auswahl liegt keine Aufgabe."
    return "info", (f"In **{unter} von {m}** Aufgaben dieser Auswahl liegt EMSR-b unter 1 % Verlust; die schlechteste verliert {z(schlimmste, 2)} %. "
                    "Gezielte Suche mit drei Klassen fand größere Verluste (Experiment 4).")


def verdict_zusage(ganz: float, stetig: float, folge_text: str) -> tuple:
    if abs(ganz - stetig) < 1e-9:
        return "success", (f"Zugesagt sind **{z(100 * ganz)} %** des Erlöses bei Vorwissen. Die Rundung auf ganze Plätze kostet hier nichts. "
                           f"Schlechteste Folge: {folge_text}")
    return "info", (f"Zugesagt sind mit ganzen Plätzen **{z(100 * ganz)} %** des Erlöses bei Vorwissen (mit teilbaren Plätzen {z(100 * stetig)} %). "
                    f"Schlechteste Folge: {folge_text}")


def verdict_nachfuehren(n_star, vorn: int, folgen: int, abfahrten: int, gleich: bool) -> tuple:
    """n_star: erste Abfahrt, ab der das Nachführen in der mittleren Ertragssumme bis zum Ende vorn bleibt (None: am Ende hinten)."""
    if gleich:
        return "info", f"Beide gleichauf: Über {abfahrten} Abfahrten unterscheidet sich die mittlere Ertragssumme praktisch nicht."
    if n_star is None:
        return "warning", (f"Am Ende der {abfahrten} Abfahrten liegt in der mittleren Ertragssumme ({folgen} Folgen) die feste Grenze vorn ("
                           f"einzeln liegt das Nachführen am Ende in {vorn} von {folgen} Folgen vorn).")
    return "success", (f"Ab Abfahrt **{n_star}** liegt das Nachführen in der mittleren Ertragssumme ({folgen} Folgen) bis zum Ende der "
                       f"{abfahrten} gerechneten Abfahrten vor der festen Grenze; am Ende in {vorn} von {folgen} Folgen.")


def verdict_kippt(faktor: float, x_bq: float, x_lern: float, name: str, fenster: int, q: float, unter_lern: int, unter_bq: int, gesamt: int) -> tuple:
    kopf = f"In den ersten {fenster} Abfahrten nach dem Sprung" if faktor != 1.0 else f"Ohne Sprung (Faktor 1), in den {fenster} Abfahrten nach dem Zeitpunkt"
    text = (f"{kopf}: feste Grenze **{z(x_bq)} %**, Nachführen ({name}) **{z(x_lern)} %** der exakten Rechnung{' für den neuen Zustand' if faktor != 1.0 else ''}. "
            f"Unter die ganzzahlige Zusage {z(100 * q)} % fiel das Nachführen in {z(unter_lern, 0)} von {z(gesamt, 0)} Abfahrten, "
            f"die feste Grenze in {z(unter_bq, 0)}.")
    if x_bq > x_lern + 0.5:
        return "warning", text
    return "info", text


def verdict_gegenfolge(x_lern: float, x_bq: float, leer: int) -> tuple:
    vorher = "einer Abfahrt" if leer == 1 else f"{leer} Abfahrten"
    anfang = f"Nach {vorher} ohne teure Nachfrage holt das Nachführen auf dieser Folge **{z(100 * x_lern)} %** des Erlöses bei Vorwissen, die feste Grenze **{z(100 * x_bq)} %**."
    if x_lern < x_bq - 1e-9:
        return "warning", anfang + " Diese Folge ist gegen das Nachführen konstruiert."
    if x_lern > x_bq + 1e-9:
        return "info", anfang + " Hier schadet die Folge dem Nachführen nicht."
    return "info", anfang + " Beide holen hier gleich viel."
