"""Rechnungen der Ansicht „Ohne Prognose“: Abfahrten simulieren, Nachführen gegen die feste Grenze, Nachfragesprung, Gegenfolge.

Wahrheit ist die exakte DP des statischen Modells (billig bucht zuerst, unabhängige gerundete Normalnachfrage). Erlöse werden auf denselben
Nachfragefolgen verglichen: Ertrag in % = 100 + 100 * (Ertrag der Regel - Ertrag der DP-Niveaus) / erwarteter Erlös der DP."""

from dataclasses import dataclass
from itertools import product

import numpy as np

import snv_bq as BQ
import snv_constants as C
import snv_dp as DP
import snv_nachfuehren as N
import snv_verteilung as V
import snv_welt as W
from snv_rng import uniform_block

# Die „abgestimmte“ Schrittfolge a*C/(k+b) wurde auf 150 getrennten Zufallsaufgaben gewählt (tools/snv_make_tables.py, prüft die Wahl).
ABGESTIMMT_A, ABGESTIMMT_B = C.ABGESTIMMT_A, C.ABGESTIMMT_B
STANDARD_A, STANDARD_B = 200.0, 10.0          # Zahlenbeispiel bei van Ryzin/McGill, in Plätzen
KONSTANT_C = C.KONSTANT_C                     # konstanter Schritt c*C je Zahl der Klassen, auf Aufgaben mit Sprüngen x2 und x0,5 gewählt


def welt(Cap: int, m: int, r_min: float, mu_teuer: float, mu_billig: float, cv: float) -> W.Aufgabe:
    """m Preise gleichmäßig zwischen 1000 und r_min * 1000; teure Nachfrage mu_teuer * C, die billigeren Klassen zusammen mu_billig * C."""
    preise = tuple(float(1000.0 * v) for v in np.linspace(1.0, r_min, m))
    mittel = (mu_teuer * Cap,) + (mu_billig * Cap / (m - 1),) * (m - 1)
    return W.Aufgabe(preise, tuple(float(x) for x in mittel), "normal", (cv,) * m, int(Cap))


def schrittfolge(art: str, Cap, m: int) -> N.Schrittfolge:
    """art: 'standard', 'abgestimmt' oder 'konstant'. Cap: Skalar oder Spalte (Zeilen, 1)."""
    if art == "standard":
        return N.schritt_a_durch_k_plus_b(STANDARD_A, STANDARD_B, "Schritt 200/(k+10)")
    if art == "abgestimmt":
        a = "" if ABGESTIMMT_A == 1 else f"{ABGESTIMMT_A:g}".replace(".", ",") + " · "
        return N.schritt_a_durch_k_plus_b(ABGESTIMMT_A * Cap, ABGESTIMMT_B, f"Schritt {a}C/(k+{ABGESTIMMT_B:g})")
    if art == "konstant":
        c = KONSTANT_C[m]
        return N.schritt_konstant(c * Cap, f"konstanter Schritt {c:g}·C".replace(".", ","))
    raise ValueError(art)


def startwert(art: str, preise, Cap: int) -> np.ndarray:
    if art == "grenze":
        return np.array(BQ.schutz_stetig(preise, Cap))
    if art == "ohne":
        return np.zeros(len(preise) - 1)
    if art == "alles":
        return np.full(len(preise) - 1, float(Cap))
    raise ValueError(art)


# --- Bausteine, über viele Zeilen vektorisiert ------------------------------------------------------------------------------------------------

def nachfrage(pms, abfahrten: int, folgen: int, seed: int) -> np.ndarray:
    """Nachfrage (abfahrten, folgen, m), je Klasse durch Inversion; gleiche Eingaben geben dieselben Folgen."""
    m = len(pms)
    u = uniform_block(seed, abfahrten * folgen * m).reshape(abfahrten, folgen, m)
    D = np.empty((abfahrten, folgen, m), dtype=np.int64)
    for k in range(m):
        D[..., k] = V.ziehe(pms[k], u[..., k])
    return D


def lose(abfahrten: int, folgen: int, m: int, seed: int) -> np.ndarray:
    return uniform_block(seed, abfahrten * folgen * (m - 1)).reshape(abfahrten, folgen, m - 1)


def erloese(preise, schutz, D, Cap) -> np.ndarray:
    """Erlös je Zeile bei Schutzniveaus `schutz` (..., m-1), billig zuerst. preise (..., m), D (..., m), Cap Skalar oder (...)."""
    preise = np.broadcast_to(np.asarray(preise, dtype=float), D.shape)
    schutz = np.broadcast_to(np.asarray(schutz), D.shape[:-1] + (D.shape[-1] - 1,))
    verkauft = np.zeros(D.shape[:-1], dtype=np.int64)
    ertrag = np.zeros(D.shape[:-1])
    for k in range(D.shape[-1] - 1, 0, -1):
        s = np.minimum(D[..., k], np.maximum(Cap - verkauft - schutz[..., k - 1], 0))
        verkauft = verkauft + s
        ertrag = ertrag + preise[..., k] * s
    s = np.minimum(D[..., 0], Cap - verkauft)
    return ertrag + preise[..., 0] * s


def erloese_vorwissen(preise, D, Cap) -> np.ndarray:
    preise = np.broadcast_to(np.asarray(preise, dtype=float), D.shape)
    rest = np.broadcast_to(np.asarray(Cap), D.shape[:-1]).astype(np.int64)
    ertrag = np.zeros(D.shape[:-1])
    for k in range(D.shape[-1]):
        s = np.minimum(D[..., k], rest)
        rest = rest - s
        ertrag = ertrag + preise[..., k] * s
    return ertrag


def nachfuehr_lauf(theta0, r, D, folge: N.Schrittfolge, Cap, los) -> tuple:
    """theta0 (Zeilen, m-1), D (Abfahrten, Zeilen, m), Cap Skalar oder (Zeilen, 1). Rückgabe: benutzte Niveaus (Abfahrten, Zeilen, m-1), theta am Ende."""
    theta = np.array(theta0, dtype=float)
    benutzt = np.empty((D.shape[0],) + theta.shape, dtype=np.int64)
    for k in range(D.shape[0]):
        benutzt[k], theta = N.abfahrt_nachfuehren(theta, r, D[k], los[k], folge(k + 1), Cap)
    return benutzt, theta


def ertragssumme(e, e_opt, v_opt: float) -> np.ndarray:
    """Mittlere Ertragssumme der Abfahrten 1..n in % der DP (n = 1..N); e, e_opt: (Abfahrten, Folgen)."""
    n = np.arange(1, e.shape[0] + 1)
    return 100.0 + 100.0 * np.cumsum((e - e_opt).mean(axis=1)) / (n * v_opt)


def erste_dauerhaft_vorn(a: np.ndarray, b: np.ndarray, toleranz: float = 1e-9):
    """Erste Abfahrt (ab 1), ab der a bis zum Ende nicht unter b liegt; None, wenn a am Ende darunter liegt."""
    gut = (a - b) >= -toleranz
    if not gut[-1]:
        return None
    schlecht = np.nonzero(~gut)[0]
    return 1 if schlecht.size == 0 else int(schlecht[-1]) + 2


# --- Zusage (Experiment R1) -------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Zusage:
    preise: tuple
    Cap: int
    stetig: float
    grenzen_stetig: tuple
    arten: dict          # Art -> (Grenzen, Zusage, Index der schlechtesten Stufe)
    los: float


def zusage_rechnen(preise, Cap: int) -> Zusage:
    arten = {}
    for art in ("gerundet", "abgerundet", "aufgerundet"):
        g = BQ.ganze_grenzen(preise, Cap, art)
        q, j = BQ.zusage(g, preise, Cap)
        arten[art] = (tuple(g), q, j)
    return Zusage(tuple(preise), Cap, BQ.zusage_stetig(preise), tuple(BQ.grenzen_stetig(preise, Cap)), arten, BQ.zusage_los(preise, Cap))


def folge_text(j: int, m: int, Cap: int) -> str:
    anfragen = "1 Anfrage" if Cap == 1 else f"{Cap} Anfragen"
    if j == m - 1:
        return f"{anfragen} der billigsten Klasse {m}, sonst nichts."
    if j == 0:
        return f"je {anfragen} aller {m} Klassen, billig zuerst."
    return f"je {anfragen} der Klassen {m} bis {j + 1}, billig zuerst, teurere kommen nicht."


# --- Nachführen über Abfahrten (Experiment R2) ----------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Verlauf:
    optimum: tuple                # DP-Niveaus
    v_opt: float
    bq_niveaus: tuple             # Schutzniveaus der gerundeten festen Grenzen
    bq: np.ndarray                # Ertragssumme in % (n = 1..N)
    summen: dict                  # Schrittfolge-Art -> Ertragssumme
    namen: dict                   # Art -> Name der Folge
    wege: dict                    # Art -> benutzte Niveaus (N, Folgen, m-1)
    je_folge: dict                # Art -> Ertragssumme am Ende je Folge in %
    bq_je_folge: np.ndarray


def verlauf(a: W.Aufgabe, start: str, abfahrten: int, seed: int, folgen: int = C.FOLGEN, arten=("standard", "abgestimmt")) -> Verlauf:
    pms = W.pmfs(a)
    opt = DP.loese(a.preise, pms, a.C)
    D = nachfrage(pms, abfahrten, folgen, seed)
    los = lose(abfahrten, folgen, a.n, seed + 1_000_003)
    r = N.preisverhaeltnisse(a.preise)
    y_bq = BQ.niveaus_aus_grenzen(BQ.ganze_grenzen(a.preise, a.C), a.C)
    e_opt = erloese(a.preise, opt.niveaus, D, a.C)
    e_bq = erloese(a.preise, y_bq, D, a.C)
    theta0 = np.tile(startwert(start, a.preise, a.C), (folgen, 1))
    summen, namen, wege, je_folge = {}, {}, {}, {}
    for art in arten:
        folge = schrittfolge(art, a.C, a.n)
        benutzt, _ = nachfuehr_lauf(theta0, r, D, folge, a.C, los)
        e = erloese(a.preise, benutzt, D, a.C)
        summen[art] = ertragssumme(e, e_opt, opt.wert)
        namen[art] = folge.name
        wege[art] = benutzt
        je_folge[art] = 100.0 + 100.0 * (e - e_opt).mean(axis=0) / opt.wert
    return Verlauf(opt.niveaus, opt.wert, tuple(y_bq), ertragssumme(e_bq, e_opt, opt.wert), summen, namen, wege, je_folge,
                   100.0 + 100.0 * (e_bq - e_opt).mean(axis=0) / opt.wert)


def verlauf_kennzahlen(v: Verlauf, art: str) -> dict:
    s, b = v.summen[art], v.bq
    gleich = bool(np.max(np.abs(s - b)) < 0.05)
    vorn = int(np.sum(v.je_folge[art] > v.bq_je_folge + 1e-9))
    return {"n_star": None if gleich else erste_dauerhaft_vorn(s, b), "gleich": gleich, "vorn": vorn, "ende": float(s[-1]), "bq_ende": float(b[-1])}


# --- Nachfragesprung (Experiment R3) --------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Sprung:
    zeitpunkt: int
    fenster: int
    erloes: dict          # Regel -> Erlös je Abfahrt in % der DP (Zustand der jeweiligen Abfahrt), Mittel über Folgen
    quote: dict           # Regel -> Quote gegen Vorwissen (Abfahrten, Folgen)
    unter: dict           # Regel -> Zahl der Abfahrten (alle Folgen) unter der ganzzahligen Zusage
    nach: dict            # Regel -> Mittel von erloes in den `fenster` Abfahrten nach dem Sprung
    q: float              # ganzzahlige Zusage der gerundeten Grenzen
    name: str             # Name der Schrittfolge des Nachführens
    gesamt: int           # Zahl der gezählten Abfahrten


def sprung(a: W.Aufgabe, faktor: float, zeitpunkt: int, art: str, start: str, seed: int, folgen: int = C.FOLGEN, danach: int = C.SPRUNG_DANACH,
           fenster: int = C.SPRUNG_FENSTER) -> Sprung:
    """Nach `zeitpunkt` Abfahrten wird die teure Nachfrage mit `faktor` multipliziert; `art` wählt die Schrittfolge des Nachführens."""
    neu = W.Aufgabe(a.preise, (a.mittel[0] * faktor,) + a.mittel[1:], a.familie, a.streuung, a.C)
    alt_pms, neu_pms = W.pmfs(a), W.pmfs(neu)
    alt, danach_opt = DP.loese(a.preise, alt_pms, a.C), DP.loese(neu.preise, neu_pms, neu.C)
    total = zeitpunkt + danach
    D = nachfrage(alt_pms, total, folgen, seed)
    D[zeitpunkt:] = nachfrage(neu_pms, total, folgen, seed)[zeitpunkt:]
    los = lose(total, folgen, a.n, seed + 1_000_003)
    y_bq = BQ.niveaus_aus_grenzen(BQ.ganze_grenzen(a.preise, a.C), a.C)
    folge = schrittfolge(art, a.C, a.n)
    benutzt, _ = nachfuehr_lauf(np.tile(startwert(start, a.preise, a.C), (folgen, 1)), N.preisverhaeltnisse(a.preise), D, folge, a.C, los)
    y_opt = np.empty((total, 1, a.n - 1), dtype=np.int64)
    y_opt[:zeitpunkt], y_opt[zeitpunkt:] = alt.niveaus, danach_opt.niveaus
    v = np.where(np.arange(total) < zeitpunkt, alt.wert, danach_opt.wert)
    e_opt = erloese(a.preise, y_opt, D, a.C)
    h = erloese_vorwissen(a.preise, D, a.C)
    q, _ = BQ.zusage(BQ.ganze_grenzen(a.preise, a.C), a.preise, a.C)
    erloes, quote, unter, nach = {}, {}, {}, {}
    for regel, e in (("feste Grenze", erloese(a.preise, y_bq, D, a.C)), ("Nachführen", erloese(a.preise, benutzt, D, a.C))):
        erloes[regel] = 100.0 + 100.0 * (e - e_opt).mean(axis=1) / v
        quote[regel] = np.where(h > 0, e / np.maximum(h, 1e-12), 1.0)
        unter[regel] = int(np.sum(quote[regel] < q - 1e-9))
        nach[regel] = float(erloes[regel][zeitpunkt:zeitpunkt + fenster].mean())
    return Sprung(zeitpunkt, fenster, erloes, quote, unter, nach, q, folge.name, total * folgen)


# --- Gegenfolge -----------------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Gegenfolge:
    theta_start: tuple
    theta: tuple            # nach `leer` Abfahrten ohne teure Nachfrage
    quote_lern: float       # Erwartungswert über das Los, Folge: je C Anfragen aller Klassen, billig zuerst
    quote_bq: float
    name: str


def gegenfolge(a: W.Aufgabe, art: str, start: str, leer: int) -> Gegenfolge:
    """Konstruiert gegen das Nachführen: `leer` Abfahrten ohne teure Nachfrage (jedes Ereignis bleibt aus), dann je C Anfragen aller Klassen."""
    folge = schrittfolge(art, a.C, a.n)
    r = N.preisverhaeltnisse(a.preise)
    theta0 = startwert(start, a.preise, a.C)
    theta = theta0.copy()
    for k in range(1, leer + 1):
        theta = N.lernschritt(theta, r, np.zeros(a.n - 1, dtype=bool), folge(k), a.C)
    anteil = theta - np.floor(theta)
    D = np.full(a.n, a.C, dtype=np.int64)
    erwartet = 0.0
    for auf in product((0, 1), repeat=a.n - 1):                   # je Niveau ein Los: alle Rundungsfälle mit ihrer Wahrscheinlichkeit
        w = float(np.prod([anteil[i] if auf[i] else 1.0 - anteil[i] for i in range(a.n - 1)]))
        if w <= 0:
            continue
        y = N.steuerniveaus(np.floor(theta).astype(np.int64) + np.array(auf))
        erwartet += w * float(erloese(a.preise, np.minimum(y, a.C), D, a.C))
    y_bq = BQ.niveaus_aus_grenzen(BQ.ganze_grenzen(a.preise, a.C), a.C)
    h = a.C * a.preise[0]
    return Gegenfolge(tuple(float(x) for x in theta0), tuple(float(x) for x in theta), erwartet / h,
                      float(erloese(a.preise, y_bq, D, a.C)) / h, folge.name)
