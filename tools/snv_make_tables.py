"""Erzeugt die eingefrorenen Raster der Demo (snv_tabellen.json). Mit --check wird neu gerechnet und gegen die Datei verglichen.

Aufruf:  python tools/snv_make_tables.py [--check] [--nur TEIL]
Teile: mit (Raster mit Prognose), suche (gezielte Suche), zusage, mittel (feste Grenze gegen EMSR-b), abstimmen, lernen, sprung.

VOR DEM LAUF FESTGELEGT:
  - „Auf Zufallsaufgaben nahe am Optimum“ gilt nur, wenn EMSR-b in BEIDEN Rastern in mindestens 99 % der Aufgaben unter 1 % Verlust liegt.
  - Gezählt wird je Fehlerart auch die Gegenlage: Aufgaben, in denen die Regelwahl mehr kostet als der Prognosefehler.
  - Schrittweiten werden nur auf den Abstimmaufgaben gewählt (Seed 701), gemessen wird auf anderen (Seed 702); Ziel: Ertragssumme der Abfahrten
    1..100 (stationär) bzw. 1..200 mit Sprung bei Abfahrt 101 (konstanter Schritt, Faktoren 2 und 0,5)."""

import argparse
import json
import math
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import snv_bq as BQ  # noqa: E402
import snv_dp as DP  # noqa: E402
import snv_evaluation as E  # noqa: E402
import snv_nachfuehren as N  # noqa: E402
import snv_ohne as O  # noqa: E402
import snv_prognose as P  # noqa: E402
import snv_regeln as R  # noqa: E402
import snv_welt as W  # noqa: E402
from snv_rng import SplitMix64, uniform_block  # noqa: E402

DATEI = ROOT / "snv_tabellen.json"
T0 = time.time()

SEEDS_MIT = (7001, 7002)
N_MIT = 1500
FEHLERARTEN = ("+5", "-5", "+10", "-10", "+20", "-20", "+30", "-30", "zufall")


def melde(text):
    print(f"[{time.time() - T0:6.0f} s] {text}", flush=True)


def rund(x, k=6):
    return round(float(x), k)


# --- Raster mit Prognose -----------------------------------------------------------------------------------------------------------------------

def raster_mit(seed: int, n: int) -> dict:
    rng = SplitMix64(seed)
    zeilen = []
    fehler = {(e, r): [] for e in FEHLERARTEN for r in ("dp", "emsr_b")}
    regel_teurer = {e: 0 for e in FEHLERARTEN}
    for i in range(n):
        a = W.zufallsaufgabe(rng)
        wahr = W.pmfs(a)
        opt = DP.loese(a.preise, wahr, a.C)
        mom = [R.momente(p) for p in wahr]

        def verlust(y):
            return DP.verlust_prozent(opt.wert, DP.wert_der_niveaus(a.preise, wahr, a.C, y))

        lb, la, lo = verlust(R.emsr_b(a.preise, mom, a.C)), verlust(R.emsr_a(a.preise, mom, a.C)), verlust([0] * (a.n - 1))
        zeilen.append([a.n, a.C, a.familie, rund(lb), rund(la), rund(lo)])
        for e in FEHLERARTEN:
            fak = P.faktoren_zufaellig(a.n, seed * 100000 + i) if e == "zufall" else P.faktoren_gemeinsam(a.n, int(e))
            glaube = W.pmfs(a, fak)
            ld = verlust(DP.loese(a.preise, glaube, a.C).niveaus)
            fehler[(e, "dp")].append(ld)
            fehler[(e, "emsr_b")].append(verlust(R.emsr_b(a.preise, [R.momente(p) for p in glaube], a.C)))
            regel_teurer[e] += int(lb > ld + 1e-9)
        if (i + 1) % 500 == 0:
            melde(f"Raster {seed}: {i + 1}/{n}")
    return {
        "zeilen": zeilen,
        "regeln": {name: {k: rund(v, 4) for k, v in E.zusammenfassung([z[spalte] for z in zeilen]).items()}
                   for name, spalte in (("emsr_b", 3), ("emsr_a", 4), ("ohne", 5))},
        "fehler": {e: {r: {k: rund(v, 4) for k, v in E.zusammenfassung(fehler[(e, r)]).items()} for r in ("dp", "emsr_b")} for e in FEHLERARTEN},
        "regel_teurer": regel_teurer,
    }


# --- Gezielte Suche nach einem großen Verlust von EMSR-b -------------------------------------------------------------------------------------

def suche(seed: int, versuche: int, schritte: int, nachbar_max: float | None) -> dict:
    """Drei Klassen, gerundete Normalverteilung, C = 60: Zufallssuche mit lokaler Verbesserung nach dem größten Verlust von EMSR-b.
    nachbar_max None: die beiden unteren Preise dürfen gleich sein; sonst ist der dritte Preis höchstens nachbar_max mal der zweite."""
    rng = SplitMix64(seed)
    grenzen = [(0.15, 0.6), (0.3, 1.0), (4.0, 40.0), (10.0, 90.0), (10.0, 90.0), (0.1, 0.8), (0.1, 0.8), (0.1, 0.8)]
    # x = (p2 / p1, p3 / p2, mu1, mu2, mu3, cv1, cv2, cv3)
    if nachbar_max is not None:
        grenzen[1] = (0.3, nachbar_max)

    def verlust(x):
        preise = (1000.0, 1000.0 * x[0], 1000.0 * x[0] * x[1])
        a = W.Aufgabe(preise, tuple(x[2:5]), "normal", tuple(x[5:8]), 60)
        wahr = W.pmfs(a)
        opt = DP.loese(preise, wahr, 60)
        y = R.emsr_b(preise, [R.momente(p) for p in wahr], 60)
        return DP.verlust_prozent(opt.wert, DP.wert_der_niveaus(preise, wahr, 60, y))

    def neu():
        return [lo + (hi - lo) * rng.random() for lo, hi in grenzen]

    kandidaten = sorted(((verlust(x), x) for x in (neu() for _ in range(versuche))), key=lambda t: -t[0])[:5]
    bester = kandidaten[0]
    for wert, x in kandidaten:
        for s in range(schritte):
            weite = 0.15 * (1 - s / schritte) + 0.01
            y = [min(max(v + (2 * rng.random() - 1) * weite * (hi - lo), lo), hi) if rng.random() < 0.4 else v for v, (lo, hi) in zip(x, grenzen)]
            w = verlust(y)
            if w > wert:
                wert, x = w, y
        if wert > bester[0]:
            bester = (wert, x)
    return {"max_verlust": rund(bester[0], 3), "parameter": [rund(v, 4) for v in bester[1]]}


# --- Zusage ------------------------------------------------------------------------------------------------------------------------------------

def zusage_tabelle() -> dict:
    zellen = []
    for r in (0.5, 0.25):
        for C in (1, 3, 4, 10, 50):
            preise = (1000.0, 1000.0 * r)
            z = O.zusage_rechnen(preise, C)
            zellen.append([r, C, rund(z.arten["gerundet"][1]), rund(z.arten["abgerundet"][1]), rund(z.arten["aufgerundet"][1]), rund(z.stetig)])
    rng = SplitMix64(4301)
    unter, ueber, groesste, n = 0, 0, 0.0, 400
    for _ in range(n):
        m = 2 + rng.below(3)
        C = 2 + rng.below(11)
        preise = (1000.0,) + tuple(sorted((1000.0 * (0.1 + 0.85 * rng.random()) for _ in range(m - 1)), reverse=True))
        q = BQ.zusage(BQ.ganze_grenzen(preise, C), preise, C)[0]
        s = BQ.zusage_stetig(preise)
        unter += int(q < s - 1e-9)
        ueber += int(q > s + 1e-9)
        groesste = max(groesste, s - q)
    return {"zellen": zellen, "zufall": {"anzahl": n, "unter": unter, "ueber": ueber, "groesste_luecke_punkte": rund(100 * groesste, 2)}}


# --- feste Grenze gegen EMSR-b mit gemeinsamem Mittelwertfehler (exakte Erwartungswerte) -------------------------------------------------------

MITTEL_FEHLER = (-75, -50, -25, 0, 25, 50, 75, 100)


def mittel_vergleich(m: int, n: int = 1500, seed: int = 705) -> dict:
    rng = SplitMix64(seed * 10 + m)
    diff = {e: [] for e in MITTEL_FEHLER}
    bq_alle = []
    for _ in range(n):
        a = W.zufallsaufgabe_reiter(rng, m)
        wahr = W.pmfs(a)
        opt = DP.loese(a.preise, wahr, a.C).wert
        bq = 100 * DP.wert_der_niveaus(a.preise, wahr, a.C, BQ.niveaus_aus_grenzen(BQ.ganze_grenzen(a.preise, a.C), a.C)) / opt
        bq_alle.append(bq)
        for e in MITTEL_FEHLER:
            mom = [R.momente(p) for p in W.pmfs(a, P.faktoren_gemeinsam(m, e))]
            diff[e].append(bq - 100 * DP.wert_der_niveaus(a.preise, wahr, a.C, R.emsr_b(a.preise, mom, a.C)) / opt)
    return {"anzahl": n, "bq_mittel": rund(np.mean(bq_alle), 2), "diff": {str(e): rund(np.mean(v), 2) for e, v in diff.items()}}


# --- Nachführen gegen die feste Grenze ----------------------------------------------------------------------------------------------------

class Satz:
    """Viele Aufgaben mit je R Folgen als Zeilen."""

    def __init__(self, m: int, n: int, seed: int, folgen: int):
        rng = SplitMix64(seed * 10 + m)
        self.m, self.n, self.R, self.seed = m, n, folgen, seed
        self.auf = [W.zufallsaufgabe_reiter(rng, m) for _ in range(n)]
        self.pms = [W.pmfs(a) for a in self.auf]
        opt = [DP.loese(a.preise, p, a.C) for a, p in zip(self.auf, self.pms)]
        self.v = np.array([o.wert for o in opt])
        wdh = lambda x: np.repeat(np.asarray(x), folgen, axis=0)  # noqa: E731
        self.preise = wdh([a.preise for a in self.auf])
        self.C = wdh([a.C for a in self.auf])
        self.yopt = wdh([o.niveaus for o in opt])
        self.ybq = wdh([BQ.niveaus_aus_grenzen(BQ.ganze_grenzen(a.preise, a.C), a.C) for a in self.auf])
        self.theta_bq = wdh([BQ.schutz_stetig(a.preise, a.C) for a in self.auf])
        self.q = wdh([BQ.zusage(BQ.ganze_grenzen(a.preise, a.C), a.preise, a.C)[0] for a in self.auf])
        self.q_stetig = wdh([BQ.zusage_stetig(a.preise) for a in self.auf])
        self.r = N.preisverhaeltnisse(self.preise)

    def nachfrage_block(self, zustand_pms, abfahrten: int, block: int, strom: int) -> np.ndarray:
        """Nachfrage (abfahrten, Aufgaben*R, m); `block` nummeriert die Zeitabschnitte (eigene Teilfolge je Block und Aufgabe)."""
        D = np.empty((abfahrten, self.n * self.R, self.m), dtype=np.int64)
        for i, pms in enumerate(zustand_pms):
            u = uniform_block(self.seed * 1_000_000_007 + strom * 10_000_019 + block * 100_003 + i, abfahrten * self.R * self.m)
            u = u.reshape(abfahrten, self.R, self.m)
            for k in range(self.m):
                D[:, i * self.R:(i + 1) * self.R, k] = np.minimum(np.searchsorted(np.cumsum(pms[k]), u[..., k], side="right"), len(pms[k]) - 1)
        return D

    def lose_block(self, abfahrten: int, block: int, strom: int) -> np.ndarray:
        u = uniform_block(self.seed * 998_244_353 + strom * 10_000_019 + block * 100_003 + 77, abfahrten * self.n * self.R * (self.m - 1))
        return u.reshape(abfahrten, self.n * self.R, self.m - 1)

    def je_aufgabe(self, a: np.ndarray) -> np.ndarray:
        """(Abfahrten, Zeilen) -> (Abfahrten, Aufgaben): Mittel über die Folgen."""
        return a.reshape(a.shape[0], self.n, self.R).mean(axis=2)


def nach_sprung(satz: Satz, faktor):
    """Zustand nach einem Sprung der teuren Nachfrage: Verteilungen, DP-Niveaus je Zeile, DP-Wert je Aufgabe."""
    auf = [W.Aufgabe(a.preise, (a.mittel[0] * f,) + a.mittel[1:], a.familie, a.streuung, a.C) for a, f in zip(satz.auf, faktor)]
    pms = [W.pmfs(a) for a in auf]
    opt = [DP.loese(a.preise, p, a.C) for a, p in zip(auf, pms)]
    return pms, np.repeat(np.array([o.niveaus for o in opt]), satz.R, axis=0), np.array([o.wert for o in opt])


def lernlauf(satz: Satz, regeln: dict, abfahrten: int, strom: int, sprung=None, zusage_bis: int = 0, block: int = 100):
    """regeln: Name -> (theta0, Schrittfolge). Alle sehen dieselben Folgen. Rückgabe: je Name (Abfahrten, Aufgaben) mittlerer Ertrag je Abfahrt
    minus DP in % der DP; dazu je Name den Anteil der Abfahrten 1..zusage_bis unter der ganzzahligen bzw. stetigen Zusage."""
    C1 = satz.C[:, None]
    theta = {k: np.array(v[0], dtype=float) for k, v in regeln.items()}
    namen = list(regeln) + ["BQ"]
    out = {k: np.zeros((abfahrten, satz.n)) for k in namen}
    unter = {k: [0.0, 0.0] for k in namen}
    sp = sprung[0] if sprung else abfahrten + 1                     # erste Abfahrt (1-basiert) im neuen Zustand
    for b0 in range(0, abfahrten, block):
        T = min(block, abfahrten - b0)
        D = satz.nachfrage_block(satz.pms, T, b0 // block, strom)
        if sprung and b0 + T >= sp:
            neu = satz.nachfrage_block(sprung[1], T, b0 // block, strom)
            ab = max(sp - 1 - b0, 0)
            D[ab:] = neu[ab:]
        los = satz.lose_block(T, b0 // block, strom)
        for t in range(T):
            k = b0 + t + 1
            yopt, vopt = (sprung[2], sprung[3]) if k >= sp else (satz.yopt, satz.v)
            eo = O.erloese(satz.preise, yopt, D[t], satz.C)
            h = O.erloese_vorwissen(satz.preise, D[t], satz.C) if k <= zusage_bis else None

            def buche(name, e):
                out[name][k - 1] = 100.0 * (e - eo).reshape(satz.n, satz.R).mean(axis=1) / vopt
                if h is not None:
                    q = np.where(h > 0, e / np.maximum(h, 1e-12), 1.0)
                    unter[name][0] += float(np.mean(q < satz.q - 1e-9)) / zusage_bis
                    unter[name][1] += float(np.mean(q < satz.q_stetig - 1e-9)) / zusage_bis

            buche("BQ", O.erloese(satz.preise, satz.ybq, D[t], satz.C))
            for name, (_, folge) in regeln.items():
                benutzt, theta[name] = N.abfahrt_nachfuehren(theta[name], satz.r, D[t], los[t], folge(k), C1)
                buche(name, O.erloese(satz.preise, benutzt, D[t], satz.C))
    return out, unter


A_GITTER = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
B_GITTER = (0.0, 1.0, 5.0, 10.0, 40.0)
C_GITTER = (0.01, 0.02, 0.05, 0.1, 0.2, 0.4)


def abstimmen(m: int) -> dict:
    s = Satz(m, 150, 701, 20)
    C1 = s.C[:, None]
    regeln = {f"{a:g}|{b:g}": (s.theta_bq, N.schritt_a_durch_k_plus_b(a * C1, b)) for a, b in product(A_GITTER, B_GITTER)}
    out, _ = lernlauf(s, regeln, 100, strom=11)
    werte = {k: rund(100 + v.mean(), 3) for k, v in out.items()}
    best = max(regeln, key=lambda k: werte[k])
    # konstanter Schritt: Sprung bei Abfahrt 101, Faktoren 2 und 0,5 abwechselnd, Summe 1..200
    fak = [2.0 if i % 2 == 0 else 0.5 for i in range(s.n)]
    pms, y, v = nach_sprung(s, fak)
    regeln_k = {f"{c:g}": (s.theta_bq, N.schritt_konstant(c * C1)) for c in C_GITTER}
    out_k, _ = lernlauf(s, regeln_k, 200, strom=12, sprung=(101, pms, y, v))
    werte_k = {k: rund(100 + w.mean(), 3) for k, w in out_k.items()}
    bk = max(regeln_k, key=lambda k: werte_k[k])
    a, b = best.split("|")
    return {"a": float(a), "b": float(b), "wert": werte[best], "wert_gewaehlt_1_1": werte["1|1"], "bq": werte["BQ"], "gitter": werte,
            "konstant": float(bk), "konstant_gitter": werte_k}


NPKT = (1, 5, 10, 50, 100, 1000)


def lernen(m: int, n: int = 400, folgen: int = 40, abfahrten: int = 1000) -> dict:
    s = Satz(m, n, 702, folgen)
    C1 = s.C[:, None]
    std = N.schritt_a_durch_k_plus_b(O.STANDARD_A, O.STANDARD_B)
    ab = N.schritt_a_durch_k_plus_b(O.ABGESTIMMT_A * C1, O.ABGESTIMMT_B)
    null = np.zeros_like(s.theta_bq)
    voll = np.repeat(C1.astype(float), m - 1, axis=1)
    regeln = {"standard_grenze": (s.theta_bq, std), "abgestimmt_grenze": (s.theta_bq, ab), "standard_ohne": (null, std), "standard_alles": (voll, std)}
    out, unter = lernlauf(s, regeln, abfahrten, strom=21, zusage_bis=50)
    summe = {k: 100 + np.cumsum(v.mean(axis=1)) / np.arange(1, abfahrten + 1) for k, v in out.items()}
    zeilen = {k: {str(p): rund(summe[k][p - 1], 2) for p in NPKT if p <= abfahrten} for k in out}
    extra = {}
    for k in regeln:
        erst = O.erste_dauerhaft_vorn(summe[k], summe["BQ"])
        teile = {}
        for p in (10, 100):
            d = out[k][:p].mean(axis=0) - out["BQ"][:p].mean(axis=0)
            teile[str(p)] = {"besser": rund(100 * np.mean(d > 0.5), 1), "schlechter": rund(100 * np.mean(d < -0.5), 1)}
        extra[k] = {"holt_ein_ab": erst, "aufgaben": teile, "q05_n100": rund(np.quantile(100 + out[k][:100].mean(axis=0), 0.05), 2)}
    extra["BQ"] = {"q05_n100": rund(np.quantile(100 + out["BQ"][:100].mean(axis=0), 0.05), 2)}
    bq_exakt = np.mean([100 * DP.wert_der_niveaus(a.preise, p, a.C, BQ.niveaus_aus_grenzen(BQ.ganze_grenzen(a.preise, a.C), a.C)) / v
                        for a, p, v in zip(s.auf, s.pms, s.v)])
    return {"aufgaben": n, "folgen": folgen, "summen": zeilen, "extra": extra, "bq_exakt": rund(bq_exakt, 2),
            "unter_zusage": {k: {"ganzzahlig": rund(100 * v[0], 2), "stetig": rund(100 * v[1], 2)} for k, v in unter.items()}}


def sprung_tabelle(m: int, n: int = 400, folgen: int = 40) -> dict:
    s = Satz(m, n, 702, folgen)
    C1 = s.C[:, None]
    regeln = {"standard": (s.theta_bq, N.schritt_a_durch_k_plus_b(O.STANDARD_A, O.STANDARD_B)),
              "abgestimmt": (s.theta_bq, N.schritt_a_durch_k_plus_b(O.ABGESTIMMT_A * C1, O.ABGESTIMMT_B)),
              "konstant": (s.theta_bq, N.schritt_konstant(O.KONSTANT_C[m] * C1))}
    aus = {}
    for name, f in (("x0,5", 0.5), ("x2", 2.0)):
        pms, y, v = nach_sprung(s, [f] * s.n)
        out, _ = lernlauf(s, regeln, 300, strom=31, sprung=(201, pms, y, v))
        aus[name] = {k: {"201-225": rund(100 + w[200:225].mean(), 2), "201-300": rund(100 + w[200:300].mean(), 2)} for k, w in out.items()}
    return aus


TEILE = {
    "mit": lambda: {str(seed): raster_mit(seed, N_MIT) for seed in SEEDS_MIT},
    "suche": lambda: {"gleich_erlaubt": suche(901, 3000, 600, None), "nachbar_0_7": suche(902, 3000, 600, 0.7)},
    "zusage": zusage_tabelle,
    "mittel": lambda: {str(m): mittel_vergleich(m) for m in (2, 4)},
    "abstimmen": lambda: {str(m): abstimmen(m) for m in (2, 4)},
    "lernen": lambda: {str(m): lernen(m) for m in (2, 4)},
    "sprung": lambda: {str(m): sprung_tabelle(m) for m in (2, 4)},
}


def gleich(a, b, pfad="", abw=None):
    """Vergleich mit Toleranz (Gleitkomma über Plattformen): Zahlen auf 0,02 absolut bzw. 1 % relativ."""
    abw = [] if abw is None else abw
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                abw.append(f"{pfad}/{k}: fehlt")
            else:
                gleich(a[k], b[k], f"{pfad}/{k}", abw)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            abw.append(f"{pfad}: Länge {len(a)} / {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            gleich(x, y, f"{pfad}[{i}]", abw)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if not math.isclose(a, b, rel_tol=0.01, abs_tol=0.02):
            abw.append(f"{pfad}: {a} / {b}")
    elif a != b:
        abw.append(f"{pfad}: {a!r} / {b!r}")
    return abw


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--nur", choices=list(TEILE))
    args = ap.parse_args()
    alt = json.loads(DATEI.read_text(encoding="utf-8")) if DATEI.exists() else {}
    teile = [args.nur] if args.nur else list(TEILE)
    abweichungen = []
    for t in teile:
        melde(f"Teil {t}")
        neu = json.loads(json.dumps(TEILE[t]()))
        if args.check:
            abweichungen += gleich(alt.get(t), neu, t)
        else:
            alt[t] = neu
            DATEI.write_text(json.dumps(alt, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    if args.check:
        print("\n".join(abweichungen[:40]))
        print(f"{len(abweichungen)} Abweichungen")
        sys.exit(1 if abweichungen else 0)
    melde("fertig")


if __name__ == "__main__":
    main()
