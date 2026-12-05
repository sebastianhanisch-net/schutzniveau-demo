"""Konstanten: Regler-Grenzen, feste Annahmen, Farben und Presets."""

# --- Ansichten ---------------------------------------------------------------------------------------------------------------------------------
ANSICHT_MIT, ANSICHT_OHNE = "Mit Prognose", "Ohne Prognose"
ANSICHTEN = (ANSICHT_MIT, ANSICHT_OHNE)

# --- Mit Prognose ------------------------------------------------------------------------------------------------------------------------------
C_MIN, C_MAX = 1, 200                    # Stufen-DP: (C+1)^2 je Klasse, bei C = 200 und 4 Klassen wenige Millisekunden
FEHLER_MIN, FEHLER_MAX, FEHLER_SCHRITT = -30, 30, 5
SEED_MAX = 999999
SEED_FEHLER = 7

E1_VERH = (0.05, 0.95, 0.40, 0.05)       # Minimum, Maximum, Standard, Schritt: Preisverhältnis p2/p1
E1_MITTEL = (1, 60, 10, 1)
E1_STREUUNG = (1.0, 10.0, 1.0, 0.5)      # Varianz / Mittel (1 = Poisson)
E1_C = (1, 100, 30, 1)
E4_P2 = (265, 600, 265, 5)
E4_P3 = (150, 265, 265, 5)
E4_CV2 = (0.15, 0.80, 0.60, 0.05)
KLASSEN_FILTER = ("alle", "3", "4", "5", "6")
FAMILIE_FILTER = ("alle", "poisson", "negbin", "normal")

# --- Ohne Prognose -----------------------------------------------------------------------------------------------------------------------------
O_C_MIN, O_C_MAX = 1, 200
O_KLASSEN = (2, 4)
O_RMIN = (5, 95)                          # billigster Preis in % des teuersten
O_MU_TEUER = (0.1, 1.0)                   # erwartete teure Nachfrage als Anteil von C
O_MU_BILLIG = (0.3, 1.5)                  # erwartete Nachfrage aller billigeren Klassen zusammen als Anteil von C
O_CV = (0.15, 0.70)
STARTS = {"grenze": "an der festen Grenze", "ohne": "ohne Schutz", "alles": "alles geschützt"}
SCHRITTE = {"standard": "Standard: 200/(k+10)", "abgestimmt": "abgestimmt: C/(k+1)"}
ABFAHRTEN = (10, 500, 200, 10)           # Live: 100 Folgen x bis 500 Abfahrten
FOLGEN = 100
SPRUNG_FAKTOR = (0.25, 3.0, 0.5, 0.25)
SPRUNG_ZEIT = (20, 300, 200, 10)
SPRUNG_DANACH = 100
SPRUNG_FENSTER = 25
LEER = (1, 30, 1, 1)
ABGESTIMMT_A, ABGESTIMMT_B = 1.0, 1.0            # a*C/(k+b), gewählt auf 150 getrennten Aufgaben (tools/snv_make_tables.py)
KONSTANT_C = {2: 0.1, 3: 0.05, 4: 0.05}          # konstanter Schritt c*C je Zahl der Klassen (3 wie 4), auf getrennten Sprung-Aufgaben gewählt

# --- Farben ------------------------------------------------------------------------------------------------------------------------------------
KLASSENFARBEN = ("#1f4e79", "#2F6B65", "#7fa66f", "#d9a441", "#c7653a", "#8e6c8a")
FARBE_OFFEN = "rgba(150,150,150,0.45)"
FARBE_REGEL = {"Exakte DP": "#1f4e79", "EMSR-a": "#d9a441", "EMSR-b": "#2F6B65", "Ohne Schutz": "#999999"}
FARBE_BQ, FARBE_STANDARD, FARBE_ABGESTIMMT, FARBE_KONSTANT = "#c7653a", "#2F6B65", "#1f4e79", "#8e6c8a"

# --- Presets -----------------------------------------------------------------------------------------------------------------------------------
PRESETS_MIT = {
    "Drei Klassen": {"aufgabe": "drei", "C": 20, "fehler": 0},
    "Zwei Klassen": {"aufgabe": "zwei", "C": 30, "fehler": 0},
    "Vier Klassen, knapp": {"aufgabe": "vier", "C": 124, "fehler": 0},
    "Vier Klassen, reichlich": {"aufgabe": "vier", "C": 164, "fehler": 0},
    "Gleiche Preise unten": {"aufgabe": "gleich", "C": 60, "fehler": 0},
    "Prognose 20 % zu niedrig": {"aufgabe": "drei", "C": 20, "fehler": -20},
}
PRESET_HELP_MIT = {
    "Drei Klassen": "Drei Klassen mit Poisson-Nachfrage, 20 Plätze. EMSR-a, EMSR-b und die exakte Rechnung schützen hier gleich: ein Fall ohne Unterschied.",
    "Zwei Klassen": "Zwei Klassen mit Poisson-Nachfrage, 30 Plätze: Bei zwei Klassen sind EMSR-a und EMSR-b dieselbe Formel (Littlewood in der Normalnäherung).",
    "Vier Klassen, knapp": "Vier Klassen (Zahlen nach van Ryzin/McGill, gerundete Normalverteilung), 124 Plätze.",
    "Vier Klassen, reichlich": "Dieselben vier Klassen mit 164 Plätzen.",
    "Gleiche Preise unten": "Zwei untere Klassen zum selben Preis, die mittlere mit großer Streuung: hier irrt EMSR-b deutlich.",
    "Prognose 20 % zu niedrig": "Drei Klassen; alle Regeln rechnen mit Nachfragemitteln, die um 20 % zu niedrig sind.",
}

_OHNE_BASIS = {"C": 100, "m": 2, "rmin": 50, "mu_teuer": 0.4, "mu_billig": 0.9, "cv": 0.35, "start": "grenze", "schritt": "standard",
               "abfahrten": 200, "faktor": 1.0, "zeit": 200, "konstant": False, "gegenfolge": False, "seed": 35}
PRESETS_OHNE = {
    "Zwei Preise": dict(_OHNE_BASIS),
    "Vier Preise": {**_OHNE_BASIS, "m": 4, "rmin": 25},
    "Winzige Abfahrt": {**_OHNE_BASIS, "C": 3, "rmin": 25},
    "Nachfrage bricht ein": {**_OHNE_BASIS, "faktor": 0.5},
    "Gegenfolge": {**_OHNE_BASIS, "C": 9, "gegenfolge": True},
}
PRESET_HELP_OHNE = {
    "Zwei Preise": "Der billige Preis ist halb so hoch wie der teure, 100 Plätze, kein Nachfragesprung.",
    "Vier Preise": "Vier Preise (1000, 750, 500, 250), 100 Plätze.",
    "Winzige Abfahrt": "Drei Plätze und ein billiger Preis von einem Viertel: Die Rundung auf ganze Plätze senkt die Zusage deutlich (50 statt 57,1 %).",
    "Nachfrage bricht ein": "Nach 200 Abfahrten halbiert sich die teure Nachfrage.",
    "Gegenfolge": "Neun Plätze: eine Anfragefolge, die gegen das Nachführen konstruiert ist.",
}
PRESETS = {**PRESETS_MIT, **PRESETS_OHNE}
PRESET_HELP = {**PRESET_HELP_MIT, **PRESET_HELP_OHNE}
