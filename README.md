# Wie viel Platz freihalten? – Schutzniveaus mit und ohne Prognose

**[→ Demo live ausprobieren](https://sebastianhanisch-schutzniveau-demo.streamlit.app/)**

Interaktive Konzept-Demo der Linie „Revenue Management und Preise“ im Portfolio von Sebastian Hanisch (Operations Research und Machine Learning). Ein Containerschiff
hat **C Slots**, verkauft in **Buchungsklassen** mit verschiedenen Preisen; die billigen Klassen buchen zuerst. Das **Schutzniveau** sagt, wie viele Slots die
billigeren Klassen nicht bekommen. Alle Daten sind erfunden; ein Anwendungsbeispiel, keine Beratung.

Die App hat zwei Ansichten (Umschalter in der Hauptfläche, nur die sichtbare rechnet; der Permalink merkt sie):

- **Mit Prognose:** Littlewood, EMSR-a und EMSR-b gegen die exakte Stufen-DP; Prognosefehler gegen Regelwahl.
- **Ohne Prognose:** feste Buchungsgrenzen allein aus den Preisen (mit Zusage gegen Vorwissen) gegen Schutzniveaus, die nach jeder Abfahrt nachgeführt werden.

## Kernfrage

Wie viele Plätze hält man für später buchende, besser zahlende Kunden frei – und was kostet es, wenn dabei die Rechenregel einfacher ist als nötig, die Prognose falsch
oder gar keine Prognose vorhanden?

## Modell

Eine Abfahrt, C Slots, Klassen 1 (teuerste) bis n; Nachfrage je Klasse ganzzahlig, unabhängig, Verteilung bekannt (Ansicht „Mit Prognose“); Klasse n bucht vollständig
zuerst; keine Stornos, keine No-Shows, kein Ausweichen zwischen Klassen. Ein Schutzniveau y_j hält y_j Plätze für die Klassen 1 bis j gegen Klasse j+1 frei
(Buchungsgrenze C − y_j). Ansicht „Ohne Prognose“: Preise bekannt, je Anfrage ein Slot, sofort und unwiderruflich. Formeln im Expander „📐 Mathematische Formulierung“.

## Methodik

| Verfahren | Kurz | Modul |
|---|---|---|
| Exakte Stufen-DP | Wahrheit des statischen Modells | `snv_dp.py` |
| Littlewood | größtes y mit P(D1 ≥ y) > p2 / p1 | `snv_regeln.py` |
| EMSR-a, EMSR-b | Littlewood-Näherungen für viele Klassen, Normalformel, halbe Plätze aufwärts | `snv_regeln.py` |
| Feste Buchungsgrenzen (nach Ball/Queyranne) | nur Preise und C; Zusage gegen Vorwissen, je Anfragefolge | `snv_bq.py` |
| Nachführen (nach van Ryzin/McGill) | Niveau hinauf, wenn die geschützten Plätze verlangt wurden, sonst hinunter; Rundung per Los | `snv_nachfuehren.py` |

Verglichen wird in Erlös je Abfahrt in Prozent der exakten DP bei richtiger Verteilung (Verlust = 100 % minus Anteil). Die Schrittweite „Standard“ ist
200/(k+10) (Plätze, aus dem Zahlenbeispiel der Quelle), „abgestimmt“ ist C/(k+1), gewählt auf je 150 getrennten Zufallsaufgaben mit zwei und vier Preisen.

Raster „Mit Prognose“: je 1500 Zufallsaufgaben in zwei Rastern (Zufalls-Seeds 7001 und 7002): 3 bis 6 Klassen, C 20 bis 200, erwartete Nachfrage / C von 0,7 bis 2,0,
billigere Preise 0,15 bis 0,95 des höchsten, Poisson, negativ binomial oder gerundete Normalverteilung. Raster „Ohne Prognose“: 400 Zufallsaufgaben mit je 40 Folgen
(Nachführen, Sprung) bzw. 1500 Aufgaben mit exakten Erwartungswerten (gegen EMSR-b), mit zwei oder vier Preisen, gerundete Normalverteilung, C 10 bis 100
(zwei Preise) bzw. 20 bis 100 (vier Preise).

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen gelten für die genannten Aufgaben. Die Raster sind eingefroren (`snv_tabellen.json`, Erzeuger `tools/snv_make_tables.py`, Prüfung mit `--check`).

### Mit Prognose (billig bucht zuerst, Nachfrage unabhängig und bekannt)

| Frage | Befund | Test |
|---|---|---|
| Wie nah liegt EMSR-b an der exakten DP? | In 2998 von 3000 Zufallsaufgaben unter 1 % Verlust; Median 0,005 / 0,004 %, 95-%-Wert 0,12 / 0,11 %, schlechteste 0,88 / 1,36 % (zwei Raster) | `test_claims.py::test_raster_emsr` |
| Und EMSR-a? | Unter 1 % in 1477 / 1481 von je 1500; Median 0,039 / 0,034 %, 95-%-Wert 0,58 / 0,52 %, schlechteste 2,58 / 1,92 % | `test_claims.py::test_raster_emsr` |
| Prognosefehler: alle Mittel um 20 % falsch | Selbst die exakte DP verliert im Median 1,6 bis 2,0 %; bei 5 % Fehler etwa 0,1 %, bei 10 % 0,43 bis 0,49 %, bei 30 % 3,3 bis 4,4 % | `test_claims.py::test_raster_prognosefehler` |
| Wann kostet die Regel mehr als der Fehler? | Aufgaben (je 1500), in denen EMSR-b mehr kostet als der Fehler: bei 5 % 146 bis 150, bei 10 % 35 bis 49, bei 20 % 3 bis 10, bei 30 % 0 bis 3 | `test_claims.py::test_raster_prognosefehler` |
| Fehler je Klasse zufällig (σ 0,2 im Logarithmus) | Median 0,36 / 0,32 %, 95-%-Wert 4,8 / 5,1 %; in 99 / 109 Aufgaben kostet die Regel mehr | `test_claims.py::test_raster_prognosefehler` |
| Gegenfall (gezielt gesucht) | Zwei untere Klassen zum selben Preis, die mittlere mit großer Streuung: EMSR-b verliert 6,94 %, mehr als der Fehler von ±20 % die exakte DP dort kostet (3,09 und 2,26 %), bei Mitteln 20 % zu niedrig bzw. zu hoch; Nachfrage gerundet normalverteilt, unter 0 auf 0 gesetzt | `test_claims.py::test_falle` |
| Hängt das an der Ungleichheit? | Gleiche Streuung in allen Klassen (Variationskoeffizient 0,15 / 0,3 / 0,6) bei denselben Preisen: 0,20 / 1,81 / 4,68 % Verlust | `test_claims.py::test_falle` |
| Wie groß wird der Verlust bei gezielter Suche? | Bis 11,7 % (drei Klassen, C = 60, siehe Suchraum in der App); mit drittem Preis höchstens 0,7 × zweiter noch 5,0 % (kein bewiesenes Maximum) | `test_claims.py::test_suche` |
| Voreinstellung „Drei Klassen“ | EMSR-a, EMSR-b und DP schützen gleich (5 und 16); ohne Schutz gingen 33,4 % verloren; Mittel 20 % zu niedrig: 3,64 % bei allen drei | `test_claims.py::test_beispielaufgaben` |
| Vier Klassen (Zahlen nach van Ryzin/McGill) | 124 Plätze: EMSR-b 0,098 %, EMSR-a 0,015 %; 164 Plätze: 0,022 % und 0,004 % | `test_claims.py::test_beispielaufgaben` |

Anderes Modell, anderer Befund: In der [Teilstrecken-Demo](https://sebastianhanisch-teilstrecken-buchung-demo.streamlit.app/) (Netz, nur die langen Fahrten
verfälscht) verliert die exakte Rechnung in vier Szenarien bei bis zu 50 % Fehler höchstens 0,42 %.

### Ohne Prognose

| Frage | Befund | Test |
|---|---|---|
| Was lässt sich aus den Preisen zusagen? | Je Anfragefolge mindestens 1 / (2 − r) des Erlöses bei Vorwissen (zwei Preise, teilbare Plätze), r = billig / teuer | `test_einheiten.py`, `test_oracle_schutzniveau.py` |
| Und mit kaufmännisch gerundeten Buchungsgrenzen? | r = 0,5: 50,0 % bei C = 1, 66,7 % bei C = 3, 62,5 % bei C = 4, 66,0 % bei C = 50 (stetig 66,7 %). In 400 Zufallsaufgaben mit C 2 bis 12 liegt die Zusage dieser gerundeten Grenzen immer unter der stetigen, höchstens 25,8 Punkte (mit den jeweils besten ganzen Grenzen höchstens 18,8); abgerundet bei C = 1: 0 % | `test_claims.py::test_zusage` |
| Nachführen gegen die feste Grenze (stationär, billig zuerst, Start an der Grenze, Standard) | Ertragssumme der Abfahrten 1 bis n in % der DP, zwei Preise: feste Grenze 93,5; Nachführen 96,7 (n = 10), 99,0 (n = 100), 99,8 (n = 1000). Vier Preise: 91,8 gegen 96,2 / 99,0 / 99,8 | `test_claims.py::test_nachfuehren` |
| Gilt das für jede Aufgabe? | Nein: nach 10 Abfahrten liegt das Nachführen in 25 % (zwei Preise) bzw. 13 % (vier Preise) der Aufgaben noch mehr als 0,5 Punkte zurück | `test_claims.py::test_nachfuehren` |
| Streuung über die Aufgaben (n = 100) | 5-%-Wert der Ertragssumme: feste Grenze 76,7 / 74,4, Nachführen (Standard) 97,3 / 97,7 (zwei / vier Preise) | `test_claims.py::test_nachfuehren` |
| Zusage verloren | Anteil der Abfahrten 1 bis 50 unter der ganzzahligen Zusage der festen Grenze: Standard 3,85 % (zwei Preise) und 0,30 % (vier); die feste Grenze 0 | `test_claims.py::test_nachfuehren` |
| Gegen eine Prognose | Die feste Grenze liegt im Mittel hinter EMSR-b, wenn alle Mittel um −50 bis +50 % falsch sind (zwei Preise −0,2 bis −6,5 Punkte); bei −75 % und bei +100 % ist sie vorn. Eine Zusage ist keine Aussage über den mittleren Erlös | `test_claims.py::test_gegen_prognose` |
| Gegenfall (zwei Preise): teure Nachfrage halbiert (nach 200 Abfahrten) | Abfahrten 201 bis 225, zwei Preise: feste Grenze 96,8, Standard 94,3, abgestimmt 91,2, konstant 97,7 (Schrittweite auf Sprüngen ×2 und ×0,5 gewählt); bei vier Preisen bleibt das Nachführen vorn: 94,6 / 98,0 / 97,0 / 98,7 (feste Grenze / Standard / abgestimmt / konstant) | `test_claims.py::test_sprung` |
| Teure Nachfrage verdoppelt | zwei Preise: feste Grenze 85,4, Standard 96,4; vier Preise: 85,2 und 97,4 | `test_claims.py::test_sprung` |
| Gegenfall: gegen das Nachführen konstruiert | C = 9, r = 0,5, eine Abfahrt ohne teure Nachfrage, dann je 9 Anfragen: Nachführen (Standardfolge, Start an der Grenze) 50,0 % des Erlöses bei Vorwissen, die feste Grenze 66,7 %. Mit abgestimmter Folge 54,2 %; abgestimmt und Start „alles geschützt“ 87,5 %, dort liegt das Nachführen vorn | `test_claims.py::test_presets_ohne` |
| Gegenfall: winzige Abfahrt | C = 3, r = 0,25: Nach 200 Abfahrten holt das Nachführen 92,4 % (abgestimmt 97,8 %), die feste Grenze 100,0 % der DP | `test_claims.py::test_presets_ohne` |

## Ehrliche Grenzen

- Statisches Modell: billig bucht vollständig zuerst. Bei gemischten Ankünften ist die Rechnung nicht mehr exakt; hier nicht gemessen.
- Keine No-Shows, Stornos, Überbuchung, kein Ausweichen zwischen Klassen, nur eine Abfahrt ohne Netz.
- Die Verteilung gilt als bekannt bzw. ihr Fehler als vorgegeben; Schätzen aus Verkaufsdaten (abgeschnitten durch die eigene Buchungsgrenze) ist nicht Teil der Demo.
- Für EMSR wurde in den gelesenen Quellen keine Gütegarantie gefunden; „nah am Optimum“ ist ein Messbefund auf den genannten Rastern.
- „Alle Mittel gemeinsam um x % falsch“ ist eine bestimmte Fehlerart; andere Fehler (Streuung, Form, einzelne Klassen) können anders wirken.
- Das Nachführen sieht nach jeder Abfahrt, ob die geschützten Plätze verlangt wurden; die feste Grenze sieht nichts außer Preisen und Kapazität. Es braucht eine
  gleichbleibende Welt, gibt keine Zusage je Abfahrt und ist bei kleinen Kapazitäten mit der Standardfolge nicht an C angepasst.
- Alle Ansätze rechnen risikoneutral; Streuung des Erlöses ist nur in der Ansicht „Ohne Prognose“ als Verteilung sichtbar.

## Befunde und Korrekturen

Einschränkungen, die zu den Befunden oben gehören:

- Gleiche untere Preise sind keine Voraussetzung für einen großen Verlust von EMSR-b: Die gezielte Suche fand bis 11,7 %, mit drittem Preis höchstens 0,7 × zweiter
  noch 5,0 %. Auch bei gleicher Streuung in allen Klassen wird der Verlust auf der Fallenaufgabe mit großer Streuung deutlich (4,68 % bei Variationskoeffizient 0,6).
- Gegen eine Prognose liegt die feste Grenze bei +75 % Fehler mit zwei Preisen etwa gleichauf (+0,02 Punkte), mit vier Preisen noch leicht hinten (−0,23).
- Unter die stetige Zusage fällt das Nachführen (zwei Preise, Abfahrten 1 bis 50) fast so oft wie die feste Grenze mit ganzen Plätzen (4,1 gegen 4,4 %);
  gegen die ganzzahlige Zusage sind es 3,85 %.
- In der Voreinstellung „Winzige Abfahrt“ (C = 3) liegt das Nachführen nach 200 Abfahrten noch hinter der festen Grenze.

## Tests

230 Tests (`pytest tests`): Handbeispiele an Mini-Instanzen, Orakel gegen die Definition (Aufzählung aller Nachfragen und Anfragefolgen, Wahrscheinlichkeitsgleichung
von EMSR), Eigenschaften, Randfälle und Zweige, Verdikte, Presets, Layout und Permalink, AppTest beider Ansichten, Footer, Laufzeit-Importe, Zahlen dieser README
(`test_claims.py`, Raster als Bänder), `modul_frisch`.

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App mit den zwei Ansichten |
| `snv_dp.py` | Exakte Stufen-DP (Original der Linie) |
| `snv_regeln.py` | Littlewood, EMSR-a, EMSR-b (Original der Linie) |
| `snv_nachfuehren.py` | Nachführen der Schutzniveaus (Original der Linie) |
| `snv_bq.py` | Feste Buchungsgrenzen und ihre Zusage |
| `snv_ohne.py` | Rechnungen der Ansicht „Ohne Prognose“ |
| `snv_evaluation.py` | Auswertung „Mit Prognose“ und Verdikte |
| `snv_welt.py`, `snv_verteilung.py`, `snv_prognose.py`, `snv_rng.py` | Aufgaben, Verteilungen, Prognosefehler, SplitMix64 |
| `snv_constants.py`, `snv_presets.py`, `snv_layout.py`, `snv_format.py`, `snv_visualization.py` | Regler und Presets, Permalink, Kopf, Zahlformat, Abbildungen |
| `snv_tabellen.json`, `tools/snv_make_tables.py` | Eingefrorene Raster und ihr Erzeuger |
| `modul_frisch.py` | Hilfsmodule nach einem Update neu laden |
| `tests/` | siehe oben |

## Bewusst nicht umgesetzt

- Gemischte Ankünfte, Überbuchung, Netz, Ausweichverhalten, Preissetzung: eigene Themen.
- Neulösen an der Klassengrenze: in der App nur als Satz, ohne Aussage über den mittleren Erlös.
- Kein PDF-Export.

## Literatur

- van Ryzin und Talluri, *An Introduction to Revenue Management*, INFORMS Tutorials in Operations Research 2005, Abschnitt 2.3: Littlewood-Regel, EMSR-a und
  EMSR-b. Littlewood (1972), Belobaba und Brumelle/McGill (1993) sind nach diesem Text zitiert.
- van Ryzin und McGill, *Revenue Management Without Forecasting or Optimization*, Management Science 46 (2000): Nachführen der Schutzniveaus, Voraussetzungen
  der Konvergenz, Schrittfolge 200/(k+10) und das Zahlenbeispiel mit vier Klassen.
- Ball und Queyranne (erschienen in Operations Research 57, 2009), zitiert nach Lan, *Robust Revenue Management with Limited Information*, Dissertation
  University of Maryland 2008, Kapitel 3: feste Buchungsgrenzen und ihre Zusage, Los beim Runden. Lan führt das Arbeitspapier von 2006 an.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

Repository: [github.com/sebastianhanisch-net/schutzniveau-demo](https://github.com/sebastianhanisch-net/schutzniveau-demo)

Gebaut mit Streamlit, Plotly und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
