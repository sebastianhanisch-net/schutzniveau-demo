"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), Zahlen in deutscher Schreibweise."""

import numpy as np
import plotly.graph_objects as go

import snv_constants as C
from snv_format import z


def _base(fig, height=320):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.25), plot_bgcolor="rgba(0,0,0,0)", separators=",.")
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def segmente(niveaus, Cap: int) -> list:
    """Zerlegung der C Plätze: [Plätze nur für Klasse 1, zusätzlich für 1..2, ..., offen für alle]. Fallende Niveaus zählen als 0 Plätze."""
    grenzen = np.maximum.accumulate(np.clip(np.asarray(niveaus, dtype=int), 0, Cap)) if len(niveaus) else np.array([], dtype=int)
    stufen = np.concatenate(([0], grenzen, [Cap]))
    return [int(x) for x in np.diff(stufen)]


def build_niveaus(zeilen: dict, Cap: int, n: int):
    """zeilen: Name -> Schutzniveaus. Gestapelter Balken über die C Plätze."""
    namen = list(zeilen)[::-1]
    teile = [segmente(zeilen[name], Cap) for name in namen]
    fig = go.Figure()
    for j in range(n):
        offen = j == n - 1
        label = "offen für alle Klassen" if offen else ("nur Klasse 1" if j == 0 else f"zusätzlich bis Klasse {j + 1}")
        werte = [t[j] for t in teile]
        fig.add_trace(go.Bar(y=namen, x=werte, name=label, orientation="h", marker_color=C.FARBE_OFFEN if offen else C.KLASSENFARBEN[j],
                             text=[str(w) if w >= max(3, Cap // 20) else "" for w in werte], textposition="inside", insidetextanchor="middle",
                             hovertemplate="%{y}: %{x} Plätze " + label + "<extra></extra>"))
    fig.update_layout(barmode="stack")
    fig.update_xaxes(title_text="Plätze der Abfahrt", range=[0, Cap])
    return _base(fig, 120 + 40 * len(namen))


def build_verluste(verluste: dict):
    namen = list(verluste)
    fig = go.Figure(go.Bar(x=namen, y=[verluste[k] for k in namen], marker_color=[C.FARBE_REGEL.get(k, "#4c78a8") for k in namen],
                           text=[f"{z(verluste[k], 2)} %" for k in namen], textposition="outside", cliponaxis=False,
                           hovertemplate="%{x}: %{y:.3f} %<extra></extra>"))
    fig.update_yaxes(title_text="Verlust gegen die exakte DP (%)", range=[0, max(max(verluste.values()) * 1.2, 0.5)])
    return _base(fig, 300)


def build_platzwert(d: dict):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d["x"], y=d["wert"], mode="lines+markers", line=dict(color=C.KLASSENFARBEN[0]),
                             name="Wert des x-ten freigehaltenen Platzes: p1 · P(D1 ≥ x)", hovertemplate="x = %{x}: %{y:.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[1, d["C"]], y=[d["p2"], d["p2"]], mode="lines", line=dict(color=C.KLASSENFARBEN[4], dash="dash"), name="Preis p2 einer sicheren Buchung"))
    if d["y"] > 0:
        fig.add_vline(x=d["y"] + 0.5, line=dict(color=C.KLASSENFARBEN[1], width=2))
        fig.add_annotation(x=d["y"] + 0.5, y=1.02, yref="paper", text=f"y = {d['y']}", showarrow=False, yanchor="bottom")
    fig.add_vline(x=d["mittel"], line=dict(color="gray", width=1, dash="dot"))
    fig.add_annotation(x=d["mittel"], y=0.02, yref="paper", text=f"Mittel {z(d['mittel'])}", showarrow=False, yanchor="bottom", xanchor="left",
                       bgcolor="rgba(255,255,255,0.85)", font=dict(color="#333333"))
    fig.update_xaxes(title_text="x-ter für Klasse 1 freigehaltener Platz")
    fig.update_yaxes(title_text="erwarteter Erlös des Platzes", rangemode="tozero")
    return _base(fig, 340)


def build_fehlerkurve(rows: list):
    x = [r["fehler"] for r in rows]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=[r["dp"] for r in rows], mode="lines+markers", name="exakte DP mit falscher Prognose", line=dict(color=C.FARBE_REGEL["Exakte DP"])))
    fig.add_trace(go.Scatter(x=x, y=[r["emsr_b"] for r in rows], mode="lines+markers", name="EMSR-b mit falscher Prognose", line=dict(color=C.FARBE_REGEL["EMSR-b"])))
    fig.add_trace(go.Scatter(x=x, y=[r["regel"] for r in rows], mode="lines", name="EMSR-b mit richtiger Verteilung", line=dict(color="gray", dash="dash")))
    fig.update_xaxes(title_text="Fehler aller Nachfragemittel (%)")
    fig.update_yaxes(title_text="Verlust gegen die exakte DP (%)", rangemode="tozero")
    return _base(fig, 340)


def build_histogramm(werte: list):
    kanten = [0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0]
    namen = ["< 0,01", "0,01 bis 0,05", "0,05 bis 0,1", "0,1 bis 0,25", "0,25 bis 0,5", "0,5 bis 1", "1 bis 2", "ab 2"]
    anzahl = np.histogram(werte, bins=kanten + [float("inf")])[0]
    fig = go.Figure(go.Bar(x=namen, y=anzahl, marker_color=C.FARBE_REGEL["EMSR-b"], text=[str(int(a)) for a in anzahl], textposition="outside", cliponaxis=False,
                           hovertemplate="%{x} %: %{y} Aufgaben<extra></extra>"))
    fig.update_xaxes(title_text="Verlust von EMSR-b gegen die exakte DP (%)", type="category")
    fig.update_yaxes(title_text="Zahl der Aufgaben", range=[0, max(1, int(anzahl.max())) * 1.15])
    return _base(fig, 300)


def build_grenzen(zeilen: dict, Cap: int):
    """Buchungsgrenzen (Länge m, Grenze 0 = C) als gestapelte Schutzbereiche."""
    return build_niveaus({k: [Cap - b for b in g[1:]] for k, g in zeilen.items()}, Cap, len(next(iter(zeilen.values()))))


def build_folge(verkauft: list, vorwissen: list, Cap: int):
    """Plätze je Klasse: was die gerundete feste Grenze auf der schlechtesten Folge verkauft und was mit Vorwissen verkauft würde."""
    m = len(verkauft)
    namen = ["mit Vorwissen", "feste Grenze"]
    fig = go.Figure()
    for k in range(m - 1, -1, -1):
        fig.add_trace(go.Bar(y=namen, x=[vorwissen[k], verkauft[k]], orientation="h", name=f"Klasse {k + 1}", marker_color=C.KLASSENFARBEN[k],
                             hovertemplate="%{y}: %{x} Plätze Klasse " + str(k + 1) + "<extra></extra>"))
    fig.update_layout(barmode="stack")
    fig.update_xaxes(title_text="verkaufte Plätze", range=[0, Cap])
    return _base(fig, 220)


def build_wege(wege: dict, namen: dict, farben: dict, optimum, bq):
    """Median (über die Folgen) des benutzten ersten Schutzniveaus, mit Band 10 bis 90 % je Schrittfolge."""
    fig = go.Figure()
    for art, w in wege.items():
        y = w[..., 0]
        x = list(range(1, y.shape[0] + 1))
        unten, mitte, oben = (np.quantile(y, q, axis=1) for q in (0.1, 0.5, 0.9))
        fig.add_trace(go.Scatter(x=x + x[::-1], y=list(oben) + list(unten)[::-1], fill="toself", fillcolor=farben[art], opacity=0.18, line=dict(width=0),
                                 hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=x, y=mitte, mode="lines", name=namen[art], line=dict(color=farben[art])))
    n = next(iter(wege.values())).shape[0]
    fig.add_trace(go.Scatter(x=[1, n], y=[optimum, optimum], mode="lines", name="bestes festes Niveau (DP)", line=dict(color="gray", dash="dash")))
    fig.add_trace(go.Scatter(x=[1, n], y=[bq, bq], mode="lines", name="feste Grenze", line=dict(color=C.FARBE_BQ, dash="dot")))
    fig.update_xaxes(title_text="Abfahrt")
    fig.update_yaxes(title_text="Schutzniveau für Klasse 1 (Plätze)", rangemode="tozero")
    return _base(fig, 340)


def build_summen(bq, summen: dict, namen: dict, farben: dict):
    x = list(range(1, len(bq) + 1))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=np.round(bq, 3), mode="lines", name="feste Grenze", line=dict(color=C.FARBE_BQ)))
    for art, s in summen.items():
        fig.add_trace(go.Scatter(x=x, y=np.round(s, 3), mode="lines", name=namen[art], line=dict(color=farben[art])))
    fig.update_xaxes(title_text="Abfahrten 1 bis n")
    fig.update_yaxes(title_text="Ertragssumme in % der exakten DP")
    return _base(fig, 340)


def build_verteilung(werte: dict, farben: dict):
    fig = go.Figure()
    for name, w in werte.items():
        fig.add_trace(go.Box(x=np.round(w, 3), name=name, marker_color=farben.get(name, "#4c78a8"), boxpoints="outliers", orientation="h"))
    fig.update_xaxes(title_text="Ertragssumme am Ende in % der exakten DP, je Folge")
    fig.update_layout(showlegend=False)
    return _base(fig, 220)


def build_sprung(s, ab: int):
    x = list(range(ab + 1, len(s.erloes["feste Grenze"]) + 1))
    fig = go.Figure()
    for name, farbe in (("feste Grenze", C.FARBE_BQ), ("Nachführen", C.FARBE_STANDARD)):
        fig.add_trace(go.Scatter(x=x, y=np.round(s.erloes[name][ab:], 3), mode="lines", name=name, line=dict(color=farbe)))
    fig.add_vline(x=s.zeitpunkt + 0.5, line=dict(color="gray", dash="dash"))
    fig.update_xaxes(title_text="Abfahrt (senkrechte Linie: Sprung)")
    fig.update_yaxes(title_text="Erlös je Abfahrt in % der DP des Zustands")
    return _base(fig, 320)


def build_quote(s, ab: int, folge: int = 0):
    x = list(range(ab + 1, s.quote["feste Grenze"].shape[0] + 1))
    fig = go.Figure()
    for name, farbe in (("feste Grenze", C.FARBE_BQ), ("Nachführen", C.FARBE_STANDARD)):
        fig.add_trace(go.Scatter(x=x, y=np.round(100 * s.quote[name][ab:, folge], 3), mode="markers", name=name, marker=dict(color=farbe, size=5)))
    fig.add_trace(go.Scatter(x=[x[0], x[-1]], y=[100 * s.q, 100 * s.q], mode="lines", name="ganzzahlige Zusage", line=dict(color="gray")))
    fig.add_vline(x=s.zeitpunkt + 0.5, line=dict(color="gray", dash="dash"))
    fig.update_xaxes(title_text="Abfahrt (eine der Folgen)")
    fig.update_yaxes(title_text="Erlös in % des Erlöses bei Vorwissen", rangemode="tozero")
    return _base(fig, 300)
