"""Zahlen in deutscher Schreibweise (Dezimalkomma, Tausenderpunkt)."""


def z(x: float, stellen: int = 1) -> str:
    s = f"{x:,.{stellen}f}".replace(",", "#").replace(".", ",").replace("#", ".")
    return "0" + s[2:] if s.startswith("-0") and set(s[2:]) <= {"0", ","} else s


def plaetze(k: int) -> str:
    return f"{k} Platz" if k == 1 else f"{k} Plätze"
