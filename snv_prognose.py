"""Prognosefehler: verfälschte Nachfragemittel. Die Regel rechnet mit den verfälschten, bewertet wird mit den wahren."""

import math

from snv_rng import SplitMix64

SIGMA_ZUFALL = 0.2


def faktoren_gemeinsam(n: int, fehler_prozent: float) -> tuple:
    """Alle Mittel um denselben Anteil falsch; fehler_prozent = -20 heißt 20 % zu niedrig."""
    return (1.0 + fehler_prozent / 100.0,) * n


def faktoren_zufaellig(n: int, seed: int, sigma: float = SIGMA_ZUFALL) -> tuple:
    """Je Klasse ein eigener lognormaler Faktor mit Erwartungswert 1 (sigma = Standardabweichung des Logarithmus)."""
    rng = SplitMix64(seed)
    return tuple(math.exp(-0.5 * sigma * sigma + sigma * rng.normal()) for _ in range(n))
