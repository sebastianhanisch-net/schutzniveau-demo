"""Gemeinsame Fixtures: die Mini-Instanz aus den Handbeispielen (zwei Klassen, vier Plätze)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def mini():
    """Zwei Klassen zu 1000 und 400, C = 4: teure Nachfrage 0..3 gleich wahrscheinlich, billige Nachfrage 2 oder 4 je zur Hälfte.
    Von Hand: erwarteter Erlös bei Schutz 0..4 ist 1825, 2000, 2050, 1900, 1500; bester Schutz 2."""
    preise = (1000.0, 400.0)
    pmfs = [np.array([0.25, 0.25, 0.25, 0.25]), np.array([0.0, 0.0, 0.5, 0.0, 0.5])]
    return preise, pmfs, 4
