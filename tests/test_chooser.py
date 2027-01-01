import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("pandas")
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import chooser  # noqa: E402


def test_gate_learns_to_trust_the_wet_model_when_the_track_is_wet():
    rng = np.random.default_rng(0)
    wet_share = rng.uniform(0, 1, 2000)
    actual = 90_000 + 15_000 * wet_share  # the track gets slower as it gets wetter
    dry = np.full_like(actual, 90_000.0)  # a dry model, right only when dry
    wet = actual + rng.normal(0, 300, actual.size)  # a wet model, close throughout
    params = chooser.fit_gate(wet_share[:, None] * 3, dry, wet, actual)
    w = chooser._gate(params, np.array([[0.0], [3.0]]))
    assert w[1] > 0.9  # soaking: the wet model
    blend = chooser._gate(params, wet_share[:, None] * 3)
    error = np.abs(blend * wet + (1 - blend) * dry - actual).mean()
    assert error < np.abs(dry - actual).mean() / 5
