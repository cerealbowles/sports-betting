import os
import random
import tempfile
import unittest

import market_anchor as ma


class TestMarketAnchor(unittest.TestCase):


  def test_anchor_endpoints(self):
    assert abs(ma.anchor(0.70, 0.55, 0.0) - 0.55) < 1e-9
    assert abs(ma.anchor(0.70, 0.55, 1.0) - 0.70) < 1e-9
    mid = ma.anchor(0.70, 0.55, 0.1)
    assert 0.55 < mid < 0.57
    assert ma.anchor(None, 0.55, 0.1) is None
    assert ma.anchor(0.62, None, 0.1) == 0.62


  def test_fit_weight_finds_no_signal(self):
    # Outcomes drawn from the market: the model's disagreement is noise, so
    # the fit should land at or near zero and the result between it and the prior.
    rng = random.Random(3)
    recs = []
    for _ in range(3000):
      mkt = rng.uniform(0.2, 0.8)
      model = min(max(mkt + rng.uniform(-0.15, 0.15), 0.02), 0.98)
      recs.append((model, mkt, rng.random() < mkt))
    w, fitted, n = ma.fit_weight(recs, 0.10)
    assert n == 3000
    assert fitted <= 0.15
    assert min(fitted, 0.10) <= w <= max(fitted, 0.10)


  def test_fit_weight_finds_signal(self):
    # Outcomes drawn from the model: the fit should move toward trusting it.
    rng = random.Random(4)
    recs = []
    for _ in range(1500):
      model = rng.uniform(0.2, 0.8)
      mkt = min(max(model + rng.uniform(-0.15, 0.15), 0.02), 0.98)
      recs.append((model, mkt, rng.random() < model))
    _, fitted, _ = ma.fit_weight(recs, 0.10)
    assert fitted >= 0.4


  def test_snapshot_round_trip(self):
    with tempfile.TemporaryDirectory() as d:
      old = ma._SNAPSHOT_PATH
      ma._SNAPSHOT_PATH = os.path.join(d, 'snap.json')
      try:
        assert ma.load_weight('NFL') == ma.PRIOR_WEIGHT['NFL']
        ma.save_snapshot('NFL', 0.07, 0.03, 203)
        assert ma.load_weight('NFL') == 0.07
      finally:
        ma._SNAPSHOT_PATH = old
        ma._cache.update(mtime=None, payload={})


if __name__ == '__main__':
  unittest.main()
