import unittest
from datetime import datetime, timezone
from unittest import mock

import nfl_weather as nw


def _hourly(start_hour, precip, prob, wind=8.0, temp=40.0):
    times = [f'2026-12-20T{h:02d}:00' for h in range(24)]
    n = len(times)
    return {'time': times, 'temperature_2m': [temp] * n, 'wind_speed_10m': [wind] * n,
            'wind_gusts_10m': [wind + 5] * n,
            'precipitation': [precip if start_hour <= h < start_hour + 4 else 0.0 for h in range(24)],
            'precipitation_probability': [prob if start_hour <= h < start_hour + 4 else 0 for h in range(24)]}


KICK = datetime(2026, 12, 20, 18, 0, tzinfo=timezone.utc)


class TestWeather(unittest.TestCase):
    def test_summarize_reads_the_kickoff_window(self):
        wx = nw.summarize(_hourly(18, 0.02, 70), KICK)
        self.assertEqual(wx['precip_in'], 0.08)
        self.assertEqual(wx['precip_prob'], 70)
        self.assertEqual(wx['temp'], 40)
        self.assertIsNone(nw.summarize(_hourly(18, 0, 0), datetime(2026, 12, 25, 18, tzinfo=timezone.utc)))

    def test_rain_points(self):
        wet = nw.summarize(_hourly(18, 0.02, 70), KICK)       # 0.08 in clears the line
        showers = nw.summarize(_hourly(18, 0.0, 40), KICK)
        dry = nw.summarize(_hourly(18, 0.0, 0), KICK)
        self.assertEqual(nw.rain_points('RB', wet), nw.RAIN_EFFECT_PTS)
        self.assertAlmostEqual(nw.rain_points('WR', showers), round(nw.RAIN_EFFECT_PTS * 0.4, 1))
        self.assertEqual(nw.rain_points('QB', dry), 0.0)
        self.assertEqual(nw.rain_points('K', wet), 0.0)
        self.assertEqual(nw.rain_points('RB', nw.summarize(_hourly(18, 0.0, 15), KICK)), 0.0)

    def test_labels(self):
        self.assertEqual(nw.label(nw.summarize(_hourly(18, 0.02, 70), KICK)), ('Rain', 'gold'))
        self.assertEqual(nw.label(nw.summarize(_hourly(18, 0.02, 70, temp=28), KICK)), ('Snow', 'gold'))
        self.assertEqual(nw.label(nw.summarize(_hourly(18, 0.0, 0, wind=20), KICK)), ('Wind 20 mph', 'navy'))
        self.assertIsNone(nw.label(nw.summarize(_hourly(18, 0.0, 0), KICK)))

    def test_dome_skips_the_forecast(self):
        with mock.patch.object(nw, '_hourly') as fetch:
            self.assertEqual(nw.game_weather('DET', KICK, now=KICK), {'dome': True})
            fetch.assert_not_called()

    def test_outdoor_game(self):
        with mock.patch.object(nw, '_hourly', return_value=_hourly(18, 0.0, 10)):
            wx = nw.game_weather('CHI', KICK, now=KICK)
        self.assertFalse(wx['dome'])
        self.assertEqual(wx['precip_prob'], 10)


if __name__ == '__main__':
    unittest.main()
