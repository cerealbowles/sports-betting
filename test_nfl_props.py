"""nfl_props: parsing ESPN's DraftKings prop entries, and fetch caching."""
import unittest
from unittest import mock

import nfl_props as np_


def item(athlete, type_id, line):
    return {'athlete': {'$ref': f'http://sports.core.api.espn.com/v2/sports/football/leagues/nfl/seasons/2026/athletes/{athlete}?lang=en'},
            'type': {'id': type_id, 'name': 'x'}, 'current': {'target': {'value': line}}, 'open': {'target': {'value': line + 1}}}


class TestParse(unittest.TestCase):
    def test_lines_by_player(self):
        items = [item(4038941, '8', 226.5), item(4038941, '8', 226.5),      # over and under
                 item(3117251, '12', 64.5), item(3117251, '14', 2.5),
                 item(3117251, '9', 19.5),                                   # completions: not used
                 {'team': {'$ref': 'teams/24'}, 'type': {'id': '8'}, 'current': {'target': {'value': 10.5}}}]
        self.assertEqual(np_.parse(items), {4038941: {'pyd': 226.5}, 3117251: {'ryd': 64.5, 'rec': 2.5}})

    def test_disagreeing_entries_are_dropped(self):
        self.assertEqual(np_.parse([item(1, '13', 40.5), item(1, '13', 45.5), item(1, '14', 3.5)]), {1: {'rec': 3.5}})

    def test_empty(self):
        self.assertEqual(np_.parse(None), {})
        self.assertEqual(np_.parse([{'type': {'id': '8'}, 'current': {}}]), {})


class TestFetch(unittest.TestCase):
    def setUp(self):
        np_._failed.clear()

    @mock.patch.object(np_.shared_cache, 'put')
    @mock.patch.object(np_.shared_cache, 'get', return_value=None)
    @mock.patch.object(np_.requests, 'get')
    def test_fetch_caches_with_string_keys(self, get, cache_get, cache_put):
        get.return_value = mock.Mock(status_code=200, json=lambda: {'items': [item(7, '13', 55.5)]})
        get.return_value.raise_for_status = lambda: None
        self.assertEqual(np_.week_lines(['401', None, '401']), {7: {'wyd': 55.5}})
        self.assertEqual(get.call_count, 1)
        cache_put.assert_called_once_with('nfl_props_401', {'7': {'wyd': 55.5}})

    @mock.patch.object(np_.shared_cache, 'get', return_value={'7': {'wyd': 55.5}})
    @mock.patch.object(np_.requests, 'get')
    def test_cache_hit_restores_int_ids(self, get, cache_get):
        self.assertEqual(np_.game_lines('401'), {7: {'wyd': 55.5}})
        get.assert_not_called()

    @mock.patch.object(np_.shared_cache, 'get', return_value=None)
    @mock.patch.object(np_.requests, 'get', side_effect=np_.requests.ConnectionError())
    def test_failure_waits_before_retrying(self, get, cache_get):
        self.assertEqual(np_.game_lines('401'), {})
        self.assertEqual(np_.game_lines('401'), {})
        self.assertEqual(get.call_count, 1)


if __name__ == '__main__':
    unittest.main()
