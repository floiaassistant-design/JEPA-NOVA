import json
import unittest
from pathlib import Path
from unittest.mock import patch

from archive_horizons import targets

from hits_archive import RemoteZip, choose, inventory


class ArchiveTest(unittest.TestCase):
    def test_exclusions_and_order(self):
        ids = ['2015-02-01-00-00-00-1', '2015-03-01-00-00-00',
               '2015-04-01-00-00-00', '2015-04-01-00-01-00']
        old = ['2015-02-01-00-00-00-2.mp4']
        picked = choose(ids, old, ids[1:2])
        self.assertEqual(picked, choose(ids[::-1], old, ids[1:2]))
        self.assertEqual(len(picked), 1)
        self.assertIn(picked[0], ids[2:])

    def test_id(self):
        k = '2015-02-01-00-00-00-1'
        files = inventory(['dir/'+k+'_times.txt', k+'_denoised.mp4'])
        self.assertEqual(set(files[k]), {'_times.txt', '_denoised.mp4'})

    def test_partition(self):
        manifest = json.loads(Path('reports/e12o.json').read_text())
        names = manifest['confirmation']+manifest['reserve']
        self.assertEqual(len(names), 12)
        self.assertEqual(len({n[:10] for n in names}), 12)
        self.assertEqual(set(names), set(manifest['manifest']))

    def test_bounds(self):
        with patch('hits_archive.urllib.request.urlopen') as request:
            response = request.return_value.__enter__.return_value
            response.status = 200
            response.headers = {}
            with self.assertRaises(ValueError):
                RemoteZip()
            response.read.assert_not_called()
            response.status = 206
            response.headers = {'Content-Range': 'bytes 0-0/123'}
            response.read.return_value = b'x'
            remote = RemoteZip(budget=1)
            with self.assertRaises(ValueError):
                remote.read(1)
            self.assertEqual(request.call_count, 2)

    def test_horizon_boundaries(self):
        hits = [2100000]
        self.assertEqual(targets(hits, 3, 1).tolist(), [0., 1., 0.])
        self.assertEqual(targets(hits, 3, 2).tolist(), [1., 1., 0.])
