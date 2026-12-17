import unittest

from hits_archive import choose, inventory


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
