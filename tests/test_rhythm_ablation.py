import unittest
import tempfile
import zipfile
import hashlib
from pathlib import Path
from urllib.error import URLError
from unittest.mock import Mock

from phase_hits import calibrate
from rank_alerts import transform
from rhythm_ablation import curve, measures, summarize, fetch_development, extract_verified_thumbs


class RhythmAblationTest(unittest.TestCase):
    def test_budget_and_reference(self):
        rows = [([float(i % 17) for i in range(120)], [2500000, 7100000]),
                ([float(i % 9) for i in range(90)], [2800000])]
        for rule in ('raw', 'rank'):
            valid = [(transform(s, rule), h) for s, h in rows]
            floor = 0. if rule == 'rank' else None
            cuts = curve(valid, floor=floor)
            ref = calibrate(valid, floor=floor)
            for key in ('cut', 'tp', 'false', 'windows'):
                self.assertEqual(cuts['10'][key], ref[key])
            for budget in (5, 10, 20):
                row = cuts[str(budget)]
                self.assertLessEqual(600*row['false'], budget*row['windows'])
            self.assertLessEqual(cuts['5']['tp'], cuts['20']['tp'])

    def test_flat_rank_and_quiet(self):
        scores = transform([0.]*60, 'rank')
        cut = curve([(scores, [])], floor=0.)['10']['cut']
        self.assertEqual(measures(scores, [], set(range(60)), cut),
                         dict(tp=0, false=0, quiet=0, silent=1))
        self.assertEqual(measures([1.]*12, [2000000], {5, 10}, 1.),
                         dict(tp=1, false=2, quiet=2, silent=0))

    def test_rank_is_causal_for_all_arms(self):
        for scores in (list(range(30)), [i % 7 for i in range(30)]):
            self.assertEqual(transform(scores, 'rank'),
                             transform(scores+[10000], 'rank')[:-1])

    def test_bounded_timeout_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fetch = Mock(side_effect=[URLError(TimeoutError()), b'abc', b'def'])
            result = fetch_development(root, ['a.mp4', 'b.mp4'], fetch)
            self.assertEqual(fetch.call_count, 3)
            self.assertEqual(result, dict(media_bytes=6, timeout_retries=1))
            self.assertEqual((root/'a.mp4').read_bytes(), b'abc')
            failed = Mock(side_effect=TimeoutError())
            with self.assertRaises(TimeoutError):
                fetch_development(root, ['c.mp4'], failed)
            self.assertEqual(failed.call_count, 2)
            self.assertFalse((root/'c.mp4').exists())
            other = Mock(side_effect=URLError('not a timeout'))
            with self.assertRaises(URLError):
                fetch_development(root, ['d.mp4'], other)
            self.assertEqual(other.call_count, 1)

    def test_archive_uses_exact_verified_thumbnail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/'archive.zip'
            with zipfile.ZipFile(path, 'w') as archive:
                archive.writestr('folder/a_denoised_thumb.mp4', b'exact')
                archive.writestr('folder/a_denoised.mp4', b'different')
                archive.writestr('folder/b_denoised_thumb.mp4', b'not selected')
            expected = {'a.mp4': {'sha256': hashlib.sha256(b'exact').hexdigest()}}
            with zipfile.ZipFile(path) as archive:
                self.assertEqual(extract_verified_thumbs(archive, root, ['a.mp4'], expected), 5)
                self.assertEqual((root/'a.mp4').read_bytes(), b'exact')
                self.assertFalse((root/'b.mp4').exists())
                (root/'a.mp4').unlink()
                expected['a.mp4']['sha256'] = 'bad'
                with self.assertRaisesRegex(ValueError, 'differs'):
                    extract_verified_thumbs(archive, root, ['a.mp4'], expected)
                self.assertFalse((root/'a.mp4').exists())
                with self.assertRaisesRegex(ValueError, 'missing'):
                    extract_verified_thumbs(archive, root, ['c.mp4'], expected)
