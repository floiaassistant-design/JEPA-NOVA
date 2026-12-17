import unittest

import torch

from video_probe import prepare


class ProbeTest(unittest.TestCase):
    def test_order_and_shape(self):
        frames = torch.arange(8, dtype=torch.uint8)[:, None, None, None].expand(8, 4, 6, 3)
        x = prepare(frames)
        self.assertEqual(tuple(x.shape), (1, 3, 8, 384, 384))
        self.assertTrue((x[0, 0, :, 0, 0].diff() > 0).all())
        with self.assertRaises(ValueError):
            prepare(frames[:7])

    def test_pilot_selection(self):
        import json
        from pathlib import Path
        films = json.loads(Path('reports/e12a.json').read_text())['sources']
        pairs = json.loads(Path('reports/e12d_pairs.json').read_text())
        self.assertEqual(set(films), set(pairs))
        for exp in ('e7k', 'e7m'):
            for name, labels in json.loads(Path(exp+'_times.json').read_text()).items():
                hits = [round(h*1000000) for h in labels['hit']]
                ticks = range(20, 20+films[name]['windows'])
                pos = [t for t in ticks if any(t*100000 <= h < (t+2)*100000 for h in hits)]
                self.assertEqual(len(pos), films[name]['positives'])
                p = pos[len(pos)//2]
                neg = [t for t in ticks if abs(t-p) >= 10 and
                       not any((t-3)*100000 <= h < (t+5)*100000 for h in hits)]
                n = min(neg, key=lambda t: (abs(t-p), t))
                self.assertEqual(pairs[name], dict(positive=p, negative=n))
