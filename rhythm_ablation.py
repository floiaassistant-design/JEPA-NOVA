"""E12s: nested date-holdout rhythm ablation at shared alarm budgets."""
import json
import math
import platform
import resource
import tempfile
import time
import zipfile
from pathlib import Path
from urllib.error import URLError

import torch

from archive_horizons import targets
from close_hits import alarms
from gain_transfer import splits
from hits_archive import RemoteZip, digest
from transfer_samples import LIMIT, download
from phase_hits import covered, match
from rank_alerts import transform
from rhythm_hits import features, levels, predict
from symmetric_hits import read

MODELS = ('audio', 'age', 'rhythm')
RULES = ('raw', 'rank')
BUDGETS = (5, 10, 20)


def fetch_development(root, names, fetch=download):
    """Retry a timeout once per file, never substitute a recording."""
    remaining = LIMIT * len(names)
    retries = 0
    for name in names:
        if remaining <= 0:
            raise ValueError('media budget exhausted')
        url = ('https://andrewowens.com/vis/vis-data/'
               + Path(name).stem + '_denoised_thumb.mp4')
        limit = min(3 * LIMIT, remaining)
        print('download', name, flush=True)
        for attempt in range(2):
            try:
                raw = fetch(url, limit=limit)
                break
            except (TimeoutError, URLError) as exc:
                cause = exc.reason if isinstance(exc, URLError) else exc
                if attempt or not isinstance(cause, TimeoutError):
                    raise
                retries += 1
                print('timeout: one retry', name, flush=True)
        if len(raw) > limit:
            raise ValueError('media budget exceeded')
        (root/name).write_bytes(raw)
        remaining -= len(raw)
    return dict(media_bytes=LIMIT*len(names)-remaining, timeout_retries=retries)


def extract_verified_thumbs(archive, root, names, expected):
    """Extract only the exact development thumbnails, never new sessions."""
    remaining = LIMIT * len(names)
    members = {}
    for item in archive.infolist():
        members.setdefault(Path(item.filename).name, []).append(item)
    for name in names:
        wanted = Path(name).stem + '_denoised_thumb.mp4'
        matches = members.get(wanted, [])
        if len(matches) != 1:
            raise ValueError('missing or ambiguous development thumbnail: ' + wanted)
        item = matches[0]
        if item.file_size > min(3*LIMIT, remaining):
            raise ValueError('media budget exceeded')
        raw = archive.read(item)
        if digest(raw) != expected[name]['sha256']:
            raise ValueError('archive thumbnail differs from historical media: ' + name)
        (root/name).write_bytes(raw)
        remaining -= len(raw)
    return LIMIT*len(names)-remaining


def fetch_archive_development(root, names, expected):
    remote = RemoteZip(budget=100_000_000)
    if remote.size != read('reports/e12o.json')['size']:
        raise ValueError('archive size changed')
    with zipfile.ZipFile(remote) as archive:
        received = extract_verified_thumbs(archive, root, names, expected)
    return dict(source='official_256_zip_exact_thumbnails',
                media_bytes=received, archive_bytes=remote.used)


def measures(scores, hits, quiet, cut):
    fired = alarms([v >= cut for v in scores])
    tp = len(match(fired, hits))
    return dict(tp=tp, false=len(fired)-tp,
                quiet=sum(i in quiet for i in fired),
                silent=int(not fired))


def curve(valid, floor=None, budgets=BUDGETS):
    """One exact threshold sweep for all budgets; validation only."""
    size = sum(len(scores) for scores, _ in valid)
    if not size:
        raise ValueError('empty calibration')
    cuts = {v for scores, _ in valid for v in scores}
    if not all(math.isfinite(v) for v in cuts):
        raise ValueError('nonfinite scores')
    cuts.add(math.nextafter(max(cuts), math.inf))
    if floor is not None:
        cuts = {v for v in cuts if v >= floor} | {floor}
    best = {b: None for b in budgets}
    for cut in cuts:
        rows = [measures(s, h, (), cut) for s, h in valid]
        false = sum(row['false'] for row in rows)
        key = (sum(row['tp'] for row in rows), -false, cut)
        for b in budgets:
            if 600*false <= b*size and (best[b] is None or key > best[b]):
                best[b] = key
    return {str(b): dict(cut=v[2], tp=v[0], false=-v[1], windows=size)
            for b, v in best.items()}


def evaluate(data, hits, quiet, names):
    rows = {}
    for date, train, held in splits(names):
        inner_predictions = {key: {} for key in MODELS}
        for _, inner, valid in splits(train):
            for key in MODELS:
                inner_predictions[key].update(predict(data, inner, valid, key))
        fold = {}
        for key in MODELS:
            outer = predict(data, train, held, key)
            for rule in RULES:
                valid = [(transform(v.tolist(), rule), hits[k])
                         for k, v in inner_predictions[key].items()]
                cuts = curve(valid, floor=0. if rule == 'rank' else None)
                scores = {k: transform(v.tolist(), rule) for k, v in outer.items()}
                fold[key+'_'+rule] = {
                    b: dict(calibration=c, films={
                        k: measures(v, hits[k], quiet[k], c['cut'])
                        for k, v in scores.items()})
                    for b, c in cuts.items()}
        rows[date] = fold
    return rows


def summarize(rows, sources):
    result = {}
    n = sum(v['windows'] for v in sources.values())
    h = sum(v['hits'] for v in sources.values())
    q = sum(v['quiet'] for v in sources.values())
    for key in (m+'_'+r for m in MODELS for r in RULES):
        result[key] = {}
        for b in map(str, BUDGETS):
            films = {k: v for fold in rows.values()
                     for k, v in fold[key][b]['films'].items()}
            totals = {m: sum(v[m] for v in films.values())
                      for m in ('tp', 'false', 'quiet', 'silent')}
            result[key][b] = dict(**totals, recall=totals['tp']/h,
                                  false_per_min=600*totals['false']/n,
                                  quiet_per_min=600*totals['quiet']/q if q else None,
                                  quiet_fraction=totals['quiet']/totals['false']
                                  if totals['false'] else None)
    return result


def verify_reference(rows, reference):
    """The rhythm arms at 10 must reproduce E12q, film by film."""
    for date, fold in rows.items():
        for rule in RULES:
            arm = fold['rhythm_'+rule]['10']
            if arm['calibration']['cut'] != reference['folds'][date][rule]:
                raise ValueError('E12q calibration mismatch')
            for k, row in arm['films'].items():
                if any(row[m] != reference['rows'][k][rule][m]
                       for m in ('tp', 'false', 'quiet')):
                    raise ValueError('E12q film mismatch')


def run():
    import av
    torch.set_num_threads(1)
    old = read('reports/e12a.json')['sources']
    names = sorted(k for k in old if k[:10] <= '2015-09-24')
    annotations = {**read('e7k_times.json'), **read('e7m_times.json')}
    reference = read('reports/e12q.json')
    data, hits, quiet, sources = {}, {}, {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        collection = fetch_archive_development(root, names, old)
        start = time.process_time()
        for k in names:
            path = root/k
            sha = digest(path.read_bytes())
            if sha != old[k]['sha256']:
                raise ValueError('development media changed')
            rms = levels(path)
            n = min(old[k]['windows'], (len(rms)+3)//5-19)
            if n < 11:
                raise ValueError('short track')
            hits[k] = covered(annotations[k]['hit'], n)
            data[k] = features(rms, n), targets(hits[k], n, 2)
            events = [round(t*1000000) for t in annotations[k]['hit']]
            quiet[k] = {i for i in range(5, n-4) if not any(
                (i+15)*100000 <= h < (i+25)*100000 for h in events)}
            sources[k] = dict(windows=n, hits=len(hits[k]),
                              quiet=len(quiet[k]), sha256=sha)
            if sources[k] != reference['sources'][k]:
                raise ValueError('E12q support mismatch')
    prep = time.process_time()-start
    start = time.process_time()
    rows = evaluate(data, hits, quiet, names)
    verify_reference(rows, reference)
    summary = summarize(rows, sources)
    return dict(experiment='E12s', status='exploratory_development',
                models=dict(audio=11, age=12, rhythm=15),
                sources=sources, rows=rows, summary=summary, collection=collection,
                prep_cpu=prep, eval_cpu=time.process_time()-start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                python=platform.python_version(), torch=str(torch.__version__),
                av=av.__version__)


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
