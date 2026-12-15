"""E2i: exact direction ceilings for uniform synthetic command sets."""
from collections import Counter, defaultdict
import json
import math
import platform
import time

from crossed import POSITIONS, corpus, crossed_phrases
from language import DIRECTIONS, TEST, UNKNOWN
from stability import UNSEEN


def twins(templates):
    """Swap verbs, keeping direction tokens and their positions fixed."""
    for take, link, skip in templates:
        for i, a in enumerate(DIRECTIONS):
            b = DIRECTIONS[i ^ 1]
            yield f"{take} {a} {link} {skip} {b}", i
            yield f"{skip} {a} {link} {take} {b}", i ^ 1


def distractors(cue, extra=False, double=False):
    for pos in POSITIONS:
        for label, group in enumerate(crossed_phrases(TEST, cue, pos, extra)):
            for sentence in group:
                yield sentence.replace("maintenant", "dès maintenant") if double else sentence, label


def datasets():
    yield "known_verbs", twins(TEST)
    yield "new_verbs", twins(UNKNOWN)
    yield "known_cue", distractors("malgré le grand panneau")
    for cue in UNSEEN:
        yield f"gap_{len(cue.split())}", distractors(cue)
    yield "extra", distractors(UNSEEN[-1], True)
    yield "double", distractors(UNSEEN[-1], True, True)


def windows(seq):
    padded = (0,) * 5 + seq
    return tuple(padded[i:i + 6] for i in range(len(seq)))


def signatures(sentence, vocab):
    words = tuple(sentence.split())
    ids = tuple(vocab.get(w, 0) for w in words)
    local = windows(ids)
    yield "distinct", words
    yield "single", ids
    yield "compact", tuple(x for i, x in enumerate(ids) if x or not i or ids[i-1])
    yield "two", tuple(x for i, x in enumerate(ids) if x or i < 2 or ids[i-1] or ids[i-2])
    yield "remove", tuple(x for x in ids if x)
    yield "local", tuple(sorted(local))
    yield "shared", tuple(sorted(local + windows(ids[::-1])))


def summarize(groups):
    n = sum(sum(c.values()) for c in groups.values())
    best = sum(max(c.values()) for c in groups.values())
    bits = sum(count * math.log2(sum(c.values()) / count)
               for c in groups.values() for count in c.values()) / n
    return dict(signatures=len(groups), ambiguous=sum(len(c) > 1 for c in groups.values()),
                ceiling=best / n, lost_bits=bits)


def audit(samples, vocab):
    buckets = defaultdict(lambda: defaultdict(Counter))
    labels = Counter()
    for sentence, label in samples:
        labels[label] += 1
        for name, key in signatures(sentence, vocab):
            buckets[name][key][label] += 1
    if len(labels) != 4 or len(set(labels.values())) != 1:
        raise ValueError("Expected balanced directions")
    return dict(n=sum(labels.values()), results={k: summarize(v) for k, v in buckets.items()})


if __name__ == "__main__":
    start = time.process_time()
    words = sorted({w for group in corpus() for s in group for w in s.split()})
    vocab = {w: i + 1 for i, w in enumerate(words)}
    report = dict(python=platform.python_version(), parameters=0, vocabulary=words,
                  datasets={name: audit(samples, vocab) for name, samples in datasets()})
    report["cpu"] = time.process_time() - start
    print(json.dumps(report, indent=2, allow_nan=False))
