"""E7d: annotated NASA cut, diagnostic only."""
from functools import partial

from continual import run
from sound_rates import evaluate, prepare


if __name__ == "__main__":
    run(partial(evaluate, manual=True), range(540, 545), ("nasa_13013.mp4",), prepare)
