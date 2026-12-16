"""E6d: frozen six-way retrieval."""
from functools import partial

from continual import run
from recall_video import evaluate


if __name__ == "__main__":
    run(partial(evaluate, all_films=True), range(510, 515))
