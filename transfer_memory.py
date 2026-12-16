"""E6g. Unseen films with and without the visual cut detector."""
from continual import run
from memory_rates import rates
from memory_stream import evaluate

SOUND = ("R6llTwEh07w.mp4", "SOX5yA1l24A.mp4", "WUzgd7C1pWA.mp4", "nasa_13013.mp4")
FILMS = SOUND + ("basketball.mp4",)


def transfer(model, videos, seed, lag):
    return {key: evaluate(model, videos, seed, lag, rates, FILMS, enabled)
            for key, enabled in (("detector", True), ("disabled", False))}


if __name__ == "__main__":
    run(transfer, range(525, 530), FILMS)
