"""Create an artificial fixture. No stored records or study parameters are read."""

import csv
from pathlib import Path
import random


def generate(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    rng = random.Random(83211)

    def write(name, header, rows):
        with (out / (name + ".csv")).open("x", encoding="utf8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header.split())
            w.writerows(rows)

    def sample(prefix):
        for i in range(80):
            for j in range(4):
                y = int(i % 2 == 0 and j == 0)
                a = round(rng.gauss(1.2 * y + 0.7 * (i % 2), 1), 2)
                b = round(rng.gauss(0.85 * y - 0.35 * (i % 2), 1), 2)
                yield [
                    f"{prefix}{i:03}{j}",
                    f"{prefix}{i:03}",
                    f"{prefix}c{i // 2:02}",
                    y,
                    a,
                    b,
                ]

    write(
        "training",
        "group label score_a score_b",
        [[g, y, a, b] for _, g, _, y, a, b in sample("p")],
    )
    test = list(sample("t"))
    write(
        "target",
        "record group score_a score_b",
        [[i, g, a, b] for i, g, _, _, a, b in test],
    )
    write("labels", "record label", [[i, y] for i, _, _, y, _, _ in reversed(test)])
    write(
        "joint",
        "group cluster label score_a score_b score_c",
        [[g, c, y, a, b, round(rng.gauss(0.5 * y, 1), 2)] for _, g, c, y, a, b in test],
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    generate(p.parse_args().directory)
