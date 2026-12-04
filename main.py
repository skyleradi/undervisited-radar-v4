"""Undervisited Radar ranker for the make.fun bounty.

Reads snapshot JSON files from ``$MAKEFUN_INPUT_DIR`` (default ``/input``) and
writes ``<stem>.out`` files containing ``{"ranked": [id, ...]}`` into
``$MAKEFUN_OUTPUT_DIR`` (default ``/output``).  ``rank_snapshot(snapshot)`` is
importable and returns the ranked list of game ids for a single snapshot.
An empty list is returned when no games are eligible under the visit cap, and
also when the median slope over eligible games is at most GATE_MEDIAN.
"""

import glob
import json
import math
import os
import statistics

WEIGHTS = [1.8866, 0.9393, -1.2453, 1.7324, -0.1726, 0.2542, -0.0236,
           -0.2392, -1.6260, -0.6376, -0.0535, -0.0696, -0.3048]
BIAS = -4.7316
MEANS = [4.728567, 0.015617, 3.449771, 0.342078, 0.594351, 0.052476,
         0.345820, 0.283434, 4.713145, 0.143594, 11.929493, -0.451842, 0.422883]
STDS = [1.571487, 0.082140, 1.530105, 0.322910, 0.196006, 0.029843,
        0.958467, 0.795448, 1.546411, 0.350678, 4.028192, 0.970602, 0.123316]

VISIT_CAP = 25000
PROB_FLOOR = 0.825
GATE_MEDIAN = -0.009
VIRAL_MEDIAN = 0.010
MAX_PICKS = 10
MIN_PICKS = 2


def _ols(d):
    xs = []
    ys = []
    for i, value in enumerate(d):
        if value > 0:
            xs.append(float(i))
            ys.append(math.log(value))
    n = len(xs)
    if n < 4:
        return 0.0, 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return 0.0, 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    intercept = my - slope * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    if ss_tot == 0:
        r2 = 0.0
    else:
        ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
        r2 = 1.0 - ss_res / ss_tot
    return slope, r2


def _features(game):
    d = list(game.get("daily_visits", []))
    v = float(game.get("visits", 0))
    f = float(game.get("favorites", 0))

    slope, r2 = _ols(d)

    last3 = d[-3:] if len(d) >= 3 else d
    last3_mean = (sum(last3) / len(last3)) if last3 else 0.0
    prev3 = d[-9:-3] if len(d) >= 3 else d
    prev3_mean = (sum(prev3) / len(prev3)) if prev3 else 0.0
    days_with_traffic = sum(1 for x in d if x > 0)

    need = (100000.0 - v) / 30.0

    logl1 = math.log(1 + d[-1]) if d else 0.0

    r = math.log(1 + need / max(1.0, last3_mean))

    smooth = r2 * (1.0 if days_with_traffic >= 10 else 0.5)

    if len(d) >= 2:
        ups = sum(1 for i in range(1, len(d)) if d[i] >= d[i - 1]) / (len(d) - 1)
    else:
        ups = 0.0

    fav = f / max(1.0, v)

    max_ratio = 0.0
    for i in range(2, len(d)):
        window = d[max(0, i - 7):i]
        if window:
            med = statistics.median(window)
            if med > 0 and d[i] / med > 3:
                max_ratio = max(max_ratio, d[i] / med)
    logspike = math.log(1 + max_ratio)

    acc = math.log((last3_mean + 50) / (prev3_mean + 50))

    lvl = math.log(1 + last3_mean)

    fresh = 1.0 if 0 < days_with_traffic <= 5 else 0.0

    nz = float(days_with_traffic)

    rat = math.log((last3_mean + 50) / (v / 14 + 50))

    conc = max(d[-3:]) / (sum(d[-3:]) + 1) if d else 0.0

    return [logl1, slope, r, smooth, ups, fav, logspike,
            acc, lvl, fresh, nz, rat, conc]


def _probability(x):
    z = BIAS
    for w, xi, mean, std in zip(WEIGHTS, x, MEANS, STDS):
        z += w * (xi - mean) / std
    z = max(-35.0, min(35.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def rank_snapshot(snapshot):
    games = snapshot.get("games", [])
    eligible = [g for g in games if float(g.get("visits", 0)) < VISIT_CAP]
    if not eligible:
        return []

    slopes = [_ols(list(g.get("daily_visits", [])))[0] for g in eligible]
    if statistics.median(slopes) <= GATE_MEDIAN:
        return []

    scored = []
    for game in eligible:
        x = _features(game)
        scored.append((_probability(x), str(game.get("id")), game))
    scored.sort(key=lambda item: (-item[0], item[1]))

    ids = [item[1] for item in scored]

    if statistics.median(slopes) > VIRAL_MEDIAN:
        return ids[:MAX_PICKS]

    picks = [item[1] for item in scored if item[0] >= PROB_FLOOR][:MAX_PICKS]
    if len(picks) < MIN_PICKS:
        picks = ids[:MIN_PICKS]
    return picks


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)

    for path in sorted(glob.glob(os.path.join(in_dir, "*.in"))):
        stem = os.path.splitext(os.path.basename(path))[0]
        out_path = os.path.join(out_dir, stem + ".out")
        try:
            with open(path, "r") as fh:
                snapshot = json.load(fh)
            ranked = rank_snapshot(snapshot)
        except Exception:
            ranked = []
        try:
            with open(out_path, "w") as fh:
                json.dump({"ranked": ranked}, fh)
        except Exception:
            pass


if __name__ == "__main__":
    main()
