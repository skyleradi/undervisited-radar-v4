# Undervisited Radar

A ranker for make.fun's "Undervisited Radar" bounty. Given a snapshot of games,
it predicts which undervisited games are about to break out and returns a short,
ranked list of game ids.

A game is **eligible** only if its lifetime `visits` is below `25000`.

## How a pick is scored

A correct pick at rank `i` (0-based, so rank 0 is the head) gains
`1 / log2(i + 1)`. The total gain is divided by the ideal gain of
`max(len(picks), min(len(truth), 10))` ranks. This means precision near the head
matters most, and a short list beats a long one when breakouts are rare.

## How the ranker works

For each eligible game, 13 features are computed from `daily_visits` (`d`),
`visits` (`v`), and `favorites` (`f`):

1. `logl1` — log of the latest day's visits
2. `slope` — OLS slope of `ln(d[i])` over day index (days with `d[i] > 0`)
3. `r` — log of `1 + need / max(1, last3_mean)`, `need = (100000 - v) / 30`
4. `smooth` — OLS `r^2`, halved unless there are at least 10 traffic days
5. `ups` — fraction of consecutive day pairs that did not decline
6. `fav` — favorites per visit
7. `logspike` — log of the largest spike above a trailing 7-day median
8. `acc` — acceleration of the last 3 days versus the prior 3 days
9. `lvl` — log of the last 3-day mean
10. `fresh` — 1 if there are 1–5 traffic days, else 0
11. `nz` — number of traffic days
12. `rat` — last 3-day mean versus the lifetime daily average
13. `conc` — concentration of visits in the last 3 days

Features are standardized with fixed means and standard deviations, combined
with fixed weights plus a bias, and passed through a logistic function to give a
probability. The pick policy then:

- returns `[]` if there are no eligible games;
- returns `[]` if the median eligible slope is at most `GATE_MEDIAN` (`-0.009`);
- sorts by descending probability, breaking ties by id;
- if the median slope is above `VIRAL_MEDIAN` (`0.010`), returns the first
  `MAX_PICKS` (10) ids;
- otherwise returns ids with probability at least `PROB_FLOOR` (`0.825`), at
  most `MAX_PICKS`, padding to `MIN_PICKS` (2) if needed.

## How to run

Process every `*.in` file in an input directory and write `<stem>.out` files:

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Both directories default to `/input` and `/output`. Each output file contains
`{"ranked": [id, ...]}`.

To score a single snapshot in Python:

```python
import json
from main import rank_snapshot

snapshot = json.load(open("p01.in"))
print(rank_snapshot(snapshot))
```

Python 3, standard library only.
