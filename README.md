# Undervisited Radar — Rank the Next Roblox Breakout

Entry for the make.fun bounty
`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`.

`main.ts` (Node 22, no dependencies) reads one snapshot JSON and writes the
ranked shortlist of eligible games (under 25,000 visits) most likely to pass
100,000 visits within the next 30 days.

## How it works

Two models fitted on the kit's 12 public practice snapshots, blended
0.3 / 0.7:

- a logistic model for P(game breaks out), from growth momentum (log-linear
  slope of daily visits), recent level, favorites ratio, session length,
  age, and launch velocity;
- a ridge model for log(visits gained in the next 30 days), turned into
  P(gain ≥ 100,000 − visits) with its residual spread.

The list length adapts to the week: about 80% of the expected breakout
count, all 10 in a viral week, and an empty list when the whole platform
is drifting down hard (a no-breakout week). Games older than 60 days are
never picked — none ever broke out in the practice snapshots.

## Local practice results (leave-one-case-out on the 12 practice snapshots)

- 12/12 cases score ≥ 0.2, 9/12 ≥ 0.4, 6/12 ≥ 0.6
- all 3 no-breakout weeks answered with an empty list (score 1.0)
- the brief's example scores 1.0 (`["g114"]`)

Run it on a snapshot:

```
node main.ts <snapshot.in> <answer.out>
```

With no arguments it reads the single `*.in` file under
`$MAKEFUN_INPUT_DIR` (`/input`) and writes `$MAKEFUN_OUTPUT_DIR/<id>.out`
(`/output`), as the grader runs it.
