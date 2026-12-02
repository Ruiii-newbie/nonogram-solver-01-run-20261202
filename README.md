# nonogram-solver-01-run-20261202

Entry for make.fun's "Build the best nonogram solver, 2 December 2026"
(`nonogram-solver-01-run-20261202`, $150, 50 paid places). One program,
`main.ts` (Node 22, no dependencies), answers all 10 instances of a set
in one run: it reads `/input/<id>/puzzle.txt` and writes
`/output/<id>/solution.txt` (`#` filled, `.` empty).

## How it solves

- **Exact line propagation.** A forward/backward DP over a line's clue
  blocks decides, for every cell, whether some consistent placement fills
  it and whether some consistent placement leaves it empty. A cell forced
  one way in every placement is fixed; a line with no placement is a
  contradiction. Propagation is queue-driven: only lines a change touches
  are re-solved.
- **Full probing.** Each pass tries every unknown cell both ways,
  propagating each trial from just that cell's row and column. A value
  that contradicts is ruled out and the whole surviving trial is adopted;
  what both trials agree on is adopted (read off the trials' fixed-cell
  lists). Passes repeat while a pass moves anything. Probing is what
  cracks the 40-50-side puzzles, where a line alone is barely constrained.
- **Search.** After propagation and probing, the search branches over a
  whole line's consistent placements (most constrained line first), with
  single-cell branching as a fallback.

## Determinism and budget

No clock, no randomness, no environment reads beyond the input/output
dirs. Work is counted in line solves, never wall time: a global work cap
bounds the whole set, each puzzle gets a fair share of what is left,
capped by size (small 5k, medium 120k, big 40k), so a puzzle probing
cannot settle fails fast instead of eating the 60-second wall budget.
Two runs on the same set write byte-identical outputs.

## Practice score

600,000 / 1,000,000 on the kit's practice set (i001-i006 solved, each
1,000 points; i007-i010 answered in valid format but unsolved — the
60-70-side tier resists probing: a full probe pass settles ~nothing
there). House baseline line-guess 1.0.0 scores 200,000 on the same set.
Two practice runs took ~19 s each, byte-identical.
