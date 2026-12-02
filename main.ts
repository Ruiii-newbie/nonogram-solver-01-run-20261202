// Nonogram solver: exact DP line propagation, selective probing, and
// depth-first search that branches over a whole line's consistent placements
// (the most constrained line first). Deterministic: fixed iteration order,
// work-based budgets only (no clock, no randomness, no environment reads
// beyond the input/output dirs the harness provides).
//
// Why probing: on the drawn puzzles a line on its own is barely constrained
// (a 60-70 side line with many small blocks has thousands of placements and
// their intersection is nearly empty), so propagation to a fixed point
// settles almost nothing and plain backtracking wanders. Probing is what
// cracks them: trying one cell both ways, propagating each trial, and
// keeping what both trials agree on (or the surviving trial when one
// contradicts) settles cells propagation alone cannot. Probing runs in full
// passes over every unknown cell, repeated while a pass moves anything,
// because a single trial's cascade is what does the work; it is bounded
// per search node by work, so a puzzle probing cannot settle does not burn
// its whole share in one node. Trial intersections are read off the trials'
// fixed-cell lists, never a full-grid scan.
//
// Line propagation itself is exact: a forward/backward DP over the clue
// blocks decides, for every cell, whether some consistent placement fills
// it and whether some consistent placement leaves it empty. A cell forced
// one way in every placement is fixed; a line with no placement at all is
// a contradiction. Propagation runs queue-driven (only lines a change
// touched are re-solved) until a fixed point. Trials start from just the
// trial cell's row and column, since the grid they start from is already
// at a fixed point.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work is counted in line solves (one solveLine call = one unit), the same
// unit the kit's own solver counts, never the clock. The global work cap
// bounds the whole set's wall time; each puzzle gets a fair share of what
// is left (its share grows when earlier puzzles spent little), so one hard
// puzzle cannot starve the rest. Node caps bound the search tree per puzzle.
const GLOBAL_WORK_CAP = 500000;
const PER_PUZZLE_NODE_CAP = 5000;
// Per-puzzle work caps by size (area = width x height). The small and
// medium tiers are the ones this solver can actually crack (the medium
// tier's practice puzzles need up to ~80k work), so they get a generous
// cap; the big tier resists probing (a full probe pass settles ~nothing
// on the practice 60-70 puzzles) and would otherwise burn the whole wall
// budget for nothing, so it gets a small cap: enough to catch an easy
// draw, cheap to abandon. The global cap is the backstop, and the fair
// share below keeps a puzzle from taking more than its portion of it.
const WORK_CAP_SMALL = 5000;
const WORK_CAP_MEDIUM = 120000;
const WORK_CAP_BIG = 40000;
// A line with more consistent placements than this is not branched on as a
// whole; the search tries a more constrained line, or a single cell.
const PLACE_CAP = 512;
// Probing bounds: passes per search node, work a probe may spend at one
// node, and line solves one trial may spend (a trial that spends this much
// without settling is inconclusive, not a contradiction).
const PROBE_PASSES_PER_NODE = 10;
const PROBE_WORK_PER_NODE = 120000;
const TRIAL_WORK_CAP = 5000;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

interface Budget {
  nodes: number;
  work: number;
  nodeLimit: number;
  workLimit: number;
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

class Solver {
  readonly W: number;
  readonly H: number;
  readonly rows: number[][];
  readonly cols: number[][];
  readonly maxK: number;
  readonly maxN: number;
  // Scratch, reused across every line solve so propagation allocates nothing.
  private fwd: Uint8Array;
  private bwd: Uint8Array;
  private fp: Int32Array;
  private ep: Int32Array;
  private fillMark: Int32Array;
  private line: Int8Array;
  private changed: Int32Array;
  // Scratch for placement enumeration (branching only, never propagation).
  private place: Int8Array;
  private placements: Int8Array;
  private suffix: Int32Array;
  // Queue state for propagation.
  private queue: Int32Array;
  private rowDirty: Uint8Array;
  private colDirty: Uint8Array;
  // Cells the last propagate call fixed (each once), for trial bookkeeping.
  private fixedList: Int32Array;
  private fixedCount: number;
  // Trial scratch, reused across every trial so probing allocates nothing:
  // two grids (one per trial of a pair), their fixed-cell lists, and the
  // dirty-line flags a trial starts from.
  private trialGrids: Int8Array[];
  private trialFixed: Int32Array[];
  private trialDr: Uint8Array;
  private trialDc: Uint8Array;

  constructor(p: Puzzle) {
    this.W = p.width;
    this.H = p.height;
    this.rows = p.rows;
    this.cols = p.cols;
    this.maxK = Math.max(1, ...p.rows.map((c) => c.length), ...p.cols.map((c) => c.length));
    this.maxN = Math.max(p.width, p.height);
    const cells = (this.maxK + 1) * (this.maxN + 1);
    this.fwd = new Uint8Array(cells);
    this.bwd = new Uint8Array(cells);
    this.fp = new Int32Array(this.maxN + 1);
    this.ep = new Int32Array(this.maxN + 1);
    this.fillMark = new Int32Array(this.maxN + 1);
    this.line = new Int8Array(this.maxN);
    this.changed = new Int32Array(this.maxN);
    this.place = new Int8Array(this.maxN);
    this.placements = new Int8Array(PLACE_CAP * this.maxN);
    this.suffix = new Int32Array(this.maxK + 1);
    // Queue capacity: the initial W+H lines plus one enqueue per cell fixed
    // (each cell is fixed at most once per propagate call). A too-small
    // queue silently drops writes on a typed array and then reads back
    // `undefined` past its end, so this bound must be exact, not tight.
    this.queue = new Int32Array(this.W * this.H + this.W + this.H + 16);
    this.rowDirty = new Uint8Array(this.H);
    this.colDirty = new Uint8Array(this.W);
    this.fixedList = new Int32Array(this.W * this.H);
    this.fixedCount = 0;
    this.trialGrids = [new Int8Array(this.W * this.H), new Int8Array(this.W * this.H)];
    this.trialFixed = [new Int32Array(this.W * this.H), new Int32Array(this.W * this.H)];
    this.trialDr = new Uint8Array(this.H);
    this.trialDc = new Uint8Array(this.W);
  }

  // Solve one line in place: `line` holds -1/0/1 per cell, `blocks` its clue.
  // Returns -1 on contradiction, else the number of cells fixed by this call
  // (their positions are written into `changedOut`, their new values into
  // `line`). Cells already known are checked for consistency too.
  private solveLine(line: Int8Array, n: number, blocks: number[], changedOut: Int32Array): number {
    const k = blocks.length;
    const W1 = n + 1;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const fp = this.fp;
    const ep = this.ep;
    fp[0] = 0;
    ep[0] = 0;
    for (let i = 0; i < n; i++) {
      fp[i + 1] = fp[i] + (line[i] === 1 ? 1 : 0);
      ep[i + 1] = ep[i] + (line[i] === 0 ? 1 : 0);
    }
    // Forward DP: fwd[i][j] = first i blocks fit in the first j cells.
    fwd[0] = 1;
    for (let i = 1; i <= k; i++) fwd[i * W1] = 0;
    for (let j = 1; j <= n; j++) fwd[j] = fwd[j - 1] && line[j - 1] !== 1 ? 1 : 0;
    for (let i = 1; i <= k; i++) {
      const len = blocks[i - 1]!;
      const base = i * W1;
      const prev = (i - 1) * W1;
      for (let j = 1; j <= n; j++) {
        let v = fwd[base + j - 1] && line[j - 1] !== 1 ? 1 : 0;
        if (!v && j >= len && ep[j] - ep[j - len] === 0) {
          const s = j - len;
          if (s === 0) v = i === 1 ? 1 : 0;
          else v = fwd[prev + s - 1] && line[s - 1] !== 1 ? 1 : 0;
        }
        fwd[base + j] = v;
      }
    }
    // Backward DP: bwd[i][j] = blocks i..k-1 fit in cells j..n-1.
    bwd[k * W1 + n] = 1;
    for (let i = 0; i < k; i++) bwd[i * W1 + n] = 0;
    for (let j = n - 1; j >= 0; j--) bwd[k * W1 + j] = line[j] !== 1 && bwd[k * W1 + j + 1] ? 1 : 0;
    for (let i = k - 1; i >= 0; i--) {
      const len = blocks[i]!;
      const base = i * W1;
      const next = (i + 1) * W1;
      for (let j = n - 1; j >= 0; j--) {
        let v = line[j] !== 1 && bwd[base + j + 1] ? 1 : 0;
        if (!v && j + len <= n && ep[j + len] - ep[j] === 0) {
          const e = j + len;
          if (e === n) v = i === k - 1 ? 1 : 0;
          else v = bwd[next + e + 1] && line[e] !== 1 ? 1 : 0;
        }
        bwd[base + j] = v;
      }
    }
    if (!fwd[k * W1 + n]) return -1;
    // canFill[p]: some consistent placement covers p with block i at [s, s+len).
    // fillMark is a difference array over the covered ranges: one pass over
    // placements, then a prefix sum, instead of marking every covered cell.
    const fillMark = this.fillMark;
    fillMark.fill(0, 0, n + 1);
    for (let i = 0; i < k; i++) {
      const len = blocks[i]!;
      for (let s = 0; s + len <= n; s++) {
        if (ep[s + len] - ep[s] !== 0) continue;
        let before: boolean;
        if (s === 0) before = i === 0;
        else if (i === 0) before = fp[s] === 0;
        else before = fwd[i * W1 + s - 1] === 1 && line[s - 1] !== 1;
        if (!before) continue;
        const e = s + len;
        let after: boolean;
        if (e === n) after = i === k - 1;
        else if (i === k - 1) after = fp[n] - fp[e] === 0;
        else after = bwd[(i + 1) * W1 + e + 1] === 1 && line[e] !== 1;
        if (!after) continue;
        fillMark[s]++;
        fillMark[e]--;
      }
    }
    // A cell can be empty when some split of the blocks leaves it uncovered.
    let nChanged = 0;
    let run = 0;
    for (let p = 0; p < n; p++) {
      run += fillMark[p];
      const canFill = run > 0;
      let canEmpty = 0;
      if (line[p] !== 1) {
        for (let i = 0; i <= k; i++) {
          if (fwd[i * W1 + p] === 1 && bwd[i * W1 + p + 1] === 1) {
            canEmpty = 1;
            break;
          }
        }
      }
      const v = line[p]!;
      if (v === 1) {
        if (!canFill) return -1;
      } else if (v === 0) {
        if (!canEmpty) return -1;
      } else {
        if (!canFill && !canEmpty) return -1;
        if (!canFill) {
          line[p] = 0;
          changedOut[nChanged++] = p;
        } else if (!canEmpty) {
          line[p] = 1;
          changedOut[nChanged++] = p;
        }
      }
    }
    return nChanged;
  }

  // Enumerate the consistent placements of `blocks` on `line` (length n,
  // -1/0/1), storing each as n cells of 0/1 in `placements`, in deterministic
  // generation order. Returns the count, or PLACE_CAP + 1 when there are
  // more than PLACE_CAP (the stored ones are then incomplete and unused).
  // A placement must cover every known-filled cell with a block, put no
  // block on a known-empty cell, and keep one empty cell between blocks.
  private enumerateLine(line: Int8Array, n: number, blocks: number[]): number {
    const k = blocks.length;
    const fp = this.fp;
    const ep = this.ep;
    fp[0] = 0;
    ep[0] = 0;
    for (let i = 0; i < n; i++) {
      fp[i + 1] = fp[i] + (line[i] === 1 ? 1 : 0);
      ep[i + 1] = ep[i] + (line[i] === 0 ? 1 : 0);
    }
    // suffix[i] = cells the blocks i..k-1 need at minimum (blocks + gaps).
    const suffix = this.suffix;
    suffix[k] = 0;
    for (let i = k - 1; i >= 0; i--) suffix[i] = blocks[i]! + (i + 1 < k ? 1 + suffix[i + 1]! : 0);
    const place = this.place;
    const store = this.placements;
    place.fill(0, 0, n);
    let count = 0;
    const rec = (i: number, pos: number): boolean => {
      if (count > PLACE_CAP) return false;
      if (i === k) {
        // Tail cells [pos, n) must hold no known-filled cell. pos can be
        // n+1 when the last block ends exactly at n; then the tail is empty.
        if (pos <= n && fp[n] - fp[pos] !== 0) return true; // filled cell left uncovered
        if (count < PLACE_CAP) store.set(place.subarray(0, n), count * n);
        count++;
        return count <= PLACE_CAP;
      }
      const len = blocks[i]!;
      const lastStart = n - suffix[i]!;
      for (let s = pos; s <= lastStart; s++) {
        // Gap [pos, s) must hold no known-filled cell; a filled cell there
        // can be covered by no later block either, so stop, not just skip.
        if (fp[s] - fp[pos] !== 0) break;
        if (ep[s + len] - ep[s] !== 0) continue; // block on a known-empty cell
        // The cell right after the block is a forced-empty separator (unless
        // the block ends the line); it must not be known-filled.
        if (s + len < n && line[s + len] === 1) continue;
        for (let p = s; p < s + len; p++) place[p] = 1;
        const ok = rec(i + 1, s + len + 1);
        for (let p = s; p < s + len; p++) place[p] = 0;
        if (!ok) return false;
      }
      return true;
    };
    rec(0, 0);
    return count;
  }

  // Copy row y / column x of `grid` into the scratch line buffer.
  private readRow(grid: Int8Array, y: number): void {
    this.line.set(grid.subarray(y * this.W, y * this.W + this.W));
  }
  private readCol(grid: Int8Array, x: number): void {
    for (let y = 0; y < this.H; y++) this.line[y] = grid[y * this.W + x]!;
  }

  // Propagate `grid` to a fixed point. `initRows`/`initCols` give the lines
  // to start from (1 = dirty); null means all lines. Only lines a change
  // touches are re-solved, so a single guess costs a cascade, not a sweep.
  // Returns 1 settled, 0 contradiction, -1 work budget out. Every line
  // solve spends one unit of budget.work; the grid is left partially
  // propagated when the budget runs out, but every deduction in it is sound.
  propagate(grid: Int8Array, budget: Budget, initRows: Uint8Array | null, initCols: Uint8Array | null): number {
    const q = this.queue;
    const rowDirty = this.rowDirty;
    const colDirty = this.colDirty;
    const fixedList = this.fixedList;
    this.fixedCount = 0;
    rowDirty.fill(0);
    colDirty.fill(0);
    let qh = 0;
    let qt = 0;
    for (let y = 0; y < this.H; y++) {
      if (initRows === null || initRows[y] === 1) {
        q[qt++] = y;
        rowDirty[y] = 1;
      }
    }
    for (let x = 0; x < this.W; x++) {
      if (initCols === null || initCols[x] === 1) {
        q[qt++] = this.H + x;
        colDirty[x] = 1;
      }
    }
    while (qh < qt) {
      const item = q[qh++]!;
      if (budget.work >= budget.workLimit) return -1;
      if (item < this.H) {
        const y = item;
        rowDirty[y] = 0;
        this.readRow(grid, y);
        budget.work++;
        const nChanged = this.solveLine(this.line, this.W, this.rows[y]!, this.changed);
        if (nChanged < 0) return 0;
        for (let t = 0; t < nChanged; t++) {
          const x = this.changed[t]!;
          grid[y * this.W + x] = this.line[x]!;
          fixedList[this.fixedCount++] = y * this.W + x;
          if (!colDirty[x]) {
            colDirty[x] = 1;
            q[qt++] = this.H + x;
          }
        }
      } else {
        const x = item - this.H;
        colDirty[x] = 0;
        this.readCol(grid, x);
        budget.work++;
        const nChanged = this.solveLine(this.line, this.H, this.cols[x]!, this.changed);
        if (nChanged < 0) return 0;
        for (let t = 0; t < nChanged; t++) {
          const y = this.changed[t]!;
          grid[y * this.W + x] = this.line[y]!;
          fixedList[this.fixedCount++] = y * this.W + x;
          if (!rowDirty[y]) {
            rowDirty[y] = 1;
            q[qt++] = y;
          }
        }
      }
    }
    return 1;
  }

  private isComplete(grid: Int8Array): boolean {
    for (let i = 0; i < grid.length; i++) if (grid[i] === -1) return false;
    return true;
  }

  // The unknown cells of the line (row or column) with the fewest unknown
  // cells left, in line order. Fixed scan order keeps it deterministic.
  private mostConstrainedLine(grid: Int8Array): { isRow: boolean; idx: number; cells: number[] } | null {
    let best: { isRow: boolean; idx: number; cells: number[] } | null = null;
    let bestUnknown = Infinity;
    for (let y = 0; y < this.H; y++) {
      const cells: number[] = [];
      for (let x = 0; x < this.W; x++) if (grid[y * this.W + x] === -1) cells.push(y * this.W + x);
      if (cells.length > 0 && cells.length < bestUnknown) {
        bestUnknown = cells.length;
        best = { isRow: true, idx: y, cells };
      }
    }
    for (let x = 0; x < this.W; x++) {
      const cells: number[] = [];
      for (let y = 0; y < this.H; y++) if (grid[y * this.W + x] === -1) cells.push(y * this.W + x);
      if (cells.length > 0 && cells.length < bestUnknown) {
        bestUnknown = cells.length;
        best = { isRow: false, idx: x, cells };
      }
    }
    return best;
  }

  private countUnknown(grid: Int8Array): number {
    let u = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === -1) u++;
    return u;
  }

  // One trial: the trial grid (a reused scratch buffer, slot 0 or 1) is
  // filled with `grid`, `cell` is set to `value`, and it is propagated
  // from just that cell's row and column. `unknownBefore` is the unknown
  // count of `grid`. Returns the status (1 solved, 0 contradiction,
  // 2 stuck, -1 work budget out: inconclusive, the scratch grid is partial
  // and must not be used) and the unknown count after the trial. The
  // trial's fixed cells are left in `trialFixed[slot]` (first `fixed`
  // entries) for the caller to read before the next trial reuses the slot.
  // A trial that spends its own cap without settling is inconclusive; one
  // that spends the global budget is too, and the caller then gives the
  // puzzle up.
  private trial(
    grid: Int8Array,
    cell: number,
    value: number,
    budget: Budget,
    unknownBefore: number,
    cap: number,
    slot: number,
  ): { status: number; unknownAfter: number; fixed: number } {
    const g = this.trialGrids[slot]!;
    g.set(grid);
    g[cell] = value;
    const dr = this.trialDr;
    const dc = this.trialDc;
    dr.fill(0);
    dc.fill(0);
    dr[(cell / this.W) | 0] = 1;
    dc[cell % this.W] = 1;
    const savedLimit = budget.workLimit;
    budget.workLimit = Math.min(savedLimit, budget.work + TRIAL_WORK_CAP, cap);
    const r = this.propagate(g, budget, dr, dc);
    budget.workLimit = savedLimit;
    if (r === -1) return { status: -1, unknownAfter: unknownBefore, fixed: 0 };
    if (r === 0) return { status: 0, unknownAfter: unknownBefore, fixed: 0 };
    const fixed = this.fixedCount;
    this.trialFixed[slot]!.set(this.fixedList.subarray(0, fixed));
    return { status: unknownBefore - 1 - fixed === 0 ? 1 : 2, unknownAfter: unknownBefore - 1 - fixed, fixed };
  }

  // Full probing on `grid` (already propagated to a fixed point).
  // Returns 1 solved, 0 contradiction, -1 work budget out, 2 stuck.
  // Each pass tries every unknown cell, in grid order, both ways: a value
  // that contradicts is ruled out and the whole surviving trial is
  // adopted; what both trials agree on is adopted (read off the trials'
  // fixed lists, never a full-grid scan); then the grid is propagated
  // again and the next pass starts. Passes repeat while a pass moves
  // anything, bounded by PROBE_PASSES_PER_NODE and by the work this node
  // may spend on probing, so a puzzle probing cannot settle does not
  // burn its whole share in one node.
  private probe(grid: Int8Array, budget: Budget): number {
    const probeCap = Math.min(budget.workLimit, budget.work + PROBE_WORK_PER_NODE);
    let unknown = this.countUnknown(grid);
    for (let pass = 0; pass < PROBE_PASSES_PER_NODE; pass++) {
      let moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (budget.work >= probeCap) return 2;
        if (grid[cell] !== -1) continue;
        const a = this.trial(grid, cell, 1, budget, unknown, probeCap, 0);
        if (a.status === 1) {
          grid.set(this.trialGrids[0]!);
          return 1;
        }
        const b = this.trial(grid, cell, 0, budget, unknown, probeCap, 1);
        if (b.status === 1) {
          grid.set(this.trialGrids[1]!);
          return 1;
        }
        if (a.status === -1 || b.status === -1) {
          if (budget.work >= budget.workLimit) return -1;
          continue; // this trial was inconclusive; try the next cell
        }
        if (a.status === 0 && b.status === 0) return 0;
        if (a.status === 0) {
          grid.set(this.trialGrids[1]!); // filled contradicts: empty, with all it settles
          unknown = b.unknownAfter;
          moved = true;
          continue;
        }
        if (b.status === 0) {
          grid.set(this.trialGrids[0]!);
          unknown = a.unknownAfter;
          moved = true;
          continue;
        }
        // Both stuck: keep what both trials agree on.
        const gridA = this.trialGrids[0]!;
        const gridB = this.trialGrids[1]!;
        const fixedA = this.trialFixed[0]!;
        let inter = 0;
        for (let t = 0; t < a.fixed; t++) {
          const i = fixedA[t]!;
          if (grid[i] === -1 && gridB[i] === gridA[i]) {
            grid[i] = gridA[i];
            inter++;
          }
        }
        if (inter > 0) {
          moved = true;
          unknown -= inter;
          // The adopted cells' other lines have not been propagated yet;
          // settle the grid before the next trial reads it.
          const pr = this.propagate(grid, budget, null, null);
          if (pr === 0) return 0;
          if (pr === -1) return -1;
          unknown -= this.fixedCount;
          if (unknown === 0) return 1;
        }
      }
      if (!moved) return 2;
    }
    return 2;
  }

  // The unknown cell of the line (row or column) with the fewest unknown
  // cells left. Fixed scan order keeps the choice deterministic.
  private branchCell(grid: Int8Array): number {
    const line = this.mostConstrainedLine(grid);
    if (line === null) return -1;
    return line.cells[0]!;
  }

  // DFS with propagation and probing after every guess. `budget` counts
  // nodes and work; when either runs out the search gives up and the caller
  // keeps the partial grid. Returns 1 solved, 0 exhausted (no solution
  // under this branch), -1 budget out.
  private search(grid: Int8Array, budget: Budget): number {
    budget.nodes++;
    if (budget.nodes > budget.nodeLimit || budget.work >= budget.workLimit) return -1;
    const pr = this.propagate(grid, budget, null, null);
    if (pr === 0) return 0;
    if (pr === -1) return -1;
    if (this.isComplete(grid)) return 1;
    const pb = this.probe(grid, budget);
    if (pb === 0) return 0;
    if (pb === -1) return -1;
    if (pb === 1) return 1;
    // Branching line: the line with the fewest unknown cells, breaking ties
    // by rows first, then lowest index. Try the first few such lines and
    // branch on the first whose consistent placements fit in PLACE_CAP.
    const candidates: { unknown: number; isRow: boolean; idx: number }[] = [];
    for (let y = 0; y < this.H; y++) {
      let u = 0;
      for (let x = 0; x < this.W; x++) if (grid[y * this.W + x] === -1) u++;
      if (u > 0) candidates.push({ unknown: u, isRow: true, idx: y });
    }
    for (let x = 0; x < this.W; x++) {
      let u = 0;
      for (let y = 0; y < this.H; y++) if (grid[y * this.W + x] === -1) u++;
      if (u > 0) candidates.push({ unknown: u, isRow: false, idx: x });
    }
    candidates.sort((a, b) => a.unknown - b.unknown || (a.isRow === b.isRow ? a.idx - b.idx : a.isRow ? -1 : 1));
    for (let c = 0; c < Math.min(6, candidates.length); c++) {
      const cand = candidates[c]!;
      if (cand.isRow) this.readRow(grid, cand.idx);
      else this.readCol(grid, cand.idx);
      const n = cand.isRow ? this.W : this.H;
      const blocks = cand.isRow ? this.rows[cand.idx]! : this.cols[cand.idx]!;
      const count = this.enumerateLine(this.line, n, blocks);
      if (count < 2 || count > PLACE_CAP) continue;
      // Copy the placements out: the recursive search reuses the scratch
      // buffer for its own enumerations, so the loop must not read it back.
      const branchPlacements = this.placements.slice(0, count * n);
      for (let t = 0; t < count; t++) {
        const next = grid.slice();
        if (cand.isRow) {
          for (let x = 0; x < this.W; x++) next[cand.idx * this.W + x] = branchPlacements[t * n + x]!;
        } else {
          for (let y = 0; y < this.H; y++) next[y * this.W + cand.idx] = branchPlacements[t * n + y]!;
        }
        const r = this.search(next, budget);
        if (r === 1) {
          grid.set(next);
          return 1;
        }
        if (r === -1) return -1;
      }
      return 0;
    }
    // Fallback: no line had an enumerable placement count, so branch on a
    // single cell of the most constrained line, filled first (the drawn
    // grids are dense, about half the cells filled).
    const cell = this.branchCell(grid);
    if (cell < 0) return 0;
    for (let v = 1; v >= 0; v--) {
      const next = grid.slice();
      next[cell] = v;
      const r = this.search(next, budget);
      if (r === 1) {
        grid.set(next);
        return 1;
      }
      if (r === -1) return -1;
    }
    return 0;
  }

  solve(budget: Budget): Int8Array {
    const grid = new Int8Array(this.W * this.H).fill(-1);
    this.search(grid, budget);
    // On budget-out or failure the partial grid stands: unknown cells are
    // written empty by the caller, which keeps the answer in valid format.
    return grid;
  }
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let s = '';
    for (let x = 0; x < p.width; x++) s += grid[y * p.width + x] === 1 ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

const ids = readdirSync(INPUT).sort();
const budget: Budget = { nodes: 0, work: 0, nodeLimit: PER_PUZZLE_NODE_CAP, workLimit: GLOBAL_WORK_CAP };
for (let k = 0; k < ids.length; k++) {
  const id = ids[k]!;
  const p = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  const solver = new Solver(p);
  // Fair share of the remaining work for the puzzles still to come,
  // capped by size (see WORK_CAP_*): a puzzle gets the smaller of its
  // size cap and its share of what is left. (perPuzzle.work starts at 0,
  // so the limit is the share itself, not an absolute count: an absolute
  // limit here would hand every puzzle the whole remaining budget and
  // blow the global cap.)
  const remaining = ids.length - k;
  const area = p.width * p.height;
  const sizeCap = area <= 1000 ? WORK_CAP_SMALL : area <= 2500 ? WORK_CAP_MEDIUM : WORK_CAP_BIG;
  const perPuzzle: Budget = {
    nodes: 0,
    work: 0,
    nodeLimit: PER_PUZZLE_NODE_CAP,
    workLimit: Math.max(0, Math.min(sizeCap, Math.floor((GLOBAL_WORK_CAP - budget.work) / remaining))),
  };
  const grid = solver.solve(perPuzzle);
  budget.nodes += perPuzzle.nodes;
  budget.work += perPuzzle.work;
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), gridText(p, grid));
}
