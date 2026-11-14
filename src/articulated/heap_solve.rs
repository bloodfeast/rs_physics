//! PROBE (RAGDOLL heap-solve cost probe, never on the default path): **one coupled solve
//! over every awake jointed island joined by contacts**, factored sparse.
//!
//! The rows are the block's rows (see [`super::block`]): three positional rows a joint,
//! two alignment rows a hinge, one one-sided normal row a pair contact -- now every pair
//! contact, between rigs as well as within one, so the loop that moved out to rig-rig
//! contacts under the per-rig block is inside the system. `A = J M^-1 J^T` is assembled
//! by the bodies the rows share, factored by a hand-written up-looking sparse Cholesky
//! (`L L^T`; the matrix is positive semi-definite and a pivot below `n eps max diag` is a
//! dependent row and is cut, exactly as the dense block cuts it, so no `L D L^T` is
//! needed), and the one-sided rows are answered by the dense block's active set: drop the
//! most negative push, refactor, until every contact row left pushes.
//!
//! Orderings, both hand-written, both on the quotient graph of row groups (rows that name
//! the same two bodies are indistinguishable and are ordered together):
//! - natural tree order: each rig's joints leaves-to-root, then the contact groups;
//! - minimum degree: exact minimum (row-weighted) degree on the group graph with
//!   bit-set adjacency, ties to the lowest group.
//!
//! Ordering and symbolic analysis run once a step (the row set is fixed for the step:
//! the live joints and this step's contacts); assembly and the numeric factor run once a
//! pass, and once more per active-set round.

use super::block::{entry, Row};

/// Which ordering a symbolic analysis used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Ordering {
    Natural,
    MinDegree,
}

/// The symbolic sizes of one ordering.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Symbolic {
    /// Entries of the lower triangle of `A`, diagonal included.
    pub nnz_a: usize,
    /// Entries of `L`, diagonal included.
    pub nnz_l: usize,
    /// Factor flops from the column counts, `sum cc^2`.
    pub flops: f64,
}

/// Buffers for the sparse factor, kept by the skeleton and reused every step.
#[derive(Clone, Debug, Default)]
pub(super) struct Sparse {
    /// Row groups: `group_start[g]..group_start[g+1]` into `group_rows`.
    pub group_rows: Vec<u32>,
    pub group_start: Vec<u32>,
    group_key: Vec<(u32, u32)>,
    group_sort: Vec<u32>,
    /// Bodies' groups, CSR.
    body_group_start: Vec<u32>,
    body_groups: Vec<u32>,
    /// Bodies' rows (permuted index), CSR.
    body_row_start: Vec<u32>,
    body_rows: Vec<u32>,
    cursor: Vec<u32>,
    /// Minimum degree work.
    adj: Vec<u64>,
    weight: Vec<u32>,
    degree: Vec<u64>,
    gone: Vec<bool>,
    nbrs: Vec<u32>,
    group_order: Vec<u32>,
    keys: Vec<u64>,
    /// `perm[new] = old`, `iperm[old] = new`.
    pub perm: Vec<u32>,
    pub iperm: Vec<u32>,
    /// Upper triangle of the permuted `A` by columns: column `k` holds rows `i <= k`,
    /// diagonal last.
    ap: Vec<u32>,
    ai: Vec<u32>,
    pub ax: Vec<f64>,
    /// Elimination tree and the factor's column pointers.
    parent: Vec<u32>,
    lp: Vec<u32>,
    li: Vec<u32>,
    lx: Vec<f64>,
    lc: Vec<u32>,
    /// Work.
    mark: Vec<u32>,
    stamp: u32,
    stack: Vec<u32>,
    reach: Vec<u32>,
    x: Vec<f64>,
    pub dropped: Vec<bool>,
    pub active: Vec<bool>,
    pub rhs: Vec<f64>,
    n: usize,
}

const NONE: u32 = u32::MAX;

impl Sparse {
    /// Group the rows by the unordered pair of bodies they name, in first-row order.
    fn group(&mut self, rows: &[Row]) {
        let n = rows.len();
        self.group_key.clear();
        self.group_key.extend(rows.iter().map(|r| (r.a.min(r.b), r.a.max(r.b))));
        self.group_sort.clear();
        self.group_sort.extend(0..n as u32);
        let key = &self.group_key;
        self.group_sort.sort_unstable_by_key(|&i| (key[i as usize], i));
        // Groups in the order of their first row, so the natural order is the emission order.
        self.group_rows.clear();
        self.group_start.clear();
        // first row of each run, then sort runs by it
        self.cursor.clear();
        let mut s = 0;
        while s < n {
            let mut e = s + 1;
            while e < n && key[self.group_sort[e] as usize] == key[self.group_sort[s] as usize] {
                e += 1;
            }
            self.cursor.push(s as u32);
            s = e;
        }
        self.cursor.push(n as u32);
        let runs = self.cursor.len() - 1;
        // order runs by first row index (rows in a run are ascending)
        self.nbrs.clear();
        self.nbrs.extend(0..runs as u32);
        let (sort, cursor) = (&self.group_sort, &self.cursor);
        self.nbrs.sort_unstable_by_key(|&r| sort[cursor[r as usize] as usize]);
        self.group_start.push(0);
        for &r in self.nbrs.iter() {
            let (a, b) = (cursor[r as usize] as usize, cursor[r as usize + 1] as usize);
            self.group_rows.extend_from_slice(&sort[a..b]);
            self.group_start.push(self.group_rows.len() as u32);
        }
    }

    fn groups(&self) -> usize {
        self.group_start.len() - 1
    }

    /// Body -> groups that name it (bodies that move only).
    fn body_groups(&mut self, rows: &[Row], bodies: usize, moves: &[bool]) {
        let ng = self.groups();
        self.body_group_start.clear();
        self.body_group_start.resize(bodies + 1, 0);
        for g in 0..ng {
            let r = &rows[self.group_rows[self.group_start[g] as usize] as usize];
            for b in [r.a, r.b] {
                if moves[b as usize] {
                    self.body_group_start[b as usize + 1] += 1;
                }
            }
        }
        for b in 0..bodies {
            self.body_group_start[b + 1] += self.body_group_start[b];
        }
        self.body_groups.clear();
        self.body_groups.resize(self.body_group_start[bodies] as usize, 0);
        self.cursor.clear();
        self.cursor.extend_from_slice(&self.body_group_start[..bodies]);
        for g in 0..ng {
            let r = &rows[self.group_rows[self.group_start[g] as usize] as usize];
            for b in [r.a, r.b] {
                if moves[b as usize] {
                    let c = &mut self.cursor[b as usize];
                    self.body_groups[*c as usize] = g as u32;
                    *c += 1;
                }
            }
        }
    }

    /// Natural tree order: groups listed by the `rank` of their first row ascending (ties
    /// by group index).
    fn order_natural(&mut self, rank: &impl Fn(usize) -> u64) {
        let ng = self.groups();
        self.keys.clear();
        for g in 0..ng {
            let first = self.group_rows[self.group_start[g] as usize] as usize;
            self.keys.push(rank(first));
        }
        self.group_order.clear();
        self.group_order.extend(0..ng as u32);
        let keys = &self.keys;
        self.group_order.sort_unstable_by_key(|&g| (keys[g as usize], g));
    }

    /// Exact minimum degree on the group graph, degrees weighted by rows.
    fn order_min_degree(&mut self) {
        let ng = self.groups();
        let words = ng.div_ceil(64).max(1);
        self.adj.clear();
        self.adj.resize(ng * words, 0);
        self.weight.clear();
        self.weight.extend((0..ng).map(|g| self.group_start[g + 1] - self.group_start[g]));
        let bodies = self.body_group_start.len() - 1;
        for b in 0..bodies {
            let list = &self.body_groups[self.body_group_start[b] as usize..self.body_group_start[b + 1] as usize];
            for &g in list {
                for &h in list {
                    if g != h {
                        self.adj[g as usize * words + h as usize / 64] |= 1 << (h % 64);
                    }
                }
            }
        }
        self.gone.clear();
        self.gone.resize(ng, false);
        self.degree.clear();
        for g in 0..ng {
            let d = self.weighted(g, words);
            self.degree.push(d);
        }
        self.group_order.clear();
        for _ in 0..ng {
            let mut best = usize::MAX;
            let mut best_d = u64::MAX;
            for g in 0..ng {
                if !self.gone[g] && self.degree[g] < best_d {
                    best_d = self.degree[g];
                    best = g;
                }
            }
            let v = best;
            self.gone[v] = true;
            self.group_order.push(v as u32);
            self.nbrs.clear();
            for w in 0..words {
                let mut word = self.adj[v * words + w];
                while word != 0 {
                    let bit = word.trailing_zeros() as usize;
                    word &= word - 1;
                    self.nbrs.push((w * 64 + bit) as u32);
                }
            }
            for k in 0..self.nbrs.len() {
                let u = self.nbrs[k] as usize;
                for w in 0..words {
                    let from = self.adj[v * words + w];
                    self.adj[u * words + w] |= from;
                }
                self.adj[u * words + u / 64] &= !(1 << (u % 64));
                self.adj[u * words + v / 64] &= !(1 << (v % 64));
            }
            for k in 0..self.nbrs.len() {
                let u = self.nbrs[k] as usize;
                self.degree[u] = self.weighted(u, words);
            }
        }
    }

    fn weighted(&self, g: usize, words: usize) -> u64 {
        let mut d = 0u64;
        for w in 0..words {
            let mut word = self.adj[g * words + w];
            while word != 0 {
                let bit = word.trailing_zeros() as usize;
                word &= word - 1;
                d += self.weight[w * 64 + bit] as u64;
            }
        }
        d
    }

    /// Expand the group order into the row permutation, build the pattern of the permuted
    /// `A`, its elimination tree and the factor's column counts.
    fn symbolic(&mut self, rows: &[Row], bodies: usize, moves: &[bool]) -> Symbolic {
        let n = rows.len();
        self.n = n;
        self.perm.clear();
        for &g in self.group_order.iter() {
            let (a, b) = (self.group_start[g as usize] as usize, self.group_start[g as usize + 1] as usize);
            self.perm.extend_from_slice(&self.group_rows[a..b]);
        }
        self.iperm.clear();
        self.iperm.resize(n, 0);
        for (new, &old) in self.perm.iter().enumerate() {
            self.iperm[old as usize] = new as u32;
        }
        // Body -> permuted rows.
        self.body_row_start.clear();
        self.body_row_start.resize(bodies + 1, 0);
        for r in rows.iter() {
            for b in [r.a, r.b] {
                if moves[b as usize] {
                    self.body_row_start[b as usize + 1] += 1;
                }
            }
        }
        for b in 0..bodies {
            self.body_row_start[b + 1] += self.body_row_start[b];
        }
        self.body_rows.clear();
        self.body_rows.resize(self.body_row_start[bodies] as usize, 0);
        self.cursor.clear();
        self.cursor.extend_from_slice(&self.body_row_start[..bodies]);
        for k in 0..n {
            let r = &rows[self.perm[k] as usize];
            for b in [r.a, r.b] {
                if moves[b as usize] {
                    let c = &mut self.cursor[b as usize];
                    self.body_rows[*c as usize] = k as u32;
                    *c += 1;
                }
            }
        }
        // Pattern: column k, rows i <= k sharing a moving body, ascending, diagonal last.
        self.mark.clear();
        self.mark.resize(n, NONE);
        self.ap.clear();
        self.ai.clear();
        self.ap.push(0);
        for k in 0..n {
            let r = &rows[self.perm[k] as usize];
            let start = self.ai.len();
            for b in [r.a, r.b] {
                if !moves[b as usize] {
                    continue;
                }
                for &i in &self.body_rows[self.body_row_start[b as usize] as usize..self.body_row_start[b as usize + 1] as usize] {
                    if i < k as u32 && self.mark[i as usize] != k as u32 {
                        self.mark[i as usize] = k as u32;
                        self.ai.push(i);
                    }
                }
            }
            self.ai[start..].sort_unstable();
            self.ai.push(k as u32);
            self.ap.push(self.ai.len() as u32);
        }
        self.ax.clear();
        self.ax.resize(self.ai.len(), 0.0);
        // Elimination tree (CSparse cs_etree, upper triangle by columns).
        self.parent.clear();
        self.parent.resize(n, NONE);
        self.stack.clear();
        self.stack.resize(n, NONE); // ancestor
        for k in 0..n {
            for p in self.ap[k] as usize..self.ap[k + 1] as usize {
                let mut i = self.ai[p];
                while i != NONE && (i as usize) < k {
                    let next = self.stack[i as usize];
                    self.stack[i as usize] = k as u32;
                    if next == NONE {
                        self.parent[i as usize] = k as u32;
                    }
                    i = next;
                }
            }
        }
        // Column counts by row subtrees.
        self.lc.clear();
        self.lc.resize(n, 1);
        self.mark.iter_mut().for_each(|m| *m = NONE);
        self.stamp = 0;
        self.reach.clear();
        self.reach.resize(n, 0);
        self.stack.clear();
        self.stack.resize(n, 0);
        for k in 0..n {
            let top = self.ereach(k);
            for t in top..n {
                let i = self.reach[t] as usize;
                self.lc[i] += 1;
            }
        }
        self.lp.clear();
        self.lp.push(0);
        let mut flops = 0.0;
        for k in 0..n {
            let c = self.lc[k];
            flops += (c as f64) * (c as f64);
            let last = *self.lp.last().unwrap();
            self.lp.push(last + c);
        }
        let nnz_l = self.lp[n] as usize;
        self.li.clear();
        self.li.resize(nnz_l, 0);
        self.lx.clear();
        self.lx.resize(nnz_l, 0.0);
        self.x.clear();
        self.x.resize(n, 0.0);
        self.dropped.clear();
        self.dropped.resize(n, false);
        Symbolic { nnz_a: self.ai.len(), nnz_l, flops }
    }

    /// The pattern of row `k` of `L` (columns `< k`) in topological order, into
    /// `reach[top..n]`. Returns `top`.
    fn ereach(&mut self, k: usize) -> usize {
        let n = self.n;
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == NONE {
            self.mark.iter_mut().for_each(|m| *m = NONE);
            self.stamp = 0;
        }
        let stamp = self.stamp;
        let mut top = n;
        self.mark[k] = stamp;
        for p in self.ap[k] as usize..self.ap[k + 1] as usize {
            let mut i = self.ai[p] as usize;
            if i >= k {
                continue;
            }
            let mut len = 0;
            while self.mark[i] != stamp {
                self.stack[len] = i as u32;
                len += 1;
                self.mark[i] = stamp;
                i = self.parent[i] as usize;
            }
            while len > 0 {
                len -= 1;
                top -= 1;
                self.reach[top] = self.stack[len];
            }
        }
        top
    }

    /// Fill the numeric values of the permuted `A` from the rows. Returns the largest
    /// diagonal among the active rows.
    fn assemble(&mut self, rows: &[Row]) -> f64 {
        let mut largest: f64 = 0.0;
        for k in 0..self.n {
            let rk = &rows[self.perm[k] as usize];
            for p in self.ap[k] as usize..self.ap[k + 1] as usize {
                let i = self.ai[p] as usize;
                self.ax[p] = entry(&rows[self.perm[i] as usize], rk);
            }
            // Over every row, as the dense block takes it.
            largest = largest.max(self.ax[self.ap[k + 1] as usize - 1]);
        }
        largest
    }

    /// Up-looking numeric Cholesky of the permuted `A` over the active rows; an inactive
    /// row or a pivot at or under `tiny` is dropped (its row and column of `L` zero, unit
    /// diagonal).
    ///
    /// Rows before `from` are kept as they are: row `k` of an up-looking factor reads only
    /// rows before it, so a refactor after the active set drops a row starts at that row
    /// and computes exactly what a whole refactor would.
    fn factor(&mut self, tiny: f64, from: usize) {
        let n = self.n;
        for i in 0..n {
            if i >= from {
                self.lc[i] = self.lp[i];
            } else {
                // Column i keeps its diagonal and its entries in rows before `from`.
                let mut c = self.lc[i] as usize;
                while c > self.lp[i] as usize + 1 && self.li[c - 1] as usize >= from {
                    c -= 1;
                }
                self.lc[i] = c as u32;
            }
        }
        for k in from..n {
            let top = self.ereach(k);
            let live = self.active[self.perm[k] as usize];
            let mut d = 0.0;
            if live {
                for p in self.ap[k] as usize..self.ap[k + 1] as usize {
                    self.x[self.ai[p] as usize] = self.ax[p];
                }
                d = self.x[k];
                self.x[k] = 0.0;
            }
            for t in top..n {
                let i = self.reach[t] as usize;
                let lki = if live && !self.dropped[i] { self.x[i] / self.lx[self.lp[i] as usize] } else { 0.0 };
                self.x[i] = 0.0;
                if lki != 0.0 {
                    for p in self.lp[i] as usize + 1..self.lc[i] as usize {
                        self.x[self.li[p] as usize] -= self.lx[p] * lki;
                    }
                    d -= lki * lki;
                }
                let p = self.lc[i] as usize;
                self.li[p] = k as u32;
                self.lx[p] = lki;
                self.lc[i] += 1;
            }
            let drop = !live || d <= tiny;
            if drop && live {
                for t in top..n {
                    let i = self.reach[t] as usize;
                    self.lx[self.lc[i] as usize - 1] = 0.0;
                }
            }
            self.dropped[k] = drop;
            let p = self.lc[k] as usize;
            self.li[p] = k as u32;
            self.lx[p] = if drop { 1.0 } else { d.sqrt() };
            self.lc[k] += 1;
        }
    }

    /// Solve `L L^T y = rhs` in permuted order, in place; dropped rows answer zero.
    fn substitute(&self, y: &mut [f64]) {
        let n = self.n;
        for j in 0..n {
            if self.dropped[j] {
                y[j] = 0.0;
                continue;
            }
            y[j] /= self.lx[self.lp[j] as usize];
            let yj = y[j];
            for p in self.lp[j] as usize + 1..self.lc[j] as usize {
                y[self.li[p] as usize] -= self.lx[p] * yj;
            }
        }
        for j in (0..n).rev() {
            if self.dropped[j] {
                y[j] = 0.0;
                continue;
            }
            let mut s = y[j];
            for p in self.lp[j] as usize + 1..self.lc[j] as usize {
                s -= self.lx[p] * y[self.li[p] as usize];
            }
            y[j] = s / self.lx[self.lp[j] as usize];
        }
    }
}

/// What one solve did, for the probe's tables.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct SolveStats {
    pub rounds: u32,
    pub assemble_s: f64,
    pub factor_s: f64,
    pub solve_s: f64,
}

/// What one step's symbolic analysis did.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct StepSymbolic {
    pub chosen: Symbolic,
    pub other: Option<Symbolic>,
    pub groups: usize,
}

/// The probe's whole solver state.
#[derive(Clone, Debug, Default)]
pub(super) struct Heap {
    pub sparse: Sparse,
}

impl Heap {
    /// Order and analyse once a step. `rank` gives each group's natural-order key (from its
    /// first row); `moves` says which bodies have any inverse mass.
    pub fn analyse(
        &mut self,
        rows: &[Row],
        bodies: usize,
        moves: &[bool],
        ordering: Ordering,
        both: bool,
        rank: impl Fn(usize) -> u64,
    ) -> StepSymbolic {
        let s = &mut self.sparse;
        s.group(rows);
        s.body_groups(rows, bodies, moves);
        let ng = s.groups();
        let mut other = None;
        let first = |s: &mut Sparse, o: Ordering| {
            match o {
                Ordering::Natural => s.order_natural(&rank),
                Ordering::MinDegree => s.order_min_degree(),
            }
            s.symbolic(rows, bodies, moves)
        };
        if both {
            let o = if ordering == Ordering::Natural { Ordering::MinDegree } else { Ordering::Natural };
            other = Some(first(s, o));
        }
        let chosen = first(s, ordering);
        StepSymbolic { chosen, other, groups: ng }
    }

    /// Solve with the active set; `lambda_*` indexed by original row.
    #[allow(clippy::too_many_arguments)]
    pub fn solve(
        &mut self,
        rows: &[Row],
        total: &[f64],
        moving: &[f64],
        free: &[f64],
        lambda_moving: &mut Vec<f64>,
        lambda_free: &mut Vec<f64>,
        timed: bool,
    ) -> SolveStats {
        let mut stats = SolveStats::default();
        let n = rows.len();
        lambda_moving.clear();
        lambda_moving.resize(n, 0.0);
        lambda_free.clear();
        lambda_free.resize(n, 0.0);
        if n == 0 {
            return stats;
        }
        let clock = |on: bool| if on { Some(std::time::Instant::now()) } else { None };
        let lap = |t: Option<std::time::Instant>| t.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
        let s = &mut self.sparse;
        s.active.clear();
        s.active.extend((0..n).map(|i| !rows[i].unilateral || total[i] > 0.0));
        let t = clock(timed);
        let largest = s.assemble(rows);
        stats.assemble_s += lap(t);
        if largest <= 0.0 {
            return stats;
        }
        let tiny = largest * f64::EPSILON * n as f64;
        s.rhs.clear();
        s.rhs.resize(n, 0.0);
        let mut from = 0;
        for _ in 0..=n {
            stats.rounds += 1;
            let t = clock(timed);
            s.factor(tiny, from);
            stats.factor_s += lap(t);
            let t = clock(timed);
            for k in 0..n {
                s.rhs[k] = total[s.perm[k] as usize];
            }
            let mut rhs = std::mem::take(&mut s.rhs);
            s.substitute(&mut rhs);
            s.rhs = rhs;
            stats.solve_s += lap(t);
            let mut worst = None;
            let mut worst_value = 0.0;
            for k in 0..n {
                let i = s.perm[k] as usize;
                if !s.dropped[k] && rows[i].unilateral && s.rhs[k] < worst_value {
                    worst_value = s.rhs[k];
                    worst = Some(i);
                }
            }
            match worst {
                Some(i) => {
                    s.active[i] = false;
                    from = s.iperm[i] as usize;
                }
                None => break,
            }
        }
        let t = clock(timed);
        for (source, into) in [(moving, &mut *lambda_moving), (free, &mut *lambda_free)] {
            for k in 0..n {
                s.rhs[k] = source[s.perm[k] as usize];
            }
            let mut rhs = std::mem::take(&mut s.rhs);
            s.substitute(&mut rhs);
            s.rhs = rhs;
            for k in 0..n {
                into[s.perm[k] as usize] = s.rhs[k];
            }
        }
        stats.solve_s += lap(t);
        stats
    }

    /// The answer to `total` under the final factor, by original row (the dense check).
    pub fn answer_total(&mut self, total: &[f64], out: &mut Vec<f64>) {
        let s = &mut self.sparse;
        let n = s.n;
        out.clear();
        out.resize(n, 0.0);
        for k in 0..n {
            s.rhs[k] = total[s.perm[k] as usize];
        }
        let mut rhs = std::mem::take(&mut s.rhs);
        s.substitute(&mut rhs);
        s.rhs = rhs;
        for k in 0..n {
            out[s.perm[k] as usize] = s.rhs[k];
        }
    }

    /// Final active mask by original row, with the pivot-cut rows also off.
    pub fn final_mask(&self, out: &mut Vec<bool>) {
        let s = &self.sparse;
        out.clear();
        out.resize(s.n, false);
        for k in 0..s.n {
            out[s.perm[k] as usize] = !s.dropped[k];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn linear(a: u32, b: u32, u: (f64, f64, f64), unilateral: bool) -> Row {
        let neg = (-u.0, -u.1, -u.2);
        Row {
            a,
            b,
            lin_a: u,
            ang_a: (0.0, 0.0, 0.0),
            lin_b: neg,
            ang_b: (0.0, 0.0, 0.0),
            dx_a: u,
            dw_a: (0.0, 0.0, 0.0),
            dx_b: neg,
            dw_b: (0.0, 0.0, 0.0),
            unilateral,
        }
    }

    /// The sparse solve, either ordering, matches the dense block's answer on a chain with
    /// a contact closing a loop and a contact that would pull.
    #[test]
    fn the_sparse_solve_matches_the_dense_block() {
        let x = (1.0, 0.0, 0.0);
        let y = (0.0, 1.0, 0.0);
        let z = (0.0, 0.0, 1.0);
        let rows = vec![
            linear(0, 1, x, false),
            linear(0, 1, y, false),
            linear(1, 2, x, false),
            linear(1, 2, z, false),
            linear(2, 3, y, false),
            linear(3, 0, (0.6, 0.8, 0.0), true),
            linear(2, 0, z, true),
            linear(4, 3, x, true),
        ];
        let total = [0.01, -0.02, 0.004, 0.0, 0.003, 0.002, -0.001, 0.005];
        let moving = [0.01, -0.02, 0.004, 0.0, 0.003, 0.001, -0.001, 0.002];
        let free: Vec<f64> = total.iter().zip(moving.iter()).map(|(t, m)| t - m).collect();
        let mut scratch = super::super::block::Scratch::default();
        let (mut dm, mut df) = (Vec::new(), Vec::new());
        super::super::block::solve(&rows, &total, &moving, &free, &mut scratch, &mut dm, &mut df);
        for ordering in [Ordering::Natural, Ordering::MinDegree] {
            let mut heap = Heap::default();
            let moves = [true; 5];
            heap.analyse(&rows, 5, &moves, ordering, true, |r| r as u64);
            let (mut sm, mut sf) = (Vec::new(), Vec::new());
            heap.solve(&rows, &total, &moving, &free, &mut sm, &mut sf, false);
            for i in 0..rows.len() {
                assert!((sm[i] - dm[i]).abs() < 1e-12, "{ordering:?} moving row {i}: {} vs {}", sm[i], dm[i]);
                assert!((sf[i] - df[i]).abs() < 1e-12, "{ordering:?} free row {i}");
            }
        }
    }
}
