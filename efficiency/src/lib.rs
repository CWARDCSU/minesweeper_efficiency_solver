// Rust port of PTTACGfans/Minesweeper-ZiNi-Calculator (MIT)
// https://github.com/PTTACGfans/Minesweeper-ZiNi-Calculator/

use pyo3::prelude::*;
use rand::RngExt;
use rayon::prelude::*;
use std::cmp;

// neighbor lists built once up front so the hot loops don't allocate.
// cell i's neighbors are idx[start[i]..start[i + 1]], in the
// same order the old `arround` gave them (x outer, y inner)
#[derive(Debug, Clone)]
struct Neighbors {
    start: Vec<usize>,
    idx: Vec<usize>,
}

impl Neighbors {
    fn new(width: usize, height: usize, r: usize) -> Self {
        let mut start = Vec::with_capacity(width * height + 1);
        let mut idx = Vec::with_capacity(width * height * (2 * r + 1) * (2 * r + 1));
        for x in 0..width {
            for y in 0..height {
                start.push(idx.len());
                for i in x.saturating_sub(r)..=cmp::min(width - 1, x + r) {
                    for j in y.saturating_sub(r)..=cmp::min(height - 1, y + r) {
                        idx.push(i * height + j);
                    }
                }
            }
        }
        start.push(idx.len());
        Neighbors { start, idx }
    }

    #[inline(always)]
    fn range(&self, i: usize) -> std::ops::Range<usize> {
        self.start[i]..self.start[i + 1]
    }

    #[inline(always)]
    fn of(&self, i: usize) -> &[usize] {
        &self.idx[self.range(i)]
    }
}

#[derive(Debug, Clone)]
pub struct Board {
    width: usize,
    height: usize,
    #[allow(dead_code)]
    mines: i8, // too small for expert boards, but fine for now
    cells: Vec<Cell>,
    coords: Vec<(usize, usize)>,
    near: Neighbors, // 3x3
    wide: Neighbors, // 5x5
    revealed_safe: usize,
    safe_count: usize,
    bv_left: usize, // 3BV units not yet cleared in the current pass
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Cell {
    is_mine: bool,
    is_revealed: bool,
    is_flagged: bool,
    adjacent_mines: u8,
}

#[derive(Debug, Clone, PartialEq)]
struct Zini {
    bbbv: usize,
    opening_count: usize,
    groups: Vec<usize>,
    /// For each opening group id, every cell that opening reveals.
    opening_cells: Vec<Vec<usize>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ClickKind {
    Left,  // JS click 1
    Flag,  // JS click 2
    Chord, // JS click 3
}

#[allow(dead_code)] // the click path isn't exposed yet
#[derive(Debug, Clone, Copy)]
struct Click {
    x: usize,
    y: usize,
    kind: ClickKind,
}

#[derive(Debug, Clone)]
struct ZiniResult {
    zini: usize,
    path: Vec<Click>,
}

// tiny stack-only set of opening ids. score_cell adds up to 9 and
// look_ahead up to 9 more, so 18 is always enough
#[derive(Clone, Copy)]
struct Seen {
    buf: [usize; 18],
    len: usize,
}

impl Seen {
    fn new() -> Self {
        Seen {
            buf: [0; 18],
            len: 0,
        }
    }

    #[inline(always)]
    fn contains(&self, v: usize) -> bool {
        self.buf[..self.len].contains(&v)
    }

    #[inline(always)]
    fn push(&mut self, v: usize) {
        self.buf[self.len] = v;
        self.len += 1;
    }
}

/// Port of the JS `seedrandom` library (ARC4), so results match the website.
struct Rng {
    s: [u8; 256],
    i: u8,
    j: u8,
}

impl Rng {
    fn new(seed: &str) -> Self {
        // mixkey
        let mut key: Vec<u32> = Vec::new();
        let mut smear: u32 = 0;
        for (j, c) in seed.bytes().enumerate() {
            let idx = j & 255;
            if key.len() <= idx {
                key.push(0);
            }
            smear ^= key[idx] * 19;
            key[idx] = (smear + c as u32) & 255;
        }
        if key.is_empty() {
            key.push(0);
        }

        // ARC4 key schedule
        let mut s = [0u8; 256];
        for (k, v) in s.iter_mut().enumerate() {
            *v = k as u8;
        }
        let mut j: usize = 0;
        for i in 0..256 {
            let t = s[i];
            j = (j + key[i % key.len()] as usize + t as usize) & 255;
            s[i] = s[j];
            s[j] = t;
        }

        let mut rng = Rng { s, i: 0, j: 0 };
        for _ in 0..256 {
            rng.byte(); // seedrandom throws away the first 256 bytes
        }
        rng
    }

    #[inline(always)]
    fn byte(&mut self) -> u8 {
        self.i = self.i.wrapping_add(1);
        let t = self.s[self.i as usize];
        self.j = self.j.wrapping_add(t);
        self.s[self.i as usize] = self.s[self.j as usize];
        self.s[self.j as usize] = t;
        self.s[self.s[self.i as usize].wrapping_add(self.s[self.j as usize]) as usize]
    }

    fn g(&mut self, count: usize) -> f64 {
        let mut r = 0.0;
        for _ in 0..count {
            r = r * 256.0 + self.byte() as f64;
        }
        r
    }

    /// Same as calling the JS prng(): a float in [0, 1).
    fn next_f64(&mut self) -> f64 {
        let significance = 4503599627370496.0; // 2^52
        let overflow = 9007199254740992.0; // 2^53
        let mut n = self.g(6);
        let mut d = 281474976710656.0; // 2^48
        let mut x: u32 = 0;
        while n < significance {
            n = (n + x as f64) * 256.0;
            d *= 256.0;
            x = self.g(1) as u32;
        }
        while n >= overflow {
            n /= 2.0;
            d /= 2.0;
            x >>= 1;
        }
        (n + x as f64) / d
    }
}

impl Board {
    pub fn from_mines(width: usize, height: usize, mines: &[(usize, usize)]) -> Self {
        let mut board = Board::new(width, height, mines.len() as i8);
        for &(x, y) in mines {
            let i = board.index(x, y);
            board.cells[i].is_mine = true;
        }
        board
    }

    fn new(width: usize, height: usize, mines: i8) -> Self {
        let blank = Cell {
            is_mine: false,
            is_revealed: false,
            is_flagged: false,
            adjacent_mines: 0,
        };
        let coords = (0..width * height)
            .map(|i| (i / height, i % height))
            .collect();
        Board {
            width,
            height,
            mines,
            cells: vec![blank; width * height],
            coords,
            near: Neighbors::new(width, height, 1),
            wide: Neighbors::new(width, height, 2),
            revealed_safe: 0,
            safe_count: 0,
            bv_left: 0,
        }
    }

    // always go through this so revealed_safe stays right
    #[inline(always)]
    fn reveal(&mut self, i: usize) {
        let cell = &mut self.cells[i];
        if !cell.is_revealed {
            cell.is_revealed = true;
            if !cell.is_mine {
                self.revealed_safe += 1;
            }
        }
    }

    fn calculate_number(&mut self, i: usize) {
        if self.cells[i].is_mine {
            return;
        }
        let count = self
            .near
            .of(i)
            .iter()
            .filter(|&&n| self.cells[n].is_mine)
            .count() as u8;
        self.cells[i].adjacent_mines = count;
    }

    fn calculate_all_number(&mut self) {
        for i in 0..self.cells.len() {
            self.calculate_number(i);
        }
    }

    fn calculate_bbbv(&self) -> Zini {
        let n_cells = self.cells.len();
        let mut group = vec![0; n_cells];
        let mut group_number = 1;
        // flood fill
        let mut todo_list: Vec<usize> = Vec::new();
        for i in 0..n_cells {
            if !self.cells[i].is_mine && self.cells[i].adjacent_mines == 0 && group[i] == 0 {
                todo_list.push(i);
                while let Some(idx) = todo_list.pop() {
                    for &n in self.near.of(idx) {
                        if !self.cells[n].is_mine
                            && group[n] == 0
                            && self.cells[n].adjacent_mines == 0
                        {
                            group[n] = group_number;
                            todo_list.push(n)
                        }
                    }
                }
                group_number += 1;
            }
        }
        let opening_count = group_number - 1;

        for i in 0..n_cells {
            if group[i] != 0 || self.cells[i].is_mine {
                continue;
            }
            for &n in self.near.of(i) {
                if !self.cells[n].is_mine && self.cells[n].adjacent_mines == 0 && group[n] != 0 {
                    group[i] = group[n];
                    break;
                }
            }
        }

        for i in 0..n_cells {
            if group[i] == 0 && !self.cells[i].is_mine {
                group[i] = group_number;
                group_number += 1;
            }
        }
        let bbbv = group_number - 1;

        // cells revealed by each opening: its zeros plus their neighbors
        let mut opening_cells: Vec<Vec<usize>> = vec![Vec::new(); opening_count + 1];
        let mut marked = vec![0usize; n_cells];
        for i in 0..n_cells {
            if self.cells[i].is_mine || self.cells[i].adjacent_mines != 0 {
                continue;
            }
            let g = group[i];
            for &n in self.near.of(i) {
                if marked[n] != g {
                    marked[n] = g;
                    opening_cells[g].push(n);
                }
            }
        }

        Zini {
            bbbv,
            opening_count,
            groups: group,
            opening_cells,
        }
    }

    #[inline]
    fn open_opening(&mut self, zini: &Zini, opening: usize) {
        let target = zini.groups[opening];
        for &c in &zini.opening_cells[target] {
            self.reveal(c);
        }
    }

    fn reset(&mut self) {
        for cell in self.cells.iter_mut() {
            cell.is_revealed = false;
            cell.is_flagged = false;
        }
        self.revealed_safe = 0;
        self.safe_count = self.cells.iter().filter(|c| !c.is_mine).count();
    }

    #[inline(always)]
    fn is_open(&self, i: usize) -> bool {
        self.cells[i].is_revealed || self.cells[i].is_flagged
    }

    #[inline(always)]
    fn is_zero(&self, i: usize) -> bool {
        !self.cells[i].is_mine && self.cells[i].adjacent_mines == 0
    }

    fn index(&self, x: usize, y: usize) -> usize {
        x * self.height + y
    }

    #[inline(always)]
    fn position(&self, i: usize) -> (usize, usize) {
        self.coords[i]
    }

    fn score_cell(&self, zini: &Zini, i: usize) -> (i32, i32, bool, Seen) {
        let mut have_unopened = false;
        let mut premium: i32 = 0;
        let mut unflagged: i32 = 0;
        let mut counted_openings = Seen::new();

        for &n in self.near.of(i) {
            if self.is_open(n) {
                continue; // revealed cell or flagged mine
            }
            have_unopened = true;

            if self.cells[n].is_mine {
                // each mine still needing a flag costs a click
                premium -= 1;
                unflagged += 1;
            } else if zini.groups[n] <= zini.opening_count {
                // part of an opening: count each opening once.
                // border numbers are free since the opening reveals them anyway
                if self.cells[n].adjacent_mines == 0 && !counted_openings.contains(zini.groups[n])
                {
                    counted_openings.push(zini.groups[n]);
                    premium += 1;
                }
            } else {
                // isolated 3BV cell
                premium += 1;
            }
        }
        let all_open = !have_unopened;

        if !self.cells[i].is_revealed {
            premium -= 1; // click to open the cell itself
        }
        premium -= 1; // the chord click

        (premium, unflagged, all_open, counted_openings)
    }

    fn look_ahead(&self, zini: &Zini, i: usize, wide: bool, seen: &Seen) -> (i32, i32) {
        let mut best = 0; // starts at 0: only positive bonuses count
        let mut best_related = 0;
        let (x, y) = self.position(i);

        let neighbors = if wide {
            self.wide.of(i)
        } else {
            self.near.of(i)
        };

        for &a in neighbors {
            // only numbered cells can be chorded
            if self.cells[a].is_mine || self.cells[a].adjacent_mines == 0 {
                continue;
            }
            let (ax, ay) = self.position(a);

            let a_open = self.cells[a].is_revealed;
            let a_inside = ax.abs_diff(x) <= 1 && ay.abs_diff(y) <= 1;

            // chording a costs 1 click, or 2 if we have to open it first
            // (unless it's in our 3x3, then our chord opens it for free)
            let mut adj: i32 = if !a_open && !a_inside { -2 } else { -1 };
            let mut related: i32 = if !a_open && adj == -1 { 1 } else { 0 };
            let mut seen2 = *seen;

            for &b in self.near.of(a) {
                let cell = &self.cells[b];
                if cell.is_revealed || cell.is_flagged {
                    continue;
                }
                let (bx, by) = self.position(b);

                // b is in our 3x3, so our own chord already covers it
                if bx.abs_diff(x) <= 1 && by.abs_diff(y) <= 1 {
                    if cell.is_mine {
                        related += 1;
                    }
                    if !cell.is_mine && zini.groups[b] > zini.opening_count {
                        related -= 1;
                    }
                    continue;
                }

                // b is outside, so only a's chord gets it
                if cell.is_mine {
                    adj -= 1;
                } else if zini.groups[b] <= zini.opening_count {
                    if cell.adjacent_mines == 0 && !seen2.contains(zini.groups[b]) {
                        seen2.push(zini.groups[b]);
                        adj += 1;
                    }
                } else {
                    adj += 1;
                }
            }

            if adj > best {
                best = adj;
                best_related = related;
            }
        }

        (best, best_related)
    }

    fn pick_best(
        &self,
        zini: &Zini,
        all_open: &mut [bool],
        candidates: &mut Vec<usize>,
        two_step: bool,
        wide: bool,
    ) -> i32 {
        let mut max_premium = -10;
        candidates.clear();

        for i in 0..self.cells.len() {
            if all_open[i] || self.cells[i].is_mine {
                continue;
            }

            let (mut premium, unflagged, cell_all_open, seen) = self.score_cell(zini, i);
            if cell_all_open {
                all_open[i] = true; // still scored this time, skipped after
            }

            // useless chord: nothing to gain and no flags to place
            if premium <= 0 && self.cells[i].is_revealed && unflagged == 0 {
                continue;
            }

            let (bonus, related) = if two_step && (premium > 0 || wide) {
                self.look_ahead(zini, i, wide, &seen)
            } else {
                (0, 0)
            };
            if bonus > 0 && bonus - related > premium {
                continue; // the neighbor is better chorded on its own
            }
            premium += bonus;

            if premium >= max_premium {
                if premium > max_premium {
                    candidates.clear();
                }
                max_premium = premium;
                candidates.push(i);
            }
        }
        max_premium
    }

    fn find_helper(&self, zini: &Zini, m: usize) -> Option<usize> {
        let (mx, my) = self.position(m);
        let mut best_3bv = 0;
        let mut best_cells = 0;
        let mut helper = None;

        for &a in self.near.of(m) {
            if !self.cells[a].is_revealed || self.cells[a].is_mine || a == m {
                continue;
            }

            let mut extra_cells = 0;
            let mut extra_3bv = 0;
            for &b in self.near.of(a) {
                if self.is_open(b) {
                    continue;
                }
                let (bx, by) = self.position(b);
                let outside = !(bx.abs_diff(mx) <= 1 && by.abs_diff(my) <= 1);
                if !outside {
                    continue;
                }
                if self.cells[b].is_mine {
                    extra_cells -= 1;
                    extra_3bv -= 1;
                } else {
                    extra_cells += 1;
                    if zini.groups[b] > zini.opening_count {
                        extra_3bv += 1;
                    }
                }
            }

            if extra_3bv > best_3bv || (extra_3bv == best_3bv && extra_cells > best_cells) {
                best_3bv = extra_3bv;
                best_cells = extra_cells;
                helper = Some(a);
            }
        }
        helper
    }

    fn chord(&mut self, zini: &Zini, c: usize, result: &mut ZiniResult) {
        for k in self.near.range(c) {
            let a = self.near.idx[k];
            if self.is_open(a) {
                continue;
            }
            if self.cells[a].is_mine {
                self.cells[a].is_flagged = true;
                result.zini += 1;
                let (ax, ay) = self.position(a);
                result.path.push(Click {
                    x: ax,
                    y: ay,
                    kind: ClickKind::Flag,
                });
            } else if self.cells[a].adjacent_mines == 0 {
                self.open_opening(zini, a);
                self.bv_left -= 1;
            } else {
                self.reveal(a);
                if zini.groups[a] > zini.opening_count {
                    self.bv_left -= 1; // isolated 3BV cell (opening borders don't count)
                }
            }
        }
    }

    fn fallback_click(&mut self, zini: &Zini, rng: &mut Rng, result: &mut ZiniResult) -> bool {
        let mut pool: Vec<usize> = Vec::new();
        for i in 0..self.cells.len() {
            if self.cells[i].is_mine {
                continue;
            }
            // opening border numbers come free with their opening
            if self.cells[i].adjacent_mines != 0 && zini.groups[i] <= zini.opening_count {
                continue;
            }
            if self.cells[i].is_revealed {
                continue;
            }
            pool.push(i);
        }

        let r = rng.next_f64();
        if pool.is_empty() {
            return false;
        }
        let c = pool[(r * pool.len() as f64).floor() as usize];
        let (cx, cy) = self.position(c);

        result.zini += 1;
        result.path.push(Click {
            x: cx,
            y: cy,
            kind: ClickKind::Left,
        });
        if self.is_zero(c) {
            self.open_opening(zini, c);
        } else {
            self.reveal(c);
        }
        self.bv_left -= 1; // the pool only holds openings and isolated 3BV cells
        true
    }

    #[inline(always)]
    fn all_open(&self) -> bool {
        self.revealed_safe == self.safe_count
    }

    /// One greedy solve, breaking ties randomly (JS lines 161-450).
    ///
    /// Bails out with `zini = usize::MAX` as soon as it can't finish in
    /// `limit` clicks. Use `usize::MAX` to match the website exactly.
    fn random_zini(
        &mut self,
        zini: &Zini,
        rng: &mut Rng,
        two_step: bool,
        wide: bool,
        all_open: &mut [bool],
        candidates: &mut Vec<usize>,
        limit: usize,
    ) -> ZiniResult {
        let mut result = ZiniResult {
            zini: 0,
            path: Vec::new(),
        };
        self.reset();
        self.bv_left = zini.bbbv;
        all_open.fill(false);

        loop {
            // a click clears at most 8 3BV (one chord), so we need at least this many more
            if result.zini + self.bv_left.div_ceil(8) > limit {
                result.zini = usize::MAX;
                return result;
            }

            let max_premium = self.pick_best(zini, all_open, candidates, two_step, wide);

            let r = rng.next_f64(); // drawn even when there are no candidates, like the JS
            if candidates.is_empty() {
                return result;
            }
            let m = candidates[(r * candidates.len() as f64).floor() as usize];
            let (mx, my) = self.position(m);

            if max_premium >= 0 {
                if !self.cells[m].is_revealed {
                    let helper = self.find_helper(zini, m);
                    result.zini += 1; // the click that reveals m

                    if let Some(h) = helper {
                        // an open neighbor's chord reveals m
                        self.chord(zini, h, &mut result);
                        let (hx, hy) = self.position(h);
                        result.path.push(Click {
                            x: hx,
                            y: hy,
                            kind: ClickKind::Chord,
                        });
                        continue; // like the JS, skips the all-open check
                    }

                    // left click m. the JS logs a neighboring 0 instead if there is
                    // one (the last one found). only changes the path, not the count
                    let mut target = m;
                    for &a in self.near.of(m) {
                        if a != m && self.is_zero(a) {
                            target = a;
                        }
                    }
                    let (tx, ty) = self.position(target);
                    result.path.push(Click {
                        x: tx,
                        y: ty,
                        kind: ClickKind::Left,
                    });
                }

                // chord m itself
                self.chord(zini, m, &mut result);
                result.zini += 1;
                result.path.push(Click {
                    x: mx,
                    y: my,
                    kind: ClickKind::Chord,
                });
            } else if !self.fallback_click(zini, rng, &mut result) {
                return result;
            }

            if self.all_open() {
                break;
            }
        }
        debug_assert_eq!(self.bv_left, 0, "3BV tracking out of sync");
        result
    }

    /// The website's seed: the mine layout encoded row-major in base 32.
    fn mines_string(&self) -> String {
        let n = self.width * self.height;
        let mut out = String::new();
        let mut k = 0;
        while k < n {
            let mut t: u32 = 0;
            for j in k..k + 5 {
                t *= 2;
                if j < n {
                    let (x, y) = (j % self.width, j / self.width);
                    if self.cells[self.index(x, y)].is_mine {
                        t += 1;
                    }
                }
            }
            out.push(std::char::from_digit(t, 32).unwrap());
            k += 5;
        }
        out
    }

    /// Best of `loop_count` random_zini runs (JS lines 144-159).
    fn calculate_zini(&mut self, zini: &Zini, loop_count: usize) -> ZiniResult {
        let mut rng = Rng::new(&self.mines_string());
        let mut best: Option<ZiniResult> = None;
        let mut all_open = vec![false; self.cells.len()];
        let mut candidates: Vec<usize> = Vec::with_capacity(self.cells.len());

        for i in 0..loop_count {
            let two_step = i % 2 == 1 && loop_count > 100;
            let wide = i % 100 == 99 && loop_count > 100;
            let run = self.random_zini(
                zini,
                &mut rng,
                two_step,
                wide,
                &mut all_open,
                &mut candidates,
                usize::MAX,
            );
            if best.as_ref().map_or(true, |b| run.zini < b.zini) {
                best = Some(run);
            }
        }
        best.unwrap_or(ZiniResult {
            zini: 0,
            path: Vec::new(),
        })
    }

    /// Does any of the first `passes` runs finish in `limit` clicks or fewer?
    ///
    /// Bailing early throws the RNG out of sync with the website, so this is
    /// only a filter. Get the real ZiNi from `calculate_zini`. The two_step/wide
    /// schedule still goes off `loop_count` so it matches a full run.
    fn can_reach(&mut self, zini: &Zini, loop_count: usize, passes: usize, limit: usize) -> bool {
        let mut rng = Rng::new(&self.mines_string());
        let mut all_open = vec![false; self.cells.len()];
        let mut candidates: Vec<usize> = Vec::with_capacity(self.cells.len());

        (0..passes).any(|i| {
            let two_step = i % 2 == 1 && loop_count > 100;
            let wide = i % 100 == 99 && loop_count > 100;
            let run = self.random_zini(
                zini,
                &mut rng,
                two_step,
                wide,
                &mut all_open,
                &mut candidates,
                limit,
            );
            run.zini <= limit
        })
    }

    /// The efficiency the website shows: (3BV, ZiNi, 3BV / ZiNi).
    pub fn efficiency(&mut self) -> (usize, usize, f64) {
        self.calculate_all_number();
        let zini = self.calculate_bbbv();
        if zini.bbbv == 0 {
            return (0, 0, 0.0);
        }
        let result = self.calculate_zini(&zini, loop_count(zini.bbbv));
        let eff = zini.bbbv as f64 / result.zini as f64;
        (zini.bbbv, result.zini, eff)
    }

    /// Like `efficiency`, but returns None early if the board clearly can't hit
    /// `min_eff` (2.5 = 250%). Boards that pass get re-scored exactly, so the
    /// result matches the website and might end up a hair under `min_eff`.
    pub fn efficiency_at_least(&mut self, min_eff: f64) -> Option<(usize, usize, f64)> {
        self.calculate_all_number();
        let zini = self.calculate_bbbv();
        if zini.bbbv == 0 {
            return None;
        }
        let loops = loop_count(zini.bbbv);
        // most clicks that still give >= min_eff (epsilon guards float rounding)
        let limit = (zini.bbbv as f64 / min_eff + 1e-9).floor() as usize;
        // stage 1: a quick run with a click of slack kills almost everything.
        // tested on 300k random 9x9/10 boards: lost 0 of 475 boards >= 200%,
        // and under 1% made it to stage 2
        if loops > QUICK_PASSES
            && !self.can_reach(&zini, loops, QUICK_PASSES, limit.saturating_add(QUICK_SLACK))
        {
            return None;
        }
        // stage 2: all the passes
        if !self.can_reach(&zini, loops, loops, limit) {
            return None;
        }
        let result = self.calculate_zini(&zini, loops);
        let eff = zini.bbbv as f64 / result.zini as f64;
        Some((zini.bbbv, result.zini, eff))
    }
}

/// Passes in the quick first-stage filter of `efficiency_at_least`.
const QUICK_PASSES: usize = 50;
/// Extra clicks the quick stage allows over the real limit.
const QUICK_SLACK: usize = 1;

/// The website's dynamic loop count.
fn loop_count(bbbv: usize) -> usize {
    let r = (100000.0 / (bbbv as f64).powf(1.5)).round() as i64;
    r.clamp(1, 10000) as usize
}

#[pyo3::pymodule]
mod efficiency {
    use super::*;

    #[pyfunction]
    fn efficiency(
        width: usize,
        height: usize,
        mines: Vec<(usize, usize)>,
    ) -> PyResult<(usize, usize, f64)> {
        Ok(super::Board::from_mines(width, height, &mines).efficiency())
    }

    /// Generates `iterations` random boards and returns the ones that hit
    /// `min_efficiency` (usually none). Pass None to get every board back,
    /// which is a lot slower and a huge list.
    #[pyfunction]
    #[pyo3(signature = (width, height, mine_count, iterations, min_efficiency = Some(2.5)))]
    fn monte_carlo(
        py: Python<'_>,
        width: usize,
        height: usize,
        mine_count: usize,
        iterations: usize,
        min_efficiency: Option<f64>,
    ) -> Vec<(Vec<(usize, usize)>, usize, usize, f64)> {
        py.detach(|| {
            (0..iterations)
                .into_par_iter()
                .map_init(
                    || rand::rng(),
                    |rng, _| {
                        let mut mines = Vec::with_capacity(mine_count);

                        while mines.len() < mine_count {
                            let point = (rng.random_range(0..width), rng.random_range(0..height));

                            if !mines.contains(&point) {
                                mines.push(point);
                            }
                        }

                        let mut board = super::Board::from_mines(width, height, &mines);
                        let Some(min_efficiency) = min_efficiency else {
                            let (bv, zini, score) = board.efficiency();
                            return Some((mines, bv, zini, score));
                        };
                        let (bv, zini, score) = board.efficiency_at_least(min_efficiency)?;

                        // the exact re-score can land just under the threshold
                        if score + 1e-9 < min_efficiency {
                            return None;
                        }
                        Some((mines, bv, zini, score))
                    },
                )
                .flatten()
                .collect()
        })
    }
}
