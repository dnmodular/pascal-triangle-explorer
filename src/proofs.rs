//! Small, exact experiments independent of the triangle camera and fractional sweep.
use super::*;
use std::time::Duration;

const MAX: usize = 1024;
const EXTRA: Color32 = Color32::from_rgb(255, 92, 87);
const MISSING: Color32 = Color32::from_rgb(46, 220, 212);
const LIGHT: Color32 = Color32::from_rgb(227, 229, 252);
const DARK: Color32 = Color32::from_rgb(22, 23, 40);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Tiling,
    Defects,
    Lucas,
    Links,
}

struct Grid {
    n: usize,
    diff: bool,
    values: Vec<u16>,
    extra: usize,
    missing: usize,
}

impl Grid {
    // Rousseau & Rousseau, Def. 2.1. Store A in the lower triangle, then
    // visit each reflected pair once, before either input is overwritten.
    fn new(n: usize, diff: bool) -> Self {
        assert!((3..=MAX).contains(&n));
        let mut v = vec![0u16; n * n];
        for i in 0..n {
            v[i * n] = 1;
            for j in 1..=i {
                let k = (i - 1) * n + j;
                v[i * n + j] = (v[k - 1] + v[k]) % n as u16;
            }
        }
        let mut grid = Self {
            n,
            diff,
            values: v,
            extra: 0,
            missing: 0,
        };
        for i in 0..n {
            for j in 0..=i.min(n - 1 - i) {
                let (u, w) = (n - 1 - j, n - 1 - i);
                let a = grid.values[i * n + j];
                let b = grid.values[u * n + w];
                let m = n as u16;
                let x = if diff { (a + m - b) % m } else { (a + b) % m };
                grid.put(i, j, x);
                if i != u {
                    grid.put(u, w, if diff { (m - x) % m } else { x });
                }
            }
        }
        grid
    }

    fn expected(&self, i: usize, j: usize) -> bool {
        ((i + j) % 2 == 0) != self.diff
    }
    fn put(&mut self, i: usize, j: usize, x: u16) {
        self.values[i * self.n + j] = x;
        self.values[j * self.n + i] = x;
        let weight = if i == j { 1 } else { 2 };
        match (self.expected(i, j), x != 0) {
            (true, false) => self.missing += weight,
            (false, true) => self.extra += weight,
            _ => {}
        }
    }

    fn diagonal(&self) -> impl Iterator<Item = u16> + '_ {
        (0..self.n / 2).map(|j| self.values[(self.n - 2 - j) * self.n + j])
    }

    fn pixels(&self, mode: Mode) -> Vec<Color32> {
        let n = self.n;
        self.values
            .iter()
            .enumerate()
            .map(|(k, &x)| {
                let (i, j) = (k / n, k % n);
                let expected = self.expected(i, j);
                match mode {
                    Mode::Lucas if i + j == n - 2 && i >= j => {
                        if x == 0 {
                            LIGHT
                        } else {
                            EXTRA
                        }
                    }
                    Mode::Lucas => {
                        if x == 0 {
                            DARK
                        } else {
                            Color32::from_rgb(52, 56, 86)
                        }
                    }
                    Mode::Defects if expected && x == 0 => MISSING,
                    Mode::Defects if !expected && x != 0 => EXTRA,
                    Mode::Defects => DARK,
                    _ => {
                        if x == 0 {
                            DARK
                        } else {
                            LIGHT
                        }
                    }
                }
            })
            .collect()
    }
}

pub(crate) struct Proofs {
    mode: Mode,
    n: usize,
    diff: bool,
    a: usize,
    next: Option<Instant>,
    ms: u64,
    grid: Grid,
    painted: Option<(Mode, usize, bool)>,
    texture: Option<egui::TextureHandle>,
    zoom: f32,
    pan: Vec2,
    saved: String,
}
impl Default for Proofs {
    fn default() -> Self {
        Self {
            mode: Mode::Tiling,
            n: 7,
            diff: false,
            a: 2,
            next: None,
            ms: 600,
            grid: Grid::new(7, false),
            painted: None,
            texture: None,
            zoom: 1.,
            pan: Vec2::ZERO,
            saved: String::new(),
        }
    }
}

impl Proofs {
    pub fn pause(&mut self) {
        self.next = None;
    }
    fn step(&mut self, d: isize) {
        let (x, min, max) = if self.mode == Mode::Links {
            (&mut self.a, 2, 64)
        } else {
            (&mut self.n, 3, MAX)
        };
        *x = min + ((*x - min) as isize + d).rem_euclid((max - min + 1) as isize) as usize;
    }
    pub fn controls(&mut self, ui: &mut egui::Ui, dir: &str) {
        ui.separator();
        let old = self.mode;
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.mode, Mode::Tiling, "Tiling");
            ui.selectable_value(&mut self.mode, Mode::Defects, "Defects");
            ui.selectable_value(&mut self.mode, Mode::Lucas, "Lucas");
            ui.selectable_value(&mut self.mode, Mode::Links, "Erdős");
        });
        if old != self.mode {
            self.pause();
            self.saved.clear();
        }
        let links = self.mode == Mode::Links;
        let now = Instant::now();
        let mut toggle = false;
        if !ui.ctx().egui_wants_keyboard_input() {
            let (l, r, s) = ui.input(|i| {
                (
                    i.key_pressed(egui::Key::ArrowLeft),
                    i.key_pressed(egui::Key::ArrowRight),
                    i.key_pressed(egui::Key::Space),
                )
            });
            if l || r {
                self.pause();
                self.step(if l { -1 } else { 1 });
            }
            toggle = s;
        }
        ui.horizontal(|ui| {
            weak(ui, "N");
            if ui.add(egui::DragValue::new(&mut self.n).range(3..=MAX)).changed() {
                self.pause();
            }
            if links {
                weak(ui, "a");
                if ui.add(egui::DragValue::new(&mut self.a).range(2..=64)).changed() {
                    self.pause();
                }
            }
            if ui.button("◀").clicked() {
                self.pause();
                self.step(-1);
            }
            toggle |= ui.button(if self.next.is_some() { "Pause" } else { "Play" }).clicked();
            if ui.button("▶").clicked() {
                self.pause();
                self.step(1);
            }
        });
        ui.horizontal(|ui| {
            weak(ui, if links { "Step a every" } else { "Step N every" });
            ui.add(egui::DragValue::new(&mut self.ms).range(80..=3000).suffix(" ms"));
        });
        if toggle {
            self.next = if self.next.is_some() { None } else { Some(now) };
        }
        if let Some(next) = self.next {
            if now >= next {
                self.step(1);
                self.next = Some(now + Duration::from_millis(self.ms));
            }
            ui.ctx()
                .request_repaint_after(self.next.unwrap().saturating_duration_since(now));
        }
        if links {
            section(ui, "Central binomial products", |ui| {
                note(ui,"Each dot is the middle cell of row 2t. Follow the two paths and multiply the three values on each side.");
                mono_line(ui, "B(t) = C(2t, t)");
                mono_line(ui, "c = 8a² + 8a + 1");
                note(ui,"The products agree exactly for every a ≥ 2. The diagram checks their remainders modulo N. The dot positions use a logarithmic scale with extra space for labels.");
                ui.hyperlink_to("Erdős #397 · Somani", "https://www.erdosproblems.com/397");
            });
            return;
        }
        ui.horizontal(|ui| {
            for n in [5, 6, 701, 705, 709] {
                if ui.selectable_label(self.n == n, n.to_string()).clicked() {
                    self.pause();
                    self.n = n;
                }
            }
        });
        let lucas = self.mode == Mode::Lucas;
        if !lucas {
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.diff, false, "S   A + B");
                ui.selectable_value(&mut self.diff, true, "W   A − B");
            });
        }
        let diff = self.diff && !lucas;
        let key = (self.mode, self.n, diff);
        if self.painted != Some(key) {
            if (self.grid.n, self.grid.diff) != (self.n, diff) {
                self.grid = Grid::new(self.n, diff);
            }
            let img = egui::ColorImage::new([self.n, self.n], self.grid.pixels(self.mode));
            self.texture = Some(ui.ctx().load_texture("Pascal tiling", img, egui::TextureOptions::NEAREST));
            self.painted = Some(key);
        }
        let g = &self.grid;
        ui.separator();
        if lucas {
            let sum = g.diagonal().map(usize::from).sum::<usize>() % self.n;
            let count = g.diagonal().filter(|&x| x != 0).count();
            header(ui, "Lucas diagonal · S");
            mono_line(ui, &format!("(L{} − 1) mod {} = {sum}", self.n, self.n));
            ui.colored_label(EXTRA, format!("{count} nonzero terms of {}", self.n / 2));
            note(
                ui,
                if count > 0 && sum == 0 {
                    "Nonzero terms cancel. This composite passes the Lucas congruence."
                } else if count == 0 {
                    "Every term vanishes individually."
                } else {
                    "The highlighted terms add to a nonzero remainder."
                },
            );
            note(
                ui,
                "The strip below the square enlarges the diagonal i + j = N − 2, starting at j = 0. Hover to inspect.",
            );
        } else {
            let errors = g.extra + g.missing;
            header(
                ui,
                if errors == 0 {
                    "Perfect tiling · prime"
                } else {
                    "Broken tiling · composite"
                },
            );
            mono_line(
                ui,
                &format!(
                    "{} defects · {:.2}%",
                    group(errors as u64),
                    100. * errors as f64 / (self.n * self.n) as f64
                ),
            );
            if self.mode == Mode::Defects {
                ui.colored_label(EXTRA, format!("{} unexpected nonzero", g.extra));
                ui.colored_label(MISSING, format!("{} unexpected zero", g.missing));
                note(ui, "Dark cells match the prime pattern. Try 6 or 705 to reveal defects.");
            } else {
                note(ui,"Light cells have a nonzero remainder. Dark cells divide evenly by N. Only primes make a perfect checkerboard.");
            }
            note(
                ui,
                "A mirrors Pascal’s triangle across its diagonal. B rotates that square by 180°.",
            );
        }
        ui.separator();
        note(ui, "Scroll to zoom · drag to pan · double-click to fit");
        ui.hyperlink_to("Pascal tiling · Rousseau & Rousseau", "https://arxiv.org/abs/2609.08343");
        if ui.button("Save matrix PNG").clicked() {
            let n = self.n;
            let rgba: Vec<_> = g.pixels(self.mode).into_iter().flat_map(|c| c.to_array()).collect();
            let name = format!("pascal_{:?}_{}_{n}", self.mode, if diff { "W" } else { "S" });
            let path = (0..)
                .map(|k| PathBuf::from(dir).join(format!("{name}_{k}.png")))
                .find(|p| !p.exists())
                .unwrap();
            self.saved = match export::write_png(&path, n as u32, n as u32, &rgba) {
                Ok(()) => format!("Saved {}", path.display()),
                Err(e) => e.to_string(),
            };
        }
        if !self.saved.is_empty() {
            mono_note(ui, &self.saved);
        }
    }

    pub fn draw(&mut self, ui: &mut egui::Ui) {
        let rect = ui.available_rect_before_wrap();
        if self.mode == Mode::Links {
            draw_links(ui, rect, self.a, self.n);
            return;
        }
        let g = &self.grid;
        let n = g.n;
        let lucas = self.mode == Mode::Lucas;
        let mut area = rect.shrink(14.);
        if lucas {
            area.max.y -= 38.;
        }
        let size = area.width().min(area.height());
        if size < 10. {
            return;
        }
        let response = ui.allocate_rect(area, Sense::click_and_drag());
        if response.double_clicked() {
            self.zoom = 1.;
            self.pan = Vec2::ZERO;
        }
        if response.dragged() {
            self.pan += response.drag_delta();
        }
        let pointer = response.hover_pos();
        if let Some(pos) = pointer {
            let factor = ui.input(|i| (i.smooth_scroll_delta.y * 0.003).exp() * i.zoom_delta());
            let z = (self.zoom * factor).clamp(1., 64.);
            let pivot = pos - area.center();
            self.pan = pivot - (pivot - self.pan) * (z / self.zoom);
            self.zoom = z;
        }
        let limit = Vec2::splat(size * (self.zoom - 1.) / 2.);
        self.pan = self.pan.clamp(-limit, limit);
        let board = Rect::from_center_size(area.center() + self.pan, Vec2::splat(size * self.zoom));
        let painter = ui.painter_at(area);
        if let Some(tex) = &self.texture {
            painter.image(
                tex.id(),
                board,
                Rect::from_min_max(Pos2::ZERO, Pos2::new(1., 1.)),
                Color32::WHITE,
            );
        }
        let cell = board.width() / n as f32;
        if cell >= 34. && self.mode == Mode::Tiling {
            let visible = board.intersect(area);
            let lo = (visible.min - board.min) / cell;
            let hi = (visible.max - board.min) / cell;
            for i in lo.y as usize..n.min(hi.y.ceil() as usize) {
                for j in lo.x as usize..n.min(hi.x.ceil() as usize) {
                    let value = g.values[i * n + j];
                    let center = board.min + Vec2::new(j as f32 + 0.5, i as f32 + 0.5) * cell;
                    painter.text(
                        center,
                        Align2::CENTER_CENTER,
                        value.to_string(),
                        FontId::monospace(13.),
                        if value == 0 { LIGHT } else { DARK },
                    );
                }
            }
        }
        if let Some(pos) = pointer.filter(|p| board.contains(*p)) {
            let at = (pos - board.min) / cell;
            let (i, j) = ((at.y as usize).min(n - 1), (at.x as usize).min(n - 1));
            let x = g.values[i * n + j];
            let (r, c) = (i.max(j), i.min(j));
            let op = if g.diff { "−" } else { "+" };
            let state = if (x != 0) == g.expected(i, j) { "matches" } else { "defect" };
            response.on_hover_text(format!(
                "({i}, {j}) · {state}\n[C({r},{c}) {op} C({},{})] mod {n} = {x}",
                n - 1 - c,
                n - 1 - r
            ));
        }
        if lucas {
            let strip = Rect::from_min_size(Pos2::new(area.left(), area.bottom() + 10.), Vec2::new(area.width(), 26.));
            let width = strip.width() / (n / 2) as f32;
            for (j, x) in g.diagonal().enumerate() {
                let bar = Rect::from_min_size(strip.min + Vec2::new(width * j as f32, 0.), Vec2::new(width, strip.height()));
                ui.painter().rect_filled(bar, 0., if x == 0 { DARK } else { EXTRA });
                if width > 34. {
                    ui.painter().text(
                        bar.center(),
                        Align2::CENTER_CENTER,
                        x.to_string(),
                        FontId::monospace(12.),
                        if x == 0 { LIGHT } else { DARK },
                    );
                }
            }
            let response = ui.allocate_rect(strip, Sense::hover());
            if let Some(p) = response.hover_pos() {
                let j = (((p.x - strip.left()) / width) as usize).min(n / 2 - 1);
                let i = n - 2 - j;
                let center = board.min + Vec2::new(j as f32 + 0.5, i as f32 + 0.5) * cell;
                painter.circle_stroke(center, 8., egui::Stroke::new(2., MISSING));
                response.on_hover_text(format!("S({i}, {j}) mod {n} = {}", g.values[i * n + j]));
            }
        }
    }
}

fn products(a: usize, n: usize) -> [[(usize, usize); 3]; 2] {
    let c = 8 * a * a + 8 * a + 1;
    let md = Modulus::new(n as u32);
    [[a, 2 * a + 2, c], [a + 1, 2 * a, c + 1]].map(|side| side.map(|t| (t, md.binom(2 * t as u32, t as u32) as usize)))
}

fn draw_links(ui: &mut egui::Ui, rect: Rect, a: usize, n: usize) {
    let sides = products(a, n);
    let painter = ui.painter();
    let mid = rect.center().x;
    let xgap = (rect.width() * 0.23).min(225.);
    let end = rect.bottom() - 58.;
    let y =
        |t: usize| rect.top() + 42. + (end - rect.top() - 95.) * (t as f32).ln() / ((8 * 64 * 64 + 8 * 64 + 2) as f32).ln();
    let text = |x, y, s: String, color| {
        painter.text(Pos2::new(x, y), Align2::CENTER_CENTER, s, FontId::monospace(14.), color);
    };
    for (k, side) in sides.iter().enumerate() {
        let x = mid + if k == 0 { -xgap } else { xgap };
        let color = if k == 0 { MISSING } else { EXTRA };

        let stroke = egui::Stroke::new(2., color);
        let mut prev = Pos2::new(x, rect.top() + 40.);
        let mut last = rect.top() + 10.;
        for &(t, r) in side {
            let pos = Pos2::new(x, y(t).max(last + 52.));
            last = pos.y;
            painter.line_segment([prev, pos], stroke);
            painter.circle_filled(pos, 7., color);
            let label = Pos2::new(x, pos.y + 19.);
            painter.rect_filled(Rect::from_center_size(label, Vec2::new(172., 20.)), 0., CANVAS_BG);
            text(x, label.y, format!("B({t}) ≡ {r}"), LIGHT);
            prev = Pos2::new(x, pos.y + 30.);
        }
        painter.line_segment([prev, Pos2::new(mid, end)], stroke);
    }
    let [left, right] = sides.map(|side| side.iter().fold(1, |v, (_, r)| v * r % n));
    let sign = if left == right { "=" } else { "≠" };
    text(mid, end + 23., format!("{left} {sign} {right}   (mod {n})"), LIGHT);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reflected_entries_and_prime_criterion() {
        for n in 3..=96 {
            let md = Modulus::new(n as u32);
            for diff in [false, true] {
                let g = Grid::new(n, diff);
                let mut errors = 0;
                for i in 0..n {
                    for j in 0..n {
                        let (r, c) = (i.max(j), i.min(j));
                        let a = md.binom(r as u32, c as u32) as usize;
                        let b = md.binom((n - 1 - c) as u32, (n - 1 - r) as u32) as usize;
                        let x = if diff { (a + n - b) % n } else { (a + b) % n };
                        assert_eq!(g.values[i * n + j] as usize, x);
                        errors += usize::from((x != 0) != g.expected(i, j));
                    }
                }
                assert_eq!(errors, g.extra + g.missing);
                assert_eq!(errors == 0, md.is_prime());
            }
        }
    }
    #[test]
    fn lucas_cancellation() {
        for n in (3..=100).chain([701, 705, 709]) {
            let g = Grid::new(n, false);
            let (mut a, mut b) = (2, 1);
            for _ in 0..n {
                (a, b) = (b, (a + b) % n);
            }
            assert_eq!(g.diagonal().map(usize::from).sum::<usize>() % n, (a + n - 1) % n, "N={n}");
            if n == 705 {
                assert_eq!(a, 1);
                assert_eq!(g.diagonal().nth(2), Some(235));
                assert_eq!(g.diagonal().nth(4), Some(141));
                assert!(g.extra > 0);
            }
        }
    }
    #[test]
    fn somani_family() {
        for n in [3, 7, 16, 45, 705, 709, 1024] {
            for a in 2..=64 {
                let [l, r] = products(a, n).map(|side| side.iter().fold(1, |v, (_, x)| v * x % n));
                assert_eq!(l, r);
            }
        }
    }
}
