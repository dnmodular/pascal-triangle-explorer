//! Range experiments. Phase is measured in turns, in increasing modulus order.
use super::*;
use std::f64::consts::TAU;
use std::time::Duration;

const LIMIT: usize = 4096;
const WIDTH: usize = 1024;
const DEPTH: usize = 8;
const SIDE: usize = 256;
const VOID: Color32 = Color32::from_rgb(9, 11, 19);

#[derive(Clone, Copy, PartialEq, Debug)]
enum ViewMode {
    Phase,
    Resonance,
    Zeros,
    Dwell,
    Turns,
    Slice,
}
#[derive(Clone, Copy, Debug, PartialEq)]
struct Settings {
    first: usize,
    last: usize,
    rows: usize,
    depth: usize,
    window: usize,
    mode: ViewMode,
    target: f64,
    radius: f64,
    // For each of n,k,m,d: origin and displacements across and down the plane.
    plane: [[i32; 3]; 4],
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            first: 2,
            last: 65,
            rows: 128,
            depth: 1,
            window: 1,
            mode: ViewMode::Resonance,
            target: 0.5,
            radius: 0.06,
            plane: [[64, 0, 0], [32, 0, 0], [2, 55, 0], [0, 0, 8]],
        }
    }
}
impl Settings {
    fn width(self) -> usize {
        self.last - self.first + 1
    }
    fn max_depth(self) -> usize {
        DEPTH.min(self.width() - self.window)
    }
    fn normalize(&mut self) {
        self.last = self.last.clamp(self.first, (self.first + WIDTH - 1).min(LIMIT));
        self.window = self.window.min(self.width());
        self.depth = self.depth.min(self.max_depth());
    }
    fn slice_point(&self, x: usize, y: usize) -> Option<[usize; 4]> {
        let [n, k, m, d] = self
            .plane
            .map(|[a, b, c]| a + ((b * x as i32 + c * y as i32) as f64 / (SIDE - 1) as f64).round() as i32);
        if n < 0
            || n >= self.rows as i32
            || k < 0
            || k > n
            || m < self.first as i32
            || d < 0
            || d > DEPTH as i32
            || m + d + self.window as i32 - 1 > self.last as i32
        {
            return None;
        }
        Some([n as usize, k as usize, m as usize, d as usize])
    }
}

// Store just the left half of the triangle, cell-major for consecutive phase samples.
fn index(n: usize, k: usize) -> usize {
    ((n + 1) * (n + 1)) / 4 + k.min(n - k)
}
struct Table {
    data: Vec<u16>,
    width: usize,
}
impl Table {
    fn new(s: Settings) -> Self {
        let width = s.width();
        let mut data = vec![0; index(s.rows, 0) * width];
        // Block the transpose so long sweeps do not stride across thousands of pages.
        for base in (0..width).step_by(16) {
            let count = 16.min(width - base);
            let mut row = vec![[0u16; 16]; s.rows];
            row[0] = [1; 16];
            for n in 0..s.rows {
                for k in (1..=n).rev() {
                    for t in 0..count {
                        let sum = row[k - 1][t] + row[k][t];
                        let m = (s.first + base + t) as u16;
                        row[k][t] = if sum >= m { sum - m } else { sum };
                    }
                }
                for (k, r) in row.iter().enumerate().take(n / 2 + 1) {
                    let off = index(n, k) * width + base;
                    data[off..off + count].copy_from_slice(&r[..count]);
                }
            }
        }
        Self { data, width }
    }
    fn cell(&self, n: usize, k: usize) -> &[u16] {
        let start = index(n, k) * self.width;
        &self.data[start..start + self.width]
    }
}

#[derive(Clone, Copy, Default, Debug)]
struct Phase {
    angle: f64,
    weight: f64,
}
impl Phase {
    fn vector(self) -> (f64, f64) {
        let (sin, cos) = (TAU * self.angle).sin_cos();
        (self.weight * cos, self.weight * sin)
    }
    fn mean(x: f64, y: f64, len: usize) -> Self {
        let weight = x.hypot(y) / len as f64;
        if weight < 1e-12 {
            Self::default()
        } else {
            Self {
                angle: (y.atan2(x) / TAU).rem_euclid(1.),
                weight: weight.min(1.),
            }
        }
    }
    fn color(self) -> Color32 {
        let [r, g, b] = pascal::palette::hsl_rgb(195. + self.angle * 360., 0.88, 0.56);
        let v = self.weight.sqrt();
        let [r, g, b] = [r, g, b].map(|c| (v * c as f64) as u8);
        Color32::from_rgb(r, g, b)
    }
}
fn signed(x: f64) -> f64 {
    x - x.round()
}

// First average sliding groups of unit vectors, then recursively subtract phases.
// Magnitude after differencing is the minimum coherence among the contributing windows.
fn series<'a>(values: &[u16], first: usize, window: usize, depth: usize, buf: &'a mut [Phase]) -> &'a [Phase] {
    let mut len = values.len();
    for (i, &v) in values.iter().enumerate() {
        buf[i] = Phase {
            angle: v as f64 / (first + i) as f64,
            weight: 1.,
        };
    }
    if window > 1 {
        let (mut x, mut y) = (0., 0.);
        for i in 0..len {
            let (a, b) = buf[i].vector();
            x += a;
            y += b;
            if i + 1 >= window {
                let j = i + 1 - window;
                let (a, b) = buf[j].vector();
                buf[j] = Phase::mean(x, y, window);
                x -= a;
                y -= b;
            }
        }
        len -= window - 1;
    }
    for _ in 0..depth {
        len -= 1;
        for i in 0..len {
            let (a, b) = (buf[i], buf[i + 1]);
            buf[i] = Phase {
                angle: (a.angle - b.angle).rem_euclid(1.),
                weight: a.weight.min(b.weight),
            };
        }
    }
    &buf[..len]
}

#[derive(Default, Clone, Copy)]
struct Reading {
    phase: Phase,
    value: f64,
}
fn summarize(samples: &[Phase], s: Settings) -> Reading {
    let mut out = Reading::default();
    match s.mode {
        ViewMode::Phase | ViewMode::Slice => out.phase = samples[0],
        ViewMode::Resonance => {
            let (mut x, mut y) = (0., 0.);
            for p in samples {
                let (a, b) = p.vector();
                x += a;
                y += b;
            }
            out.phase = Phase::mean(x, y, samples.len());
        }
        ViewMode::Zeros | ViewMode::Dwell => {
            let (target, radius) = if s.mode == ViewMode::Zeros {
                (0., 1e-12)
            } else {
                (s.target, s.radius)
            };
            out.value = samples
                .iter()
                .filter(|p| p.weight > 0. && signed(p.angle - target).abs() <= radius)
                .count() as f64
                / samples.len() as f64;
        }
        ViewMode::Turns => {
            let (mut prev, mut flips, mut pairs) = (0., 0, 0);
            for w in samples.windows(2) {
                let step = signed(w[1].angle - w[0].angle);
                if w[0].weight * w[1].weight == 0. || step.abs() < 1e-12 || (step.abs() - 0.5).abs() < 1e-12 {
                    prev = 0.;
                    continue;
                }
                if prev != 0. {
                    pairs += 1;
                    if prev * step < 0. {
                        flips += 1;
                    }
                }
                prev = step;
            }
            out.value = flips as f64 / pairs.max(1) as f64;
        }
    }
    out
}
impl Reading {
    fn color(self, s: Settings) -> Color32 {
        match s.mode {
            ViewMode::Phase | ViewMode::Slice | ViewMode::Resonance => self.phase.color(),
            _ => {
                let [r, g, b] = pascal::palette::ramp_rgb(Scheme::Inferno, self.value.sqrt());
                Color32::from_rgb(r, g, b)
            }
        }
    }
}

struct Frame {
    settings: Settings,
    pixels: Vec<Color32>,
    size: [usize; 2],
    readings: Vec<Reading>,
}
impl Frame {
    fn compute(s: Settings) -> Self {
        let table = Table::new(s);
        let mut buf = vec![Phase::default(); s.width()];
        if s.mode == ViewMode::Slice {
            let mut pixels = vec![VOID; SIDE * SIDE];
            let mut readings = vec![Reading::default(); pixels.len()];
            for (idx, color) in pixels.iter_mut().enumerate() {
                if let Some([n, k, m, d]) = s.slice_point(idx % SIDE, idx / SIDE) {
                    let start = m - s.first;
                    let vals = &table.cell(n, k)[start..start + s.window + d];
                    let r = summarize(series(vals, m, s.window, d, &mut buf), s);
                    *color = r.color(s);
                    readings[idx] = r;
                }
            }
            return Self {
                settings: s,
                pixels,
                size: [SIDE, SIDE],
                readings,
            };
        }
        let size = [2 * s.rows, 2 * s.rows];
        let mut pixels = vec![VOID; size[0] * size[1]];
        let mut readings = Vec::with_capacity(index(s.rows, 0));
        for n in 0..s.rows {
            for k in 0..=n / 2 {
                let vals = table.cell(n, k);
                let len = if s.mode == ViewMode::Phase {
                    s.window + s.depth
                } else {
                    vals.len()
                };
                let r = summarize(series(&vals[..len], s.first, s.window, s.depth, &mut buf), s);
                readings.push(r);
                let color = r.color(s);
                for col in [k, n - k] {
                    let offset = 2 * n * size[0] + s.rows - 1 - n + 2 * col;
                    for j in [offset, offset + size[0]] {
                        pixels[j] = color;
                        pixels[j + 1] = color;
                    }
                }
            }
        }
        Self {
            settings: s,
            pixels,
            size,
            readings,
        }
    }
    fn triangle_cell(&self, x: usize, y: usize) -> Option<(usize, usize)> {
        if self.settings.mode == ViewMode::Slice || y >= 2 * self.settings.rows {
            return None;
        }
        let n = y / 2;
        let k = x.checked_sub(self.settings.rows - 1 - n)? / 2;
        (k <= n).then_some((n, k))
    }
    fn inspect(&self, x: usize, y: usize) -> Option<String> {
        let s = self.settings;
        let (where_, r) = if s.mode == ViewMode::Slice {
            let [n, k, m, d] = s.slice_point(x, y)?;
            (format!("C({n},{k}) · m {m} · depth {d}"), self.readings[y * SIDE + x])
        } else {
            let (n, k) = self.triangle_cell(x, y)?;
            (format!("C({n},{k})"), self.readings[index(n, k)])
        };
        let text = match s.mode {
            ViewMode::Phase | ViewMode::Slice | ViewMode::Resonance => {
                if r.phase.weight == 0. {
                    "cancelled".into()
                } else {
                    format!("{:.6} turns · strength {:.5}", r.phase.angle, r.phase.weight)
                }
            }
            _ => format!("{:.3}%", 100. * r.value),
        };
        Some(format!("{where_}   {text}"))
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Motion {
    Slide,
    Start,
    End,
    Depth,
}
pub(crate) struct RangeView {
    s: Settings,
    motion: Motion,
    next: Option<Instant>,
    ms: u64,
    job: Option<std::thread::JoinHandle<Frame>>,
    shown: Option<(Frame, egui::TextureHandle)>,
    zoom: f32,
    pan: Vec2,
    message: String,
}
impl Default for RangeView {
    fn default() -> Self {
        Self {
            s: Settings::default(),
            motion: Motion::Slide,
            next: None,
            ms: 240,
            job: None,
            shown: None,
            zoom: 1.,
            pan: Vec2::ZERO,
            message: String::new(),
        }
    }
}
impl RangeView {
    pub fn pause(&mut self) {
        self.next = None;
    }
    fn ready(&self) -> bool {
        self.shown.as_ref().is_some_and(|(f, _)| f.settings == self.s)
    }
    fn step(&mut self, delta: i32) {
        let s = &mut self.s;
        let cycle = |value: usize, lo: usize, hi: usize| {
            lo + ((value - lo) as i32 + delta).rem_euclid((hi - lo + 1) as i32) as usize
        };
        let old = s.first;
        let min_width = s.window + s.depth;
        match self.motion {
            Motion::Slide => {
                let w = s.width();
                s.first = cycle(s.first, 2, LIMIT + 1 - w);
                s.last = s.first + w - 1;
            }
            Motion::Start => s.first = cycle(s.first, (s.last + 1).saturating_sub(WIDTH).max(2), s.last + 1 - min_width),
            Motion::End => s.last = cycle(s.last, s.first + min_width - 1, (s.first + WIDTH - 1).min(LIMIT)),
            Motion::Depth => s.depth = cycle(s.depth, 0, s.max_depth()),
        }
        if s.mode == ViewMode::Slice && self.motion == Motion::Slide {
            s.plane[2][0] += s.first as i32 - old as i32;
        }
    }
    fn slice_preset(&mut self, oblique: bool) {
        let s = &mut self.s;
        let d = s.max_depth() as i32;
        let h = s.rows as i32 - 1;
        let span = (s.width() - s.window) as i32 - d;
        s.plane = if oblique {
            [[0, 0, h], [0, 0, h / 2], [s.first as i32, span, 0], [0, 0, d]]
        } else {
            [
                [s.rows as i32 / 2, 0, 0],
                [s.rows as i32 / 4, 0, 0],
                [s.first as i32, span, 0],
                [0, 0, d],
            ]
        };
    }
    pub fn controls(&mut self, ui: &mut egui::Ui, dir: &str) {
        let old = self.s;
        ui.separator();
        use ViewMode::*;
        ui.horizontal_wrapped(|ui| {
            for (mode, name) in [
                (Phase, "Interference"),
                (Resonance, "Resonance"),
                (Slice, "4D slice"),
                (Zeros, "Zeros"),
                (Dwell, "Dwell"),
                (Turns, "Reversals"),
            ] {
                ui.selectable_value(&mut self.s.mode, mode, name);
            }
        });
        if old.mode != self.s.mode {
            self.pause();
            self.zoom = 1.;
            self.pan = Vec2::ZERO;
            if self.s.mode == Slice {
                self.slice_preset(false);
                self.motion = Motion::Slide;
            }
        }
        section(ui, "Moduli", |ui| {
            let s = &mut self.s;
            ui.horizontal(|ui| {
                weak(ui, "From");
                mono_drag(ui, &mut s.first, 2..=LIMIT, 0.2);
                weak(ui, "to");
                mono_drag(ui, &mut s.last, 2..=LIMIT, 0.2);
                weak(ui, "rows");
                mono_drag(ui, &mut s.rows, 4..=256, 0.2);
            });
            s.normalize();
            ui.horizontal(|ui| {
                weak(ui, "Average first");
                let max = 64.min(s.width());
                mono_drag(ui, &mut s.window, 1..=max, 0.1)
                    .on_hover_text("Sliding circular mean across this many moduli. Set to 1 for raw phases.");
                weak(ui, "mods");
            });
            s.normalize();
            if s.mode != Slice {
                let max = s.max_depth();
                ui.add(egui::Slider::new(&mut s.depth, 0..=max).text("Depth"));
                let count = s.width() - s.window + 1 - s.depth;
                if s.mode == Phase {
                    mono_line(
                        ui,
                        &format!("First sample · m {} to {}", s.first, s.first + s.depth + s.window - 1),
                    );
                } else {
                    mono_line(ui, &format!("{count} samples · {} moduli", s.width()));
                }
                note(
                    ui,
                    "0 uses each phase. 1 subtracts neighbors. Higher depths repeat the subtraction.",
                );
            }
        });
        if self.s.mode != Slice {
            note(ui, "Click a cell to see it across moduli and depths.");
        }
        let mode = self.s.mode;
        if mode == Dwell {
            ui.add(egui::Slider::new(&mut self.s.target, 0.0..=1.0).text("Target turn"));
            ui.add(egui::Slider::new(&mut self.s.radius, 0.001..=0.5).text("± turns"));
        }
        let explanation = match mode {
        Resonance=>"Hue gives the mean direction. Bright cells agree across the range. Opposing phases cancel to black.",
        Phase=>"Hue shows the first phase at this depth. Slide the range to follow it.",
        Zeros if self.s.depth==0 && self.s.window==1=>"Brightness shows the fraction of moduli dividing each entry exactly.",
        Zeros=>"Brightness shows the fraction of phases within 10⁻¹² turns of zero.",
        Dwell=>"Brightness shows time spent within the chosen distance of the target on the color wheel.",
        Turns=>"Brightness shows how often consecutive moves reverse around the circle. Ties and half-turns break a run.",
        Slice=>"Each pixel samples one phase. Set the top left and how far each coordinate changes across and down. Blank areas fall outside the data.",
        };
        note(ui, explanation);
        if matches!(mode, Phase | Resonance | Slice | Dwell) {
            let (r, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 12.), Sense::hover());
            let x = |t: f32| r.left() + r.width() * t;
            for i in 0..96 {
                let color = crate::range::Phase {
                    angle: i as f64 / 96.,
                    weight: 1.,
                }
                .color();
                ui.painter().rect_filled(
                    Rect::from_min_max(
                        Pos2::new(x(i as f32 / 96.), r.top()),
                        Pos2::new(x((i + 1) as f32 / 96.), r.bottom()),
                    ),
                    0.,
                    color,
                );
            }
            if mode == Dwell {
                ui.painter()
                    .vline(x(self.s.target as f32), r.y_range(), egui::Stroke::new(3., Color32::WHITE));
            }
            note(ui, "0 to 1 turn · hover the image for values");
        }
        if mode == Slice {
            ui.horizontal(|ui| {
                if ui.button("Mod × depth").clicked() {
                    self.slice_preset(false);
                }
                if ui.button("Tilt through rows").clicked() {
                    self.slice_preset(true);
                }
            });
            egui::Grid::new("plane").min_col_width(38.).show(ui, |ui| {
                for h in ["", "Start", "Across", "Down"] {
                    weak(ui, h);
                }
                ui.end_row();
                for (i, label) in ["row", "cell k", "mod", "depth"].iter().enumerate() {
                    weak(ui, *label);
                    for v in &mut self.s.plane[i] {
                        mono_drag(ui, v, -8192..=8192, 0.2);
                    }
                    ui.end_row();
                }
            });
        }
        section(ui, "Animate", |ui| {
            ui.horizontal_wrapped(|ui| {
                for (motion, name) in [
                    (Motion::Slide, "Slide"),
                    (Motion::Start, "Start"),
                    (Motion::End, "End"),
                    (Motion::Depth, "Depth"),
                ] {
                    if mode != Slice || motion == Motion::Slide {
                        ui.selectable_value(&mut self.motion, motion, name);
                    }
                }
            });
            let mut toggle = false;
            if !ui.ctx().egui_wants_keyboard_input() {
                let (l, r, space) = ui.input(|i| {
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
                toggle = space;
            }
            ui.horizontal(|ui| {
                if ui.button("◀").clicked() {
                    self.pause();
                    self.step(-1);
                }
                toggle |= ui.button(if self.next.is_some() { "Pause" } else { "Play" }).clicked();
                if ui.button("▶").clicked() {
                    self.pause();
                    self.step(1);
                }
                mono_drag(ui, &mut self.ms, 40..=5000, 1.);
                weak(ui, "ms");
            });
            if toggle {
                self.next = if self.next.is_some() { None } else { Some(Instant::now()) };
            }
            if let Some(t) = self.next {
                let now = Instant::now();
                if self.ready() && now >= t {
                    self.step(1);
                    self.next = Some(now + Duration::from_millis(self.ms));
                }
                if self.ready() {
                    ui.ctx().request_repaint_after(t.saturating_duration_since(now));
                }
            }
        });
        if self.s != old {
            self.message.clear();
        }
        ui.horizontal(|ui| {
            if ui.button("Fit").clicked() {
                self.zoom = 1.;
                self.pan = Vec2::ZERO;
            }
            if ui.add_enabled(self.ready(), egui::Button::new("Save range PNG")).clicked() {
                let frame = &self.shown.as_ref().unwrap().0;
                let bytes: Vec<_> = frame.pixels.iter().flat_map(|p| p.to_array()).collect();
                let s = self.s;
                let name = format!("range_{:?}_{}-{}_d{}_w{}", s.mode, s.first, s.last, s.depth, s.window);
                let path = (0..)
                    .map(|i| PathBuf::from(dir).join(format!("{name}_{i}.png")))
                    .find(|p| !p.exists())
                    .unwrap();
                self.message = match export::write_png(&path, frame.size[0] as u32, frame.size[1] as u32, &bytes) {
                    Ok(()) => format!("Saved {}", path.display()),
                    Err(e) => e.to_string(),
                };
            }
        });
        note(ui, "Drag to pan · scroll to zoom · Space to play");
        if !self.message.is_empty() {
            mono_note(ui, &self.message);
        }
    }
    pub fn draw(&mut self, ui: &mut egui::Ui) {
        if self.job.as_ref().is_some_and(|j| j.is_finished()) {
            match self.job.take().unwrap().join() {
                Ok(f) if f.settings == self.s => {
                    let img = egui::ColorImage::new(f.size, f.pixels.clone());
                    let tex = ui.ctx().load_texture("Modulus range", img, egui::TextureOptions::NEAREST);
                    self.shown = Some((f, tex));
                    ui.ctx().request_repaint();
                }
                Err(_) => {
                    self.pause();
                    self.message = "Calculation failed".into();
                    return;
                }
                _ => {}
            }
        }
        let rect = ui.available_rect_before_wrap();
        let mut area = rect.shrink(10.);
        area.max.y -= 30.;
        if !self.ready() {
            if self.job.is_none() {
                let s = self.s;
                self.job = Some(std::thread::spawn(move || Frame::compute(s)));
            }
            ui.ctx().request_repaint_after(Duration::from_millis(12));
        }
        let size = area.width().min(area.height());
        if size < 2. {
            return;
        }
        let mut status = "Calculating…".to_string();
        if let Some((frame, tex)) = &self.shown {
            let response = ui.allocate_rect(area, Sense::click_and_drag());
            if response.double_clicked() {
                self.zoom = 1.;
                self.pan = Vec2::ZERO;
            }
            if response.dragged() {
                self.pan += response.drag_delta();
            }
            if let Some(pos) = response.hover_pos() {
                let factor = ui.input(|i| (0.003 * i.smooth_scroll_delta.y).exp() * i.zoom_delta());
                let z = (self.zoom * factor).clamp(1., 64.);
                let pivot = pos - area.center();
                self.pan = pivot - (pivot - self.pan) * (z / self.zoom);
                self.zoom = z;
            }
            let bound = Vec2::splat(size * (self.zoom - 1.) / 2.);
            self.pan = self.pan.clamp(-bound, bound);
            let board = Rect::from_center_size(area.center() + self.pan, Vec2::splat(size * self.zoom));
            ui.painter_at(area).image(
                tex.id(),
                board,
                Rect::from_min_max(Pos2::ZERO, Pos2::new(1., 1.)),
                Color32::WHITE,
            );
            if self.ready() {
                let s = self.s;
                status = format!("{:?}   ·   m {}–{}   ·   {} rows", s.mode, s.first, s.last, s.rows);
                if let Some(p) = response.hover_pos().filter(|p| board.contains(*p)) {
                    let v = (p - board.min) / board.width() * frame.size[0] as f32;
                    let last = frame.size[0] - 1;
                    let (x, y) = ((v.x as usize).min(last), (v.y as usize).min(last));
                    if let Some(t) = frame.inspect(x, y) {
                        status = t;
                    }
                    if response.clicked() {
                        if let Some((n, k)) = frame.triangle_cell(x, y) {
                            self.pause();
                            self.s.mode = ViewMode::Slice;
                            self.motion = Motion::Slide;
                            self.slice_preset(false);
                            self.s.plane[0][0] = n as i32;
                            self.s.plane[1][0] = k as i32;
                            self.zoom = 1.;
                            self.pan = Vec2::ZERO;
                            self.message.clear();
                            ui.ctx().request_repaint();
                        }
                    }
                }
            }
        }
        ui.painter().text(
            rect.center_bottom() - Vec2::new(0., 18.),
            Align2::CENTER_CENTER,
            status,
            FontId::monospace(13.),
            Color32::LIGHT_GRAY,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn check(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-10, "{a} vs {b}");
    }
    #[test]
    fn exact_rows_and_closed_form_differences() {
        let s = Settings {
            rows: 34,
            first: 2,
            last: 38,
            ..Settings::default()
        };
        let table = Table::new(s);
        for n in 0..s.rows {
            for k in 0..=n {
                let c = math::binom_exact(n as u32, k as u32).unwrap();
                let values = table.cell(n, k);
                for (i, &v) in values.iter().enumerate() {
                    assert_eq!(v as u128, c % (2 + i as u128));
                }
                for d in 0..=DEPTH {
                    let mut buf = [Phase::default(); 64];
                    for (i, p) in series(values, 2, 1, d, &mut buf).iter().enumerate() {
                        let m = (2 + i) as u128;
                        let denom = (m..=m + d as u128).product::<u128>();
                        let numer = c * (1..=d as u128).product::<u128>();
                        check(signed(p.angle - (numer % denom) as f64 / denom as f64), 0.);
                    }
                }
            }
        }
    }
    #[test]
    fn moving_means_wrap_and_cancel() {
        let mut buf = [Phase::default(); 6];
        let p = series(&[1, 0, 1, 2], 2, 2, 0, &mut buf);
        check(p[0].weight, 0.);
        check(p[1].angle, 0.125);
        check(p[2].angle, 0.325);
        let p = series(&[1, 0, 1, 2], 2, 2, 1, &mut buf);
        check(p[0].weight, 0.);
        check(p[1].angle, 0.8);
    }
    #[test]
    fn exposures_use_circular_distance() {
        let input = [0.95, 0.0, 0.2, 0.1].map(|angle| Phase { angle, weight: 1. });
        let mut s = Settings {
            mode: ViewMode::Dwell,
            target: 0.,
            radius: 0.06,
            ..Settings::default()
        };
        check(summarize(&input, s).value, 0.5);
        s.mode = ViewMode::Zeros;
        check(summarize(&input, s).value, 0.25);
        s.mode = ViewMode::Turns;
        check(summarize(&input, s).value, 0.5);
        s.mode = ViewMode::Resonance;
        check(
            summarize(&[Phase { angle: 0., weight: 1. }, Phase { angle: 0.5, weight: 1. }], s)
                .phase
                .weight,
            0.,
        );
    }
    #[test]
    fn cell_pick_matches_triangle_and_padding() {
        let f = Frame::compute(Settings {
            rows: 10,
            ..Settings::default()
        });
        assert_eq!(f.triangle_cell(0, 0), None);
        assert_eq!(f.triangle_cell(9, 0), Some((0, 0)));
        assert_eq!(f.triangle_cell(19, 19), Some((9, 9)));
        assert_eq!(f.triangle_cell(11, 8), Some((4, 3)));
    }
    #[test]
    fn slices_match_individual_phases_and_clip() {
        let mut r = RangeView::default();
        r.s.mode = ViewMode::Slice;
        r.s.rows = 16;
        r.slice_preset(false);
        assert_eq!(r.s.slice_point(255, 255), Some([8, 4, 57, 8]));
        let f = Frame::compute(r.s);
        let first = f.readings[0].phase;
        check(first.angle, 0.);
        let q = f.readings[32 * SIDE].phase;
        check(q.angle, 70.0_f64.rem_euclid(6.) / 6.);
        r.s.plane[1][0] = 9;
        assert_eq!(r.s.slice_point(0, 0), None);
    }
    #[test]
    fn animation_bounds() {
        let mut r = RangeView::default();
        for motion in [Motion::Start, Motion::End, Motion::Slide, Motion::Depth] {
            r.motion = motion;
            for _ in 0..5000 {
                r.step(-1);
                let s = r.s;
                r.s.normalize();
                assert_eq!(s, r.s);
                assert!(s.first >= 2 && s.last <= LIMIT);
            }
        }
    }
    #[test]
    fn range_panel_renders_at_desktop_size() {
        let ctx = egui::Context::default();
        setup_style(&ctx);
        let mut model = Model::new();
        model.tab = PanelTab::Range;
        for mode in [ViewMode::Resonance, ViewMode::Dwell, ViewMode::Slice] {
            model.range.s.mode = mode;
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1280., 800.))),
                ..Default::default()
            };
            let mut out = ctx.run_ui(input, |ui| {
                egui::Panel::left("panel").exact_size(PANEL_W).show(ui, |ui| {
                    panel_ui(ui, &mut model, (980, 800));
                    assert!(ui.min_rect().width() <= PANEL_W, "{:?}", ui.min_rect());
                });
            });
            out.textures_delta.clear();
        }
    }
}
