//! Fixed navigation and independent scroll positions for the explorer tools.

use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum PanelTab {
    Explore,
    Range,
    Layers,
    Tools,
    Proofs,
    Export,
}

impl PanelTab {
    pub(crate) fn independent(self) -> bool {
        matches!(self, Self::Proofs | Self::Range)
    }
}

pub(crate) fn panel_ui(ui: &mut egui::Ui, model: &mut Model, canvas_px: (u32, u32)) {
    ui.set_max_width(PANEL_W - 24.0);
    ui.spacing_mut().item_spacing = Vec2::new(6.0, 5.0);
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new("Pascal explorer").size(15.0).strong());
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.small_button("Reset").on_hover_text("Every setting back to its default (the export folder stays)").clicked() {
                model.reset(canvas_px.0 as f64, canvas_px.1 as f64);
            }
        });
    });
    ui.horizontal(|ui| {
        ui.spacing_mut().button_padding.x = 2.0;
        ui.spacing_mut().item_spacing.x = 3.0;
        ui.selectable_value(&mut model.tab, PanelTab::Explore, "Explore");
        if ui.selectable_value(&mut model.tab, PanelTab::Range, "Range").clicked() {
            model.sweep.playing = false;
        }
        ui.selectable_value(&mut model.tab, PanelTab::Layers, "Layers");
        ui.selectable_value(&mut model.tab, PanelTab::Tools, "Tools");
        if ui.selectable_value(&mut model.tab, PanelTab::Proofs, "Proofs").clicked() {
            model.sweep.playing = false;
        }
        ui.selectable_value(&mut model.tab, PanelTab::Export, "Export");
    });
    if model.tab != PanelTab::Range { model.range.pause(); }
    if model.tab != PanelTab::Proofs {
        model.proofs.pause();
    }
    model.offset_editing = false;
    egui::ScrollArea::vertical().id_salt(model.tab).auto_shrink([false, false]).show(ui, |ui| {
        match model.tab {
            PanelTab::Explore => explore(ui, model, canvas_px),
            PanelTab::Range => model.range.controls(ui, &model.export_dir),
            PanelTab::Layers => layers(ui, model),
            PanelTab::Tools => tools(ui, model),
            PanelTab::Proofs => model.proofs.controls(ui, &model.export_dir),
            PanelTab::Export => export_panel(ui, model, canvas_px),
        }
    });
}

fn explore(ui: &mut egui::Ui, model: &mut Model, canvas_px: (u32, u32)) {
    note(ui, "Drag to pan · scroll to zoom · hover to inspect");
    note(ui, "← → change modulus · Space plays the sweep");
    section(ui, "Modulus", |ui| {
        ui.horizontal(|ui| {
            weak(ui, "m");
            let resp = ui.add(egui::TextEdit::singleline(&mut model.m_text).font(FontId::monospace(12.0)).desired_width(90.0));
            if resp.gained_focus() {
                model.sweep.playing = false;
                model.invalid_modulus = false;
            }
            if resp.lost_focus() || (resp.has_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter))) {
                let text = model.m_text.clone();
                model.invalid_modulus = !model.goto_text(&text);
                if model.invalid_modulus {
                    model.m_text = model.mu_text();
                }
            }
            if ui.add(egui::Button::new("◀").small()).on_hover_text("One step back in the selection mode (←)").clicked() {
                model.step(-1);
            }
            if ui.add(egui::Button::new("▶").small()).on_hover_text("One step forward in the selection mode (→)").clicked() {
                model.step(1);
            }
        });
        if model.invalid_modulus {
            note(ui, "Enter a positive modulus such as 7, 10.5 or 3/2.");
        }
        let mut m = model.m;
        ui.spacing_mut().slider_width = ui.available_width() - 8.0;
        let slider = ui.add(egui::Slider::new(&mut m, 1..=MOD_CAP).logarithmic(true).show_value(false));
        if slider.drag_started() || slider.changed() {
            model.sweep.playing = false;
        }
        if slider.changed() {
            model.goto(m as i64);
        }
        let fs = &model.modulus.factors.iter().map(|t| t.f).collect::<Vec<_>>();
        let md = &model.modulus;
        let info = if let Some((b, t)) = &model.morph {
            format!("μ = {}: morph {} → {}, {:.0}%", model.mu_text(), model.m, b.m, t * 100.0)
        } else if model.rounded {
            format!("μ ≈ {} (numerator past {}): drawn as {}", model.mu_text(), group(MOD_CAP as u64), md.label())
        } else if md.is_decimal() {
            let label = md.label();
            let frac = if label.contains('/') { String::new() } else { format!(" = {}/{}", md.m, md.q) };
            format!("μ = {label}{frac}{}", if md.is_prime() { " · super prime" } else { "" })
        } else if md.is_one() {
            "mod 1: every residue is 0".to_string()
        } else if md.is_prime() {
            format!("{} is prime", model.m)
        } else {
            format!("{} = {}", model.m, math::factor_string(fs))
        };
        // one fixed line, so nothing below moves while the modulus changes
        mono_line(ui, &info).on_hover_text("Zeros are where every prime-power factor of m divides C(n,k); the CRT layer shows which ones do.");
    });

    section(ui, "View", |ui| {
        ui.horizontal(|ui| {
            weak(ui, "rows");
            let shown = model.fit_rows.round() as u32;
            let mut rows = shown;
            let tip = if model.link_rows { "Linked to the modulus: a new row count moves m to rows ÷ factor" } else { "Rows to fit" };
            // while linked a typed count moves the modulus, so apply it once, on Enter or
            // focus loss (each keystroke would snap and rewrite the text being typed)
            let resp = mono_drag_with(ui, &mut rows, 2..=1_000_000_000u32, 1.0, !model.link_rows).on_hover_text(tip);
            // a deferred field reports changed() for every keystroke of its text; act on
            // the number only
            if resp.changed() && rows != shown {
                model.canvas = (canvas_px.0 as f64, canvas_px.1 as f64);
                model.set_rows(rows.max(2) as f64);
            }
            if ui.button("Fullscreen").on_hover_text("F11 to toggle, Esc to return").clicked() {
                model.fullscreen = true;
            }
        });
        if let Some((a, b)) = model.shown_rows(canvas_px.1 as f64) {
            mono_line(ui, &format!("rows {}–{} · {:.3} px/cell", group(a as u64), group(b as u64), model.view.ppc));
        }
        ui.checkbox(&mut model.show_numbers, "numbers when zoomed in");
    });
    section(ui, "Color", |ui| {
        ui.horizontal(|ui| {
            weak(ui, "palette");
            let mut s = model.scheme;
            egui::ComboBox::from_id_salt("scheme").selected_text(s.label()).show_ui(ui, |ui| {
                for sc in Scheme::ALL {
                    ui.selectable_value(&mut s, sc, sc.label());
                }
            });
            model.set_scheme(s);
        });
        let preset = model.layers.preset();
        let mut pick = preset;
        ui.radio_value(&mut pick, Some(Preset::Residue), "Color by remainder");
        ui.radio_value(&mut pick, Some(Preset::Mask), "Zero / nonzero mask");
        ui.radio_value(&mut pick, Some(Preset::Valuation), "Prime power heatmap")
            .on_hover_text("Kummer valuation: how many times the smallest prime factor of m divides each entry");
        if pick != preset {
            match pick {
                Some(Preset::Residue) => model.layers.preset_residue(),
                Some(Preset::Mask) => model.layers.preset_mask(),
                Some(Preset::Valuation) => model.layers.preset_valuation(),
                None => {}
            }
        }
        if pick.is_none() {
            note(ui, "Custom layers active. Choosing a preset replaces them.");
        } else if pick == Some(Preset::Residue) {
            if !model.modulus.is_decimal() && model.morph.is_none() {
                residue_key(ui, model);
            } else {
                note(ui, "Fraction colors follow the setting below.");
            }
        }
        ui.horizontal(|ui| {
            weak(ui, "offset");
            let r = mono_drag(ui, &mut model.style.offset, -1.0..=1.0, 0.005).on_hover_text("Fractional color offset: moves every residue color this far along the palette, wrapping around (0 and spectral's 1 stay)");
            model.offset_editing = r.has_focus() || r.dragged();
            let playing = model.offset_playing;
            let tip = if playing { "Stop cycling the offset" } else { "Cycle the offset: it turns round and round, one full turn per period, as long as this is on" };
            if ui.add(egui::Button::new(if playing { "❚❚" } else { "▶" }).small().selected(playing)).on_hover_text(tip).clicked() {
                model.offset_playing = !playing;
            }
            mono_drag(ui, &mut model.offset_period, 0.1..=120.0, 0.05).on_hover_text("Seconds per full turn of the cycling offset");
            weak(ui, "s / turn");
        });
        ui.horizontal(|ui| {
            ui.checkbox(&mut model.style.outlines, "outlines").on_hover_text("A faint outline around each cell once cells are a few pixels wide");
            ui.checkbox(&mut model.style.glow, "glow").on_hover_text("A soft halo around zero cells — where m divides C(n,k) — once cells are a few pixels wide");
        });
        ui.horizontal(|ui| {
            weak(ui, "fractions by");
            let fc = &mut model.frac_colors;
            egui::ComboBox::from_id_salt("frac colors").width(70.0).selected_text(fc.label()).show_ui(ui, |ui| {
                for x in FracColors::ALL {
                    ui.selectable_value(fc, x, x.label()).on_hover_text(x.tip());
                }
            }).response.on_hover_text(fc.tip());
        });
    });

    ui.collapsing("Row linking and sampling", |ui| {
        ui.horizontal(|ui| {
            let mut on = model.link_rows;
            let resp = ui.checkbox(&mut on, "rows follow m").on_hover_text("Parent the rows to the modulus: rows = m × factor, refitted whenever m changes (typed, stepped or swept). With the link on, editing rows or ↑/↓ moves the modulus instead.");
            if resp.changed() {
                model.link_rows = on;
                model.apply_link();
            }
            weak(ui, "×");
            let f = ui.add_enabled_ui(model.link_rows, |ui| mono_drag(ui, &mut model.link_factor, 0.01..=1000.0, 0.01).on_hover_text("rows = m × this")).inner;
            if f.changed() {
                model.apply_link();
            }
        });
        ui.add_enabled_ui(model.link_rows, |ui| {
            ui.checkbox(&mut model.link_hold_sweep, "hold rows while sweeping").on_hover_text("Play or frame-step the sweep (|◀ ▶|) without the row count following the modulus; typed moduli, ◀ ▶ and the arrow keys still move the rows");
        });
        ui.horizontal(|ui| {
            weak(ui, "supersample");
            egui::ComboBox::from_id_salt("ss").selected_text(match model.ss {
                1 => "off",
                2 => "2 × 2",
                _ => "3 × 3",
            }).show_ui(ui, |ui| {
                ui.selectable_value(&mut model.ss, 1, "off");
                ui.selectable_value(&mut model.ss, 2, "2 × 2");
                ui.selectable_value(&mut model.ss, 3, "3 × 3");
            });
        });
        note(ui, "When cells are smaller than a pixel, each pixel averages this many samples. Zoomed in, cells stay crisp.");
    });
}

/// Use the same palette lookup as the renderer. Sample large moduli from end to end.
fn residue_key(ui: &mut egui::Ui, model: &Model) {
    let m = model.modulus.m;
    let count = m.min(12);
    let map = model.palette.level_map(m, model.style.offset);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 22.0), Sense::hover());
    let width = rect.width() / count as f32;
    for i in 0..count {
        let r = (i as u64 * (m - 1) as u64 / (count - 1).max(1) as u64) as u32;
        let [red, green, blue] = model.palette.residue_color_mapped(r, m, &map);
        let left = rect.left() + width * i as f32;
        let cell = Rect::from_min_size(Pos2::new(left, rect.top()), Vec2::new(width - 1.0, rect.height()));
        ui.painter().rect_filled(cell, 2.0, Color32::from_rgb(red, green, blue));
        if m <= 12 {
            let luma = 299 * red as u32 + 587 * green as u32 + 114 * blue as u32;
            let ink = if luma > 135_000 { Color32::BLACK } else { Color32::WHITE };
            ui.painter().text(cell.center(), Align2::CENTER_CENTER, r.to_string(), FontId::monospace(12.0), ink);
        }
        ui.interact(cell, ui.id().with(("remainder", i)), Sense::hover())
            .on_hover_text(format!("Remainder {r} mod {m}"));
    }
}

fn tools(ui: &mut egui::Ui, model: &mut Model) {
    section(ui, "Row wave", |ui| {
        ui.horizontal(|ui| {
            let mut on = model.wave.visible();
            if ui.checkbox(&mut on, "wave overlay").on_hover_text("Show or hide the modular wave (W)").changed() {
                model.wave.set_visible(on);
            }
            if !on {
                return;
            }
            let corner = &mut model.wave.config.corner;
            egui::ComboBox::from_id_salt("wave corner").selected_text(corner.label()).show_ui(ui, |ui| {
                for c in Corner::ALL {
                    ui.selectable_value(corner, c, c.label());
                }
            });
        });
        if !model.wave.visible() {
            note(ui, "Press W to graph a row. Click a cell to pin it.");
            return;
        }
        ui.horizontal(|ui| {
            weak(ui, "scroll");
            mono_drag(ui, &mut model.wave.config.scroll, -3.0..=3.0, 0.01).on_hover_text("The wave slides sideways at this many rad/s of θ (negative: to the left); 0 holds it still");
            weak(ui, "rad/s");
            ui.checkbox(&mut model.wave.config.fill, "fill");
            if let Some(n) = model.pinned_row {
                if ui.small_button(format!("unpin {}", group(n as u64))).on_hover_text("Back to the hovered / last visible row (Esc)").clicked() {
                    model.pinned_row = None;
                }
            }
        });
        ui.horizontal(|ui| {
            ui.checkbox(&mut model.wave.config.smooth, "smooth").on_hover_text("Ease from one wave to the next; off snaps straight to the new one");
            match model.wave_select {
                WaveSelect::Off => {
                    if ui.small_button("select rows").on_hover_text("Average the waves of whole rows: click a cell in the first row (red mark), then one in the last row (blue mark); every cell of those rows and the rows between counts").clicked() {
                        model.wave_select = WaveSelect::PickStart;
                    }
                }
                WaveSelect::PickStart | WaveSelect::PickEnd(_) => {
                    if ui.small_button("cancel").on_hover_text("Stop picking cells (Esc)").clicked() {
                        model.wave_select = WaveSelect::Off;
                    }
                }
                WaveSelect::Active(..) => {
                    if ui.small_button("clear selection").on_hover_text("Back to the pinned / hovered row (Esc)").clicked() {
                        model.wave_select = WaveSelect::Off;
                    }
                }
            }
        });
        let status = match model.wave_select {
            WaveSelect::Off => format!("row {}", group(model.wave_row as u64)),
            WaveSelect::PickStart => "click the start cell (red)".to_string(),
            WaveSelect::PickEnd((n, k)) => format!("start ({n}, {k}) · click the end cell (blue)"),
            WaveSelect::Active((n1, _), (n2, _)) => {
                let (lo, hi) = (n1.min(n2), n1.max(n2));
                if lo == hi { format!("row {lo}, whole") } else { format!("rows {lo}–{hi}, whole") }
            }
        };
        mono_line(ui, &status);
        wave_rows(ui, model);
        ghost_controls(ui, model);
        note(ui, "Plays one row as w(θ) = Σ (C(n,k) mod m)·cos((n−2k)θ + φ): the row under the pointer, else the last visible row. Click a cell to pin its row; a selection plays the average of every cell of its rows instead.");
    });

    section(ui, "Tetra stack", |ui| tetra_ui::panel(ui, model));
    ui.collapsing("Number theory · RH fences", |ui| rh_fences(ui, model));
}

fn layers(ui: &mut egui::Ui, model: &mut Model) {
    ui.separator();
    note(ui, "Measures produce a 0..1 field per cell and blend together; transforms run on top in a fixed order.");
    ui.horizontal(|ui| {
        weak(ui, "field color");
        ui.selectable_value(&mut model.layers.color_mode, FieldColorMode::MathRamp, "math ramp");
        ui.selectable_value(&mut model.layers.color_mode, FieldColorMode::PaletteBlend, "palette blend");
    });
    note(ui, match model.layers.color_mode {
        FieldColorMode::MathRamp => "The blended field is painted through the palette's ramp.",
        FieldColorMode::PaletteBlend => "Measures light the palette image; transforms run per RGB channel, so a red region ghosts cyan.",
    });
    ui.horizontal(|ui| {
        weak(ui, "blend");
        egui::ComboBox::from_id_salt("blend").selected_text(model.layers.blend.label()).show_ui(ui, |ui| {
            for b in BlendMode::ALL {
                ui.selectable_value(&mut model.layers.blend, b, b.label());
            }
        });
    });
    note(ui, model.layers.blend.note());
    ui.horizontal(|ui| {
        ui.add(egui::TextEdit::singleline(&mut model.layer_search)
            .hint_text("Find a layer…").desired_width(172.0));
        if ui.small_button("Clear").clicked() {
            model.layer_search.clear();
        }
    });
    let query = model.layer_search.trim().to_lowercase();
    let mut last_kind = None;
    for d in REGISTRY {
        if !query.is_empty() && !d.label.to_lowercase().contains(&query)
            && !d.desc.to_lowercase().contains(&query) {
            continue;
        }
        if last_kind != Some(d.kind) {
            last_kind = Some(d.kind);
            if d.kind == Kind::Transform {
                ui.add_space(4.0);
                header(ui, "transforms, in order");
            }
        }
        let mut on = model.layers.is_active(d.id);
        let resp = ui.checkbox(&mut on, egui::RichText::new(d.label).font(FontId::proportional(13.0)));
        if resp.changed() {
            model.layers.set_active(d.id, on);
        }
        resp.on_hover_text(d.desc);
        if on {
            ui.indent(d.id as u8, |ui| {
                ui.set_max_width(ui.available_width());
                if d.id == LayerId::Average {
                    ui.horizontal(|ui| {
                        ui.selectable_value(&mut model.layers.avg_mode, AvgMode::Spatial, "spatial");
                        ui.selectable_value(&mut model.layers.avg_mode, AvgMode::Temporal, "temporal");
                    });
                }
                for p in d.params {
                    ui.horizontal(|ui| {
                        weak(ui, p.label);
                        let mut v = model.layers.param(p.key);
                        if !p.choices.is_empty() {
                            let before = v;
                            egui::ComboBox::from_id_salt(p.key).selected_text(p.choices[v.clamp(0, p.choices.len() as i32 - 1) as usize]).show_ui(ui, |ui| {
                                for (i, c) in p.choices.iter().enumerate() {
                                    ui.selectable_value(&mut v, i as i32, *c);
                                }
                            });
                            if v != before {
                                model.layers.params.insert(p.key, v);
                            }
                            return;
                        }
                        let (lo, hi) = if p.key == "avgAmount" && model.layers.avg_mode == AvgMode::Spatial { (1, 12) } else { (p.min, p.max) };
                        let speed = if p.max > 1000 { 1.0 } else { 0.1 };
                        if mono_drag(ui, &mut v, lo..=hi, speed).changed() {
                            model.layers.params.insert(p.key, v);
                        }
                    });
                }
                note(ui, first_sentence(d.desc));
            });
        }
    }
    if last_kind.is_none() {
        note(ui, "No matching layers. Clear the search to see all.");
    }
}

fn export_panel(ui: &mut egui::Ui, model: &mut Model, canvas_px: (u32, u32)) {
    section(ui, "Export", |ui| {
        ui.horizontal(|ui| {
            if ui.button("Save PNG").on_hover_text("The canvas at its native pixel size, from the same shader as the live view").clicked() {
                model.pending_export = true;
            }
            let rows = model.fit_rows.round().max(1.0) as u32;
            let svg_ok = rows <= export::SVG_MAX_ROWS && model.layers.preset().is_some();
            let tip = format!("Rows 0–{} as vector cells (residue, mask and valuation colorings, up to {} rows; outlines included, glow not)", rows - 1, export::SVG_MAX_ROWS);
            if ui.add_enabled(svg_ok, egui::Button::new("Save SVG")).on_hover_text(tip).on_disabled_hover_text(format!("SVG export draws the residue, mask and valuation colorings of up to {} rows", export::SVG_MAX_ROWS)).clicked() {
                model.pending_svg = Some(rows);
            }
        });
        ui.horizontal(|ui| {
            weak(ui, "folder");
            ui.add(egui::TextEdit::singleline(&mut model.export_dir).font(FontId::monospace(12.0)).desired_width(f32::INFINITY));
        });
        mono_line(ui, &format!("{} × {} px", canvas_px.0, canvas_px.1));
        if !model.export_note.is_empty() {
            mono_note(ui, &model.export_note);
        }
    });
}

/// The three fences at the sweep's position (or the hovered row), each as a bar of its
/// value over its bound, with the session's worst reading and the Robin records met.
fn rh_fences(ui: &mut egui::Ui, model: &mut Model) {
    use pascal::numtheory::{COMPUTE_CAP, E_GAMMA, ROBIN_FROM, SCHOENFELD_FROM};
    ui.horizontal(|ui| {
        weak(ui, "n from");
        let src = &mut model.fences.source;
        ui.selectable_value(src, FenceSource::Sweep, "the sweep").on_hover_text("n is the modulus (a fraction's whole part): sweep and the gauges follow");
        ui.selectable_value(src, FenceSource::Hover, "the hovered row").on_hover_text("n is the row under the pointer (the modulus while nothing is hovered)");
    });
    let n = model.fence_n();
    let f = model.fences.read(n);
    let log = &model.fences;
    mono_line(ui, &format!("n = {}", group(n as u64)));
    let nf = n as f64;
    let gauge = |ui: &mut egui::Ui, i: usize, v: Option<f64>, what: &str, detail: String, missing: String, tip: &str| {
        ui.horizontal(|ui| {
            ui.add_sized([64.0, 18.0], egui::Label::new(egui::RichText::new(what).strong())).on_hover_text(tip);
            match v {
                Some(x) => {
                    let a = x.abs();
                    let color = if a >= 1.0 { Color32::from_rgb(230, 60, 60) } else if a >= 0.8 { Color32::from_rgb(230, 160, 60) } else { Color32::from_rgb(90, 170, 110) };
                    ui.add(egui::ProgressBar::new(a.min(1.0) as f32).desired_width(150.0).fill(color).text(format!("{:.1}%", a * 100.0))).on_hover_text(tip);
                }
                None => {
                    weak(ui, missing);
                }
            }
        });
        if v.is_some() {
            mono_note(ui, &detail);
        }
        if let Some((mx, at)) = log.max[i] {
            mono_note(ui, &format!("session max {:.2}% at n = {}", mx * 100.0, group(at as u64)));
        }
    };
    let bound = nf.sqrt() * nf.ln() / (8.0 * std::f64::consts::PI);
    gauge(
        ui,
        0,
        f.prime,
        "prime",
        format!("π(n) − li(n) = {} − {:.1} = {:+.1} of ±{bound:.1}", f.pi.unwrap_or(0), f.li, f.pi.unwrap_or(0) as f64 - f.li),
        if n > COMPUTE_CAP { format!("π only to {}", group(COMPUTE_CAP as u64)) } else { format!("from n = {SCHOENFELD_FROM}") },
        "Schoenfeld (1976): under the Riemann hypothesis |π(n) − li(n)| < √n·ln n/(8π) for every n ≥ 2657. Below 2657 it fails (101.9% at 2656), which is why it starts there; the tightest point after is 97.2% at n = 2658. Checked for every n up to 10⁷ in the tests.",
    );
    gauge(
        ui,
        1,
        f.mertens,
        "Mertens",
        format!("M(n) = Σμ(k) = {:+} of ±√n = ±{:.1}", f.m.unwrap_or(0), nf.sqrt()),
        if n > COMPUTE_CAP { format!("M only to {}", group(COMPUTE_CAP as u64)) } else { "from n = 2".into() },
        "|M(n)| < √n is the Mertens conjecture, NOT a consequence of the Riemann hypothesis: Odlyzko and te Riele disproved it in 1985 (the first counterexample is unknown and enormous). RH is equivalent to M(n) = O(n^(1/2+ε)). It does hold for every n up to 10¹⁶ (strictly from n = 2), so within this range a crossing would still be a bug.",
    );
    gauge(
        ui,
        2,
        f.robin,
        "Robin",
        format!("σ(n)/(n·ln ln n) = {:.5} of e^γ = {E_GAMMA:.5}{}", f.robin.unwrap_or(0.0) * E_GAMMA, if f.robin_record { "   ★ record" } else { "" }),
        format!("from n = {}", ROBIN_FROM + 1),
        "Robin (1984): σ(n) < e^γ·n·ln ln n for every n > 5040 if and only if the Riemann hypothesis holds (5040 itself is over, at 100.6%). ★ marks a record: a ratio above every earlier n past 5040 (the records run through the colossally abundant numbers).",
    );
    let log = &model.fences;
    if !log.records.is_empty() {
        let shown: Vec<String> = log.records.iter().rev().take(6).map(|&r| group(r as u64)).collect();
        mono_note(ui, &format!("Robin records met: {}{}", shown.join(", "), if log.records.len() > 6 { ", …" } else { "" }));
    }
    if !log.crossings.is_empty() {
        let (i, at, v) = log.crossings[log.crossings.len() - 1];
        ui.colored_label(Color32::from_rgb(230, 60, 60), format!("{} fence crossed at n = {} ({:.2}%): a bug", ["prime", "Mertens", "Robin"][i], group(at as u64), v * 100.0));
    }
    if ui.small_button("reset the log").on_hover_text("Forget the session's maxima and records").clicked() {
        model.fences.reset();
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn panels_keep_the_image_and_reset_restores_a_clear_canvas() {
        let ctx = egui::Context::default();
        setup_style(&ctx);
        let mut m = Model::new();
        assert!(!m.wave.visible() && !m.tetra.config.tile);
        m.wave.set_visible(true);
        m.tetra.config.tile = true;
        m.layers.set_active(LayerId::Kummer, true);
        let active = m.layers.active.clone();
        m.layer_search = "no matching layer".into();
        for tab in [PanelTab::Tools, PanelTab::Layers, PanelTab::Export, PanelTab::Explore] {
            m.tab = tab;
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0))),
                ..Default::default()
            };
            let mut output = ctx.run_ui(input, |ui| {
                egui::Panel::left("panel").exact_size(PANEL_W).show(ui, |ui| {
                    panel_ui(ui, &mut m, (980, 712));
                });
            });
            output.textures_delta.clear();
            assert_eq!(m.layers.active, active);
        }
        m.reset(980.0, 712.0);
        assert_eq!(m.tab, PanelTab::Explore);
        assert!(m.layer_search.is_empty());
        assert!(!m.wave.visible() && !m.tetra.config.tile);
    }

    #[test]
    fn invalid_entries_preserve_the_last_modulus() {
        let mut m = Model::new();
        assert!(m.goto_text(".5"));
        assert_eq!((m.modulus.m, m.modulus.q), (1, 2));
        for mode in [ModMode::All, ModMode::SuperPrime] {
            m.sweep.mode = mode;
            for text in ["0", "0.000", "-3", "-0.5", "1/0", ".", "NaN", "inf"] {
                assert!(!m.goto_text(text), "{text}");
                assert_eq!((m.modulus.m, m.modulus.q), (1, 2));
            }
        }
    }
}
