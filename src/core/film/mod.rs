// Copyright © 2026 Gyroflow

//! Film simulation: per-stock tone and colour, silver-halide grain and halation, applied to the
//! graded output by a GPU chain after chroma smoothing.
//!
//! The maths is a line-for-line port of Photo360's `film.js` (see
//! `docs/superpowers/specs/2026-10-04-film-handover.md`); `test_vectors.json` holds numbers
//! produced by that file, and the tests below hold the port to them.

pub mod stocks;
pub mod curve;
pub mod noise;
pub mod grain;
pub mod weave;
pub mod dust;

/// The film and camera lens's own blur, σ in µm on the film: a Gaussian MTF reaching 50 % at
/// about 47 lp/mm, a typical system figure for a good lens on colour negative. Smaller gauges
/// enlarge it more, so Super 8 comes out soft while its grain, added after, stays crisp.
pub const SOFTEN_SIGMA_UM: f64 = 4.0;
/// Below this σ in render px the blur would not show; the pass is skipped.
pub const SOFTEN_MIN_PX: f64 = 0.3;
/// Halation keeps its own reference: 0.8 % of the frame on 35 mm (24 mm gate).
pub const HALATION_RADIUS: f64 = 0.008;
pub const HALATION_REF_MM: f64 = 24.0;

/// Halation blur radius (sigma) in output px for a `d` px film-frame short side.
pub fn halation_radius(d: f64, gate_mm: f64) -> f64 { HALATION_RADIUS * d * HALATION_REF_MM / gate_mm }

/// The halation field's downsample factor: its blur sigma `r / f` stays at most 8 texels.
pub fn halo_factor(r: f64) -> u32 {
    if r <= 8.0 { 1 } else { (2f64.powf((r / 8.0).log2().ceil())).min(64.0) as u32 }
}

pub mod params;
pub mod reference;
pub use params::FilmParams;
use params::*;
use stocks::FilmFormat;

#[derive(Clone, Debug, PartialEq)]
pub struct FilmSettings {
    /// `None` = Off.
    pub stock: Option<String>,
    pub format: FilmFormat,
    pub tone: bool,
    pub grain: bool,
    pub halation: bool,
    /// 0..2, 1 = the stock's own grain.
    pub grain_amount: f64,
    /// 0..1.
    pub halation_amount: f64,
    /// 0..1: how much of the stock's tone curve and colour replaces the grade's own.
    pub tone_amount: f64,
    /// Frame wiggle (gate weave); 0..2, 1 = the gauge's own.
    pub weave: bool,
    pub weave_amount: f64,
    /// White dust: specks, hairs, drops; 0..2 scales how often.
    pub dust: bool,
    pub dust_amount: f64,
}
impl Default for FilmSettings {
    fn default() -> Self { Self { stock: None, format: FilmFormat::Mm35, tone: true, grain: true, halation: true, grain_amount: 1.0, halation_amount: 0.5, tone_amount: 0.5,
        weave: false, weave_amount: 1.0, dust: false, dust_amount: 1.0 } }
}
impl FilmSettings {
    pub fn set_param(&mut self, name: &str, v: f64) -> bool {
        if !v.is_finite() { return false; }
        match name {
            "grain_amount" => self.grain_amount = v.clamp(0.0, 2.0),
            "halation_amount" => self.halation_amount = v.clamp(0.0, 1.0),
            "tone_amount" => self.tone_amount = v.clamp(0.0, 1.0),
            "weave_amount" => self.weave_amount = v.clamp(0.0, 2.0),
            "dust_amount" => self.dust_amount = v.clamp(0.0, 2.0),
            _ => return false,
        }
        true
    }
    pub fn set_flag(&mut self, name: &str, v: bool) -> bool {
        match name {
            "tone" => self.tone = v, "grain" => self.grain = v, "halation" => self.halation = v,
            "weave" => self.weave = v, "dust" => self.dust = v,
            _ => return false,
        }
        true
    }
    /// An unknown stock id is Off: a newer project opened in an older build must not crash or guess.
    pub fn set_stock(&mut self, id: &str) { self.stock = stocks::stock(id).map(|s| s.id.to_string()); }
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "stock": self.stock.clone().unwrap_or_else(|| "off".into()),
            "format": self.format.id(),
            "tone": self.tone, "grain": self.grain, "halation": self.halation,
            "grain_amount": self.grain_amount, "halation_amount": self.halation_amount, "tone_amount": self.tone_amount,
            "weave": self.weave, "weave_amount": self.weave_amount, "dust": self.dust, "dust_amount": self.dust_amount,
        })
    }
    /// Missing keys keep their current value; out-of-range values are clamped.
    pub fn apply_json(&mut self, v: &serde_json::Value) {
        if let Some(s) = v.get("stock").and_then(|x| x.as_str()) { self.set_stock(s); }
        if let Some(f) = v.get("format").and_then(|x| x.as_str()).and_then(FilmFormat::from_id) { self.format = f; }
        for k in ["tone", "grain", "halation", "weave", "dust"] { if let Some(b) = v.get(k).and_then(|x| x.as_bool()) { self.set_flag(k, b); } }
        for k in ["grain_amount", "halation_amount", "tone_amount", "weave_amount", "dust_amount"] { if let Some(x) = v.get(k).and_then(|x| x.as_f64()) { self.set_param(k, x); } }
    }
}

/// Everything per-clip the film chain needs; `frame_params` makes one frame's block.
#[derive(Clone, Debug)]
pub struct FilmContext { pub settings: FilmSettings, pub export_short: usize, pub fps: f64, pub seed: u32 }

impl FilmContext {
    /// `None` when the chain would do nothing: stock Off or unknown, or every part off.
    pub fn new(settings: FilmSettings, export_short: usize, fps: f64, file_name: &str) -> Option<Self> {
        let stock = stocks::stock(settings.stock.as_deref()?)?;
        let grain = settings.grain && settings.grain_amount > 0.0;
        let halo = settings.halation && settings.halation_amount > 0.0 && stock.halation.gain > 0.0;
        let tone = settings.tone && settings.tone_amount > 0.0;
        let weave = settings.weave && settings.weave_amount > 0.0;
        let dust = settings.dust && settings.dust_amount > 0.0;
        if !(tone || grain || halo || weave || dust) || export_short == 0 { return None; }
        Some(Self { settings, export_short, fps, seed: noise::fnv1a_utf16(file_name) })
    }

    pub fn weave_on(&self) -> bool { self.settings.weave && self.settings.weave_amount > 0.0 }
    pub fn dust_on(&self) -> bool { self.settings.dust && self.settings.dust_amount > 0.0 }

    /// The frame number grain, wiggle and dust are seeded with.
    fn frame_of(&self, source_timestamp_us: i64) -> u32 {
        (source_timestamp_us as f64 * self.fps / 1_000_000.0).round().max(0.0) as u32
    }
    /// µm of film per pixel of a `buf_w` x `buf_h` buffer: a preview below export size has
    /// coarser pixels.
    fn pitch_um(&self, buf_w: usize, buf_h: usize) -> f64 {
        let d = self.export_short as f64;
        let p = (buf_w.min(buf_h) as f64 / d).min(1.0);
        self.settings.format.gate_short_mm() * 1000.0 / (d * p)
    }

    /// This frame's wiggle for a `buf_w` x `buf_h` buffer, or `None` with wiggle off. Applied to
    /// the main warp (`Weave::apply`) by whoever fills `transform.film`.
    pub fn weave_for(&self, buf_w: usize, buf_h: usize, source_timestamp_us: i64) -> Option<weave::Weave> {
        self.weave_on().then(|| weave::weave(self.seed, self.frame_of(source_timestamp_us), self.fps, self.settings.weave_amount, buf_w, buf_h, self.pitch_um(buf_w, buf_h)))
    }

    /// One frame's parameters for a `buf_w` x `buf_h` buffer. Sizes and stride are filled by the backend.
    pub fn frame_params(&self, buf_w: usize, buf_h: usize, source_timestamp_us: i64, max_value: f32) -> FilmParams {
        let s = &self.settings;
        let stock = stocks::stock(s.stock.as_deref().unwrap_or_default()).expect("FilmContext::new checked the stock");
        let gate = s.format.gate_short_mm();
        let d = self.export_short as f64;
        let p = (buf_w.min(buf_h) as f64 / d).min(1.0);
        let mut fp = FilmParams { max_value, inv_p: (1.0 / p) as f32, ..Default::default() };
        // µm of film per render pixel: the preview's coarser pixels average more grain and blur.
        let pitch_um = self.pitch_um(buf_w, buf_h);

        // The gauge's softness belongs to the film look; wiggle or dust alone leave the image sharp.
        let look = (s.tone && s.tone_amount > 0.0) || (s.grain && s.grain_amount > 0.0) || (s.halation && s.halation_amount > 0.0);
        let soft = SOFTEN_SIGMA_UM / pitch_um;
        if look && soft >= SOFTEN_MIN_PX {
            fp.flags |= FLAG_SOFTEN;
            fp.soft_sigma = soft as f32;
            fp.soft_radius = ((3.0 * soft).ceil() as i32).clamp(1, grain::MAX_KERNEL_RADIUS as i32);
        }

        if s.tone && s.tone_amount > 0.0 {
            fp.flags |= FLAG_TONE;
            let t = s.tone_amount.clamp(0.0, 1.0);
            fp.tone_mix = t as f32;
            let fit = curve::fit_curve(stock);
            fp.fit_b = fit.b as f32; fp.fit_s = fit.s as f32; fp.fit_umin_a = fit.u_min_a as f32;
            for i in 0..3 {
                let l = &stock.layers[i];
                let range = l.u_max - l.u_min;
                fp.log_e0[i] = l.log_e0 as f32; fp.k[i] = (4.0 * l.gamma / range) as f32;
                fp.u_min[i] = l.u_min as f32; fp.range[i] = range as f32;
                for j in 0..3 {
                    fp.sens[i][j] = stock.sensitivity[i * 3 + j] as f32;
                    // Crosstalk fades to identity with the tone amount, like the curve.
                    let id = if i == j { 1.0 } else { 0.0 };
                    fp.cross[i][j] = (id + t * (stock.crosstalk[i * 3 + j] - id)) as f32;
                }
            }
        }
        if stock.bw {
            // B&W stays monochrome whatever the tone settings: the kernels take luma with row 0.
            fp.flags |= FLAG_BW;
            for j in 0..3 { fp.sens[0][j] = stock.sensitivity[j] as f32; }
        }
        if s.grain && s.grain_amount > 0.0 {
            fp.flags |= FLAG_GRAIN;
            let g = grain::plan(&stock.film_grain, pitch_um);
            let a = s.grain_amount * g.amplitude;
            fp.grain_sigma = g.clump_sigma as f32;
            fp.grain_radius = g.clump_radius as i32;
            fp.grain_k = (a * grain::CLUMP_SHARE.sqrt() * g.clump_norm) as f32;
            fp.fine_sigma = g.fine_sigma as f32;
            fp.fine_radius = g.fine_radius as i32;
            fp.fine_k = (a * (1.0 - grain::CLUMP_SHARE).sqrt() * g.fine_norm) as f32;
            fp.std_table[..=grain::STD_TABLE].copy_from_slice(&grain::tone_shape(&stock.grain));
            let frame = self.frame_of(source_timestamp_us);
            let ls = noise::layer_seeds(self.seed, frame);
            // The fourth field is the one the colour layers share.
            fp.seeds = [ls[0], ls[1], ls[2], noise::hash4(self.seed, frame, 3, 0x51)];
            fp.grain_common = grain::LAYER_CORRELATION.sqrt() as f32;
            fp.grain_indep = (1.0 - grain::LAYER_CORRELATION).sqrt() as f32;
        }
        if self.dust_on() {
            fp.flags |= FLAG_DUST;
            let m = dust::marks(self.seed, self.frame_of(source_timestamp_us), self.fps, s.dust_amount, buf_w, buf_h, pitch_um);
            fp.dust_count = m.len() as i32;
            for (i, mark) in m.iter().enumerate() { fp.marks[3 * i..3 * i + 3].copy_from_slice(mark); }
        }
        if s.halation && s.halation_amount > 0.0 && stock.halation.gain > 0.0 {
            fp.flags |= FLAG_HALATION;
            let r = halation_radius(d, gate) * p;
            let f = halo_factor(r);
            fp.halo_f = f as i32;
            fp.halo_w = buf_w.div_ceil(f as usize) as i32;
            fp.halo_h = buf_h.div_ceil(f as usize) as i32;
            fp.halo_sigma = (r / f as f64) as f32;
            fp.halo_radius = ((grain::gaussian_kernel(r / f as f64).len() - 1) / 2) as i32;
            fp.halo_strength = (s.halation_amount * stock.halation.gain) as f32;
            fp.halo_tint = [stock.halation.tint[0] as f32, stock.halation.tint[1] as f32, stock.halation.tint[2] as f32, 0.0];
        }
        fp
    }
}

/// The film chain runs on packed RGBA only, in R, G, B order, 8 or 16 bits. By type name rather
/// than `TypeId`: the generic callers (`process_pixels_with_references::<T>`) carry no `'static`
/// bound, and BGRA8 / AYUV16 share these types' OpenCL and wgpu formats, so formats cannot tell.
pub fn supported<T: crate::stabilization::PixelType>() -> bool {
    let n = std::any::type_name::<T>();
    n.ends_with("::RGBA8") || n.ends_with("::RGBA16")
}

/// Test support: a halo grid of factor `f` regardless of the radius the settings give.
#[cfg(test)]
pub(crate) fn force_halo_grid(p: &mut FilmParams, f: i32, w: usize, h: usize) {
    p.flags |= FLAG_HALATION;
    p.halo_f = f;
    p.halo_w = w.div_ceil(f as usize) as i32;
    p.halo_h = h.div_ceil(f as usize) as i32;
    p.halo_sigma = 2.0;
    p.halo_radius = 6;
    if p.halo_strength == 0.0 { p.halo_strength = 1.0; p.halo_tint = [1.0, 0.28, 0.05, 0.0]; }
}

static LAST_SKIP: parking_lot::Mutex<Option<String>> = parking_lot::Mutex::new(None);
/// Why the GPU last skipped a film frame it was asked to render (build failure, unsupported
/// output). Shown in the Film panel; the render itself continues without film.
pub fn set_last_skip(why: String) {
    let mut last = LAST_SKIP.lock();
    // Logged once per reason: the CPU path reports on every frame it renders.
    if last.as_deref() != Some(why.as_str()) { ::log::warn!("Film simulation skipped: {why}"); }
    *last = Some(why);
}
pub fn last_skip() -> Option<String> { LAST_SKIP.lock().clone() }
#[cfg(test)]
pub(crate) fn clear_last_skip() { *LAST_SKIP.lock() = None; }

#[cfg(test)] mod tests_gpu;

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn vectors() -> Value { serde_json::from_str(include_str!("test_vectors.json")).unwrap() }
    fn f(v: &Value) -> f64 { v.as_f64().unwrap() }
    fn u(v: &Value) -> u32 { v.as_u64().unwrap() as u32 }
    fn close(a: f64, b: f64, tol: f64, what: &str) { assert!((a - b).abs() <= tol * b.abs().max(1e-12), "{what}: {a} vs {b}"); }

    #[test]
    fn pcg_and_hash4_match_film_js() {
        let v = vectors();
        for p in v["pcg"].as_array().unwrap() { assert_eq!(noise::pcg(u(&p[0])), u(&p[1]), "pcg({})", p[0]); }
        for p in v["hash4"].as_array().unwrap() {
            let a: Vec<u32> = p[0].as_array().unwrap().iter().map(u).collect();
            assert_eq!(noise::hash4(a[0], a[1], a[2], a[3]), u(&p[1]), "hash4({a:?})");
        }
    }

    #[test]
    fn gaussian_fnv_and_seeds_match_film_js() {
        let v = vectors();
        for p in v["gaussian"].as_array().unwrap() { close(noise::gaussian(u(&p[0])), f(&p[1]), 1e-12, "gaussian"); }
        for p in v["fnv"].as_array().unwrap() { assert_eq!(noise::fnv1a_utf16(p[0].as_str().unwrap()), u(&p[1]), "fnv {}", p[0]); }
        let ls = &v["layer_seeds"][0];
        let want: Vec<u32> = ls[1].as_array().unwrap().iter().map(u).collect();
        assert_eq!(noise::layer_seeds(u(&ls[0]), 0).to_vec(), want);
    }

    #[test]
    fn special_functions_match_film_js() {
        let v = vectors();
        for p in v["inverse_normal"].as_array().unwrap() { close(grain::inverse_normal(f(&p[0])), f(&p[1]), 1e-12, "inverse_normal"); }
        for p in v["i0e"].as_array().unwrap() { close(grain::i0e(f(&p[0])), f(&p[1]), 1e-12, "i0e"); }
        for p in v["kernel_lag_one"].as_array().unwrap() { close(grain::kernel_lag_one(f(&p[0])), f(&p[1]), 1e-12, "kernel_lag_one"); }
        for p in v["quantize"].as_array().unwrap() { close(grain::quantize_scale(f(&p[0])), f(&p[1]), 1e-12, "quantize"); }
        for p in v["halo_factor"].as_array().unwrap() { assert_eq!(halo_factor(f(&p[0])) as f64, f(&p[1]), "halo_factor({})", p[0]); }
    }

    #[test]
    fn grain_model_matches_film_js() {
        for m in vectors()["model"].as_array().unwrap() {
            let s = stocks::stock(m["id"].as_str().unwrap()).unwrap();
            let model = grain::GrainModel::new(s.grain.radius_median_px, s.grain.radius_log_sigma, s.grain.filter_sigma_px).for_render_scale(f(&m["scale"]));
            close(model.filtered_variance(0.1), f(&m["var10"]), 1e-9, "var10");
            close(model.filtered_variance(0.5), f(&m["var50"]), 1e-9, "var50");
            close(model.filtered_variance(0.9), f(&m["var90"]), 1e-9, "var90");
            close(model.lag_one_correlation(0.5), f(&m["lag1"]), 1e-9, "lag1");
        }
    }

    #[test]
    fn grain_setup_matches_film_js() {
        for m in vectors()["setup"].as_array().unwrap() {
            let s = stocks::stock(m["id"].as_str().unwrap()).unwrap();
            let g = grain::grain_setup(&s.grain, f(&m["scale"]), f(&m["z"]));
            close(g.sigma, f(&m["sigma"]), 1e-9, "sigma");
            assert_eq!(g.radius as f64, f(&m["radius"]));
            close(g.norm, f(&m["norm"]), 1e-9, "norm");
            close(g.std[50] as f64, f(&m["std50"]), 1e-6, "std50");
            close(g.std[100] as f64, f(&m["std100"]), 1e-6, "std100");
            close(g.std[180] as f64, f(&m["std180"]), 1e-6, "std180");
        }
    }

    /// The handover's reference table: fit and output after crosstalk for neutral linear 0, 0.18, 1.
    #[test]
    fn curve_fit_matches_the_handover_table() {
        #[rustfmt::skip]
        let table: [(&str, f64, f64, [f64; 3], [f64; 3], [f64; 3]); 8] = [
            ("portrait160",  -0.4134, 1.4131, [0.040, 0.040, 0.047], [0.462, 0.462, 0.434], [0.960, 0.961, 0.923]),
            ("golden200",    -0.2339, 1.2222, [0.036, 0.029, 0.050], [0.475, 0.463, 0.388], [0.970, 0.962, 0.890]),
            ("vivid100",     -0.1826, 1.1521, [0.030, 0.027, 0.037], [0.472, 0.461, 0.454], [0.966, 0.961, 0.942]),
            ("pastel400",    -0.7714, 1.7700, [0.082, 0.090, 0.098], [0.447, 0.470, 0.459], [0.942, 0.971, 0.943]),
            ("verdant400",   -0.3414, 1.2715, [0.021, 0.057, 0.035], [0.359, 0.473, 0.416], [0.888, 0.968, 0.937]),
            ("tungsten800",  -0.2799, 1.2744, [0.047, 0.039, 0.054], [0.399, 0.461, 0.536], [0.911, 0.961, 0.996]),
            ("classic400bw", -0.0974, 1.1005, [0.020, 0.020, 0.020], [0.461, 0.461, 0.461], [0.960, 0.960, 0.960]),
            ("smooth400bw",  -0.2853, 1.2998, [0.040, 0.040, 0.040], [0.461, 0.461, 0.461], [0.960, 0.960, 0.960]),
        ];
        for (id, b, s, black, mid, white) in table {
            let st = stocks::stock(id).unwrap();
            let fit = curve::fit_curve(st);
            close(fit.b, b, 0.00006 / b.abs(), &format!("{id} b"));
            close(fit.s, s, 0.00006 / s, &format!("{id} s"));
            for (lin, want) in [(0.0, black), (0.18, mid), (1.0, white)] {
                let u = curve::curve_pixel([lin; 3], st, &fit);
                for c in 0..3 {
                    let m = &st.crosstalk;
                    let o = (m[c * 3] * u[0] + m[c * 3 + 1] * u[1] + m[c * 3 + 2] * u[2]).clamp(0.0, 1.0);
                    assert!((o - want[c]).abs() <= 0.0006, "{id} lin {lin} channel {c}: {o} vs {}", want[c]);
                }
            }
        }
    }

    #[test]
    fn formats_round_trip_and_scale() {
        for f in stocks::FilmFormat::ALL { assert_eq!(stocks::FilmFormat::from_id(f.id()), Some(f)); }
        assert!((halation_radius(5100.0, 24.0) - 40.8).abs() < 0.1);
    }
    fn ctx(stock: &str) -> FilmContext {
        let s = FilmSettings { stock: Some(stock.into()), tone_amount: 1.0, ..Default::default() };
        FilmContext::new(s, 256, 25.0, "C0001.MP4").unwrap()
    }
    fn grey(w: usize, h: usize, v: f32) -> Vec<[f32; 4]> { vec![[v, v, v, 1.0]; w * h] }
    fn mean_std(xs: &[f32]) -> (f64, f64) {
        let n = xs.len() as f64;
        let m = xs.iter().map(|&x| x as f64).sum::<f64>() / n;
        (m, (xs.iter().map(|&x| (x as f64 - m).powi(2)).sum::<f64>() / n).sqrt())
    }

    #[test]
    fn film_params_has_the_layout_every_kernel_mirrors() {
        assert_eq!(std::mem::size_of::<params::FilmParams>(), 2096);
        assert_eq!(std::mem::offset_of!(params::FilmParams, seeds), 112);
        assert_eq!(std::mem::offset_of!(params::FilmParams, std_table), 304);
        assert_eq!(std::mem::offset_of!(params::FilmParams, dust_count), 104);
        assert_eq!(std::mem::offset_of!(params::FilmParams, marks), 1328);
    }

    #[test]
    fn off_or_nothing_enabled_is_no_context() {
        assert!(FilmContext::new(FilmSettings::default(), 256, 25.0, "a").is_none(), "stock Off");
        let s = FilmSettings { stock: Some("golden200".into()), tone: false, grain: false, halation: false, ..Default::default() };
        assert!(FilmContext::new(s, 256, 25.0, "a").is_none(), "all toggles off");
        let s = FilmSettings { stock: Some("no-such-stock".into()), ..Default::default() };
        assert!(FilmContext::new(s, 256, 25.0, "a").is_none(), "unknown stock");
    }

    #[test]
    fn grain_moves_every_frame_and_repeats_per_frame() {
        let c = ctx("golden200");
        let src = grey(64, 64, 0.46);
        let a = reference::render(&src, 64, 64, &c.frame_params(64, 64, 0, 1.0));
        let a2 = reference::render(&src, 64, 64, &c.frame_params(64, 64, 0, 1.0));
        let b = reference::render(&src, 64, 64, &c.frame_params(64, 64, 40_000, 1.0)); // next frame at 25 fps
        assert_eq!(a, a2, "same frame must render identically");
        assert!(a.iter().zip(&b).filter(|(x, y)| x != y).count() > 64 * 64 / 2, "grain did not move between frames");
    }

    /// Grain std (display units, mid grey) a frame's params give, from the plan.
    fn amplitude(c: &FilmContext, buf_short: usize) -> grain::GrainPlan {
        let st = stocks::stock(c.settings.stock.as_deref().unwrap()).unwrap();
        let p = (buf_short as f64 / c.export_short as f64).min(1.0);
        grain::plan(&st.film_grain, c.settings.format.gate_short_mm() * 1000.0 / (c.export_short as f64 * p))
    }

    /// On a flat patch the measured std is amount·amplitude·shape(u) and the lag-1 correlation
    /// the plan's, at full size and at a 1/4 preview.
    #[test]
    fn grain_statistics_match_the_plan() {
        for (w, export_short) in [(256usize, 256usize), (256, 1024)] {
            let s = FilmSettings { stock: Some("golden200".into()), format: stocks::FilmFormat::Super8, tone: false, halation: false, ..Default::default() };
            let c = FilmContext::new(s, export_short, 25.0, "x").unwrap();
            let p = c.frame_params(w, w, 0, 1.0);
            let out = reference::render(&grey(w, w, 0.46), w, w, &p);
            let d: Vec<f32> = out.iter().map(|px| px[1] - 0.46).collect();
            let (_, sd) = mean_std(&d);
            let g = amplitude(&c, w);
            let want = g.amplitude * reference::std_of(&p, 0.46) as f64;
            assert!((sd / want - 1.0).abs() < 0.05, "std {sd} vs plan {want} (export_short {export_short})");
            let num: f64 = (0..w).flat_map(|y| (0..w - 1).map(move |x| (y, x))).map(|(y, x)| d[y * w + x] as f64 * d[y * w + x + 1] as f64).sum::<f64>() / (w * (w - 1)) as f64;
            let lag1 = num / (sd * sd);
            assert!((lag1 - g.lag_one).abs() < 0.05, "lag1 {lag1} vs plan {} (export_short {export_short})", g.lag_one);
        }
    }

    /// The same emulsion on a smaller gauge: bigger clumps, a wider fine kernel, and stronger
    /// per-pixel grain (Selwyn), all from µm on the film.
    #[test]
    fn smaller_gauges_have_coarser_stronger_grain() {
        let fg = stocks::stock("golden200").unwrap().film_grain;
        let at = |f: stocks::FilmFormat, d: f64| grain::plan(&fg, f.gate_short_mm() * 1000.0 / d);
        let (s8, s16, mm35, m120) = (at(stocks::FilmFormat::Super8, 1080.0), at(stocks::FilmFormat::Super16, 1080.0), at(stocks::FilmFormat::Mm35, 1080.0), at(stocks::FilmFormat::Medium120, 1080.0));
        assert!(s8.clump_sigma > s16.clump_sigma && s16.clump_sigma > mm35.clump_sigma);
        assert!(s8.amplitude > s16.amplitude && s16.amplitude > mm35.amplitude && mm35.amplitude > m120.amplitude, "{s8:?} {s16:?} {mm35:?} {m120:?}");
        // Super 8 at 1080: 3.7 µm/px, 10 µm clumps -> σ ≈ 1.15 px; dye clouds keep a 3x3 kernel.
        assert!((s8.clump_sigma - 1.15).abs() < 0.02, "{}", s8.clump_sigma);
        assert_eq!(s8.fine_radius, 1);
        // On 35 mm a pixel is 22 µm: the fine field is plain per-pixel noise.
        assert_eq!(mm35.fine_radius, 0);
        // The 2160 p Super 8 frame resolves dye clouds: the fine kernel grows to its cap.
        assert_eq!(at(stocks::FilmFormat::Super8, 2160.0).fine_radius, 2);
    }

    /// Colour layers share most of their grain, so it reads as brightness rather than blotches.
    #[test]
    fn colour_grain_is_mostly_shared_between_layers() {
        let w = 256;
        let s = FilmSettings { stock: Some("golden200".into()), tone: false, halation: false, ..Default::default() };
        let p = FilmContext::new(s, w, 25.0, "x").unwrap().frame_params(w, w, 0, 1.0);
        let out = reference::render(&grey(w, w, 0.46), w, w, &p);
        let ch = |i: usize| out.iter().map(|px| px[i] - 0.46).collect::<Vec<f32>>();
        let (r, g) = (ch(0), ch(1));
        let ((_, sr), (_, sg)) = (mean_std(&r), mean_std(&g));
        let cov = r.iter().zip(&g).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() / r.len() as f64;
        let rho = cov / (sr * sg);
        assert!((rho - grain::LAYER_CORRELATION).abs() < 0.05, "R/G grain correlation {rho}");
    }

    /// The film's own blur scales with the gauge: Super 8 at 1080 p is visibly soft, 35 mm is
    /// left alone.
    #[test]
    fn smaller_gauges_soften_the_image() {
        let at = |f: stocks::FilmFormat| {
            let s = FilmSettings { stock: Some("golden200".into()), format: f, tone: false, halation: false, ..Default::default() };
            FilmContext::new(s, 1080, 25.0, "x").unwrap().frame_params(1920, 1080, 0, 1.0)
        };
        let s8 = at(stocks::FilmFormat::Super8);
        assert!(s8.flags & FLAG_SOFTEN != 0 && (s8.soft_sigma - 1.08).abs() < 0.01, "{}", s8.soft_sigma);
        assert!(at(stocks::FilmFormat::Mm35).flags & FLAG_SOFTEN == 0);

        // A hard vertical edge, softened, with the grain switched off to see it.
        let w = 64;
        let src: Vec<[f32; 4]> = (0..w * w).map(|i| if i % w < w / 2 { [0.2, 0.2, 0.2, 1.0] } else { [0.7, 0.7, 0.7, 1.0] }).collect();
        let mut p = s8;
        p.flags &= !FLAG_GRAIN;
        let soft = reference::render(&src, w, w, &p);
        let step = soft[10 * w + w / 2][1] - soft[10 * w + w / 2 - 1][1];
        assert!(step < 0.5 * (0.7 - 0.2), "the edge was not softened: step {step}");
        assert!((soft[10 * w + 2][1] - 0.2).abs() < 1e-4, "softening reached far from the edge");
    }

    /// Grain goes on after crosstalk: the stock's saturation matrix must not amplify it into
    /// colour noise, so each output channel carries exactly amount·amplitude·shape(o) of it.
    #[test]
    fn grain_is_added_after_crosstalk() {
        let w = 256;
        let run = |grain: bool| {
            let s = FilmSettings { stock: Some("golden200".into()), tone_amount: 1.0, halation: false, grain, ..Default::default() };
            let c = FilmContext::new(s, w, 25.0, "x").unwrap();
            let p = c.frame_params(w, w, 0, 1.0);
            (reference::render(&grey(w, w, 0.46), w, w, &p), p, amplitude(&c, w).amplitude)
        };
        let (clean, _, _) = run(false);
        let (noisy, p, a) = run(true);
        for i in 0..3 {
            let d: Vec<f32> = noisy.iter().zip(&clean).map(|(n, c)| n[i] - c[i]).collect();
            let (_, sd) = mean_std(&d);
            let want = a * reference::std_of(&p, clean[0][i]) as f64;
            assert!((sd / want - 1.0).abs() < 0.05, "channel {i}: std {sd} vs model {want}");
        }
    }

    #[test]
    fn bw_stays_monochrome_at_any_tone_strength() {
        let src: Vec<[f32; 4]> = (0..32 * 32).map(|i| { let v = (i % 32) as f32 / 31.0; [v, 0.5 * v, 1.0 - v, 1.0] }).collect();
        for (tone, t) in [(true, 1.0), (true, 0.5), (true, 0.0), (false, 1.0)] {
            let s = FilmSettings { stock: Some("classic400bw".into()), tone, tone_amount: t, halation_amount: 1.0, ..Default::default() };
            let o = reference::render(&src, 32, 32, &FilmContext::new(s, 32, 25.0, "x").unwrap().frame_params(32, 32, 0, 1.0));
            for px in &o { assert!((px[0] - px[1]).abs() < 1e-6 && (px[1] - px[2]).abs() < 1e-6, "tone {tone} {t}: {px:?}"); }
        }
    }

    #[test]
    fn bw_grain_stays_neutral() {
        let s = FilmSettings { stock: Some("classic400bw".into()), tone: false, halation: false, ..Default::default() };
        let c = FilmContext::new(s, 64, 25.0, "x").unwrap();
        for px in reference::render(&grey(64, 64, 0.4), 64, 64, &c.frame_params(64, 64, 0, 1.0)) {
            assert!(px[0] == px[1] && px[1] == px[2], "B&W grain tinted a pixel: {px:?}");
        }
    }

    #[test]
    fn tone_amount_blends_toward_the_grade() {
        let src: Vec<[f32; 4]> = (0..32 * 32).map(|i| { let v = (i % 32) as f32 / 31.0; [v, 0.5 * v, 1.0 - v, 1.0] }).collect();
        let r = |t: f64, tone: bool| {
            let s = FilmSettings { stock: Some("golden200".into()), tone, tone_amount: t, grain: false, halation_amount: 0.0, ..Default::default() };
            FilmContext::new(s, 32, 25.0, "x").map(|c| reference::render(&src, 32, 32, &c.frame_params(32, 32, 0, 1.0)))
        };
        // Zero amount does nothing, like tone off.
        assert!(r(0.0, true).is_none());
        let (full, half) = (r(1.0, true).unwrap(), r(0.5, true).unwrap());
        let dev = |o: &[[f32; 4]]| src.iter().zip(o).map(|(s, o)| (0..3).map(|i| (o[i] - s[i]).abs() as f64).sum::<f64>()).sum::<f64>();
        // Curve and crosstalk are each blended, so half strength lands near half the departure.
        let ratio = dev(&half) / dev(&full);
        assert!((0.35..0.65).contains(&ratio), "{ratio}");
    }

    #[test]
    fn zero_amounts_equal_tone_only() {
        let src: Vec<[f32; 4]> = (0..64 * 64).map(|i| { let v = (i % 64) as f32 / 63.0; [v, 0.5 * v, 1.0 - v, 1.0] }).collect();
        let tone_only = FilmSettings { stock: Some("golden200".into()), grain: false, halation: false, ..Default::default() };
        let zeroed = FilmSettings { stock: Some("golden200".into()), grain_amount: 0.0, halation_amount: 0.0, ..Default::default() };
        let a = reference::render(&src, 64, 64, &FilmContext::new(tone_only, 64, 25.0, "x").unwrap().frame_params(64, 64, 0, 1.0));
        let b = reference::render(&src, 64, 64, &FilmContext::new(zeroed, 64, 25.0, "x").unwrap().frame_params(64, 64, 0, 1.0));
        assert_eq!(a, b);
    }

    #[test]
    fn halation_only_glows_around_highlights() {
        // Super 8 at a 64 px frame: R = 0.008·64·24/4.01 ≈ 3.1 px, f = 1.
        let s = FilmSettings { stock: Some("tungsten800".into()), format: stocks::FilmFormat::Super8, tone: false, grain: false, halation_amount: 1.0, ..Default::default() };
        let c = FilmContext::new(s, 64, 25.0, "x").unwrap();
        // Nothing near clipping: only the decode/encode round trip may differ.
        let dark = grey(64, 64, 0.5);
        let out = reference::render(&dark, 64, 64, &c.frame_params(64, 64, 0, 1.0));
        assert!(out.iter().zip(&dark).all(|(a, b)| (0..4).all(|i| (a[i] - b[i]).abs() < 1e-5)), "a frame without highlights changed");
        let mut src = grey(64, 64, 0.3);
        for y in 28..36 { for x in 28..36 { src[y * 64 + x] = [1.0, 1.0, 1.0, 1.0]; } }
        let out = reference::render(&src, 64, 64, &c.frame_params(64, 64, 0, 1.0));
        let near = out[32 * 64 + 38];
        assert!(near[0] > 0.3 + 0.01, "no red glow next to the highlight: {near:?}");
        assert!(near[0] - 0.3 > 3.0 * (near[2] - 0.3), "glow is not red-dominant: {near:?}");
        let far = out[2 * 64 + 2];
        assert!((far[0] - 0.3).abs() < 1e-4, "glow reached the far corner: {far:?}");
    }

    /// Review focus 1: a halo grid whose last block hangs off the frame. R = 0.008·D·24/gate·p
    /// cannot exceed 8 px on a frame this small (`D·p` is the buffer's short side), so the
    /// grid is forced to f = 4; the arithmetic is the same at any size.
    #[test]
    fn halo_grid_on_an_odd_frame_reads_inside_the_frame() {
        let s = FilmSettings { stock: Some("golden200".into()), tone: false, grain: false, ..Default::default() };
        let mut p = FilmContext::new(s, 45, 25.0, "x").unwrap().frame_params(67, 45, 0, 1.0);
        force_halo_grid(&mut p, 4, 67, 45);
        assert_eq!((p.halo_w, p.halo_h), (17, 12));
        let mut src = grey(67, 45, 0.3);
        for y in 40..45 { for x in 64..67 { src[y * 67 + x] = [1.0; 4]; } } // highlight in the clipped corner block
        let out = reference::render(&src, 67, 45, &p);
        assert!(out[44 * 67 + 60][0] > 0.3, "the corner block's highlight did not glow");
    }

    #[test]
    fn weave_and_dust_settings_round_trip_and_default_off() {
        let d = FilmSettings::default();
        assert!(!d.weave && !d.dust && d.weave_amount == 1.0 && d.dust_amount == 1.0);
        let s = FilmSettings { stock: Some("golden200".into()), weave: true, weave_amount: 1.5, dust: true, dust_amount: 0.4, ..Default::default() };
        let mut t = FilmSettings::default();
        t.apply_json(&s.to_json());
        assert_eq!(t, s);
        let mut u = FilmSettings::default();
        u.apply_json(&serde_json::json!({ "weave_amount": 9.0, "dust_amount": -1.0 }));
        assert_eq!((u.weave_amount, u.dust_amount), (2.0, 0.0));
    }

    #[test]
    fn wiggle_or_dust_alone_does_not_soften_the_image() {
        let s = FilmSettings { stock: Some("golden200".into()), format: stocks::FilmFormat::Super8, tone: false, grain: false, halation: false, ..Default::default() };
        let w = FilmContext::new(FilmSettings { weave: true, ..s.clone() }, 1080, 25.0, "x").unwrap().frame_params(1920, 1080, 0, 1.0);
        assert!(!w.is_active(), "wiggle alone needs no film pass");
        let d = FilmContext::new(FilmSettings { dust: true, ..s }, 1080, 25.0, "x").unwrap().frame_params(1920, 1080, 0, 1.0);
        assert_eq!(d.flags & FLAG_SOFTEN, 0, "dust alone must not blur");
    }

    #[test]
    fn wiggle_or_dust_alone_keeps_the_chain() {
        let base = FilmSettings { stock: Some("golden200".into()), tone: false, grain: false, halation: false, ..Default::default() };
        assert!(FilmContext::new(base.clone(), 256, 25.0, "x").is_none());
        assert!(FilmContext::new(FilmSettings { weave: true, ..base.clone() }, 256, 25.0, "x").is_some());
        let c = FilmContext::new(FilmSettings { dust: true, ..base }, 256, 25.0, "x").unwrap();
        assert!(c.frame_params(256, 256, 0, 1.0).is_active());
    }

    #[test]
    fn weave_for_follows_the_toggle_and_the_preview_size() {
        let s = FilmSettings { stock: Some("golden200".into()), format: stocks::FilmFormat::Super8, ..Default::default() };
        let c = FilmContext::new(s.clone(), 1080, 25.0, "x").unwrap();
        assert!(c.weave_for(1920, 1080, 0).is_none(), "wiggle is off by default");
        let c = FilmContext::new(FilmSettings { weave: true, ..s }, 1080, 25.0, "x").unwrap();
        for ts in [0i64, 40_000, 80_000, 400_000] {
            let (full, quarter) = (c.weave_for(1920, 1080, ts).unwrap(), c.weave_for(480, 270, ts).unwrap());
            for i in 0..2 { assert!((quarter.offset[i] - full.offset[i] / 4.0).abs() < 1e-4); }
            assert!((quarter.zoom - full.zoom).abs() < 1e-6);
        }
        assert_ne!(c.weave_for(1920, 1080, 0), c.weave_for(1920, 1080, 40_000), "the wiggle must change per frame");
    }

    #[test]
    fn frame_params_carries_the_frames_dust() {
        let s = FilmSettings { stock: Some("golden200".into()), format: stocks::FilmFormat::Super8, dust: true, ..Default::default() };
        let c = FilmContext::new(s, 1080, 25.0, "x").unwrap();
        let p = c.frame_params(1920, 1080, 40_000, 1.0);
        let want = dust::marks(c.seed, 1, 25.0, 1.0, 1920, 1080, 4010.0 / 1080.0);
        assert!(p.flags & FLAG_DUST != 0 && p.dust_count as usize == want.len() && !want.is_empty());
        for (i, m) in want.iter().enumerate() { for r in 0..3 { assert_eq!(p.marks[3 * i + r], m[r]); } }
    }

    /// One hand-placed speck on a flat frame, everything else off.
    fn one_speck(stock: &str, halation: bool, v: f32, at: f32, r: f32, s: f32) -> (Vec<[f32; 4]>, Vec<[f32; 4]>) {
        let set = FilmSettings { stock: Some(stock.into()), tone: false, grain: false, halation, halation_amount: 1.0, dust: true, ..Default::default() };
        let mut p = FilmContext::new(set, 64, 25.0, "x").unwrap().frame_params(64, 64, 0, 1.0);
        let src = grey(64, 64, v);
        p.dust_count = 0;
        let clean = reference::render(&src, 64, 64, &p);
        p.dust_count = 1;
        p.marks[0] = [dust::SPECK, at, at, r];
        p.marks[2] = [s, 0.0, 0.0, 0.0];
        (clean, reference::render(&src, 64, 64, &p))
    }

    #[test]
    fn dust_lifts_toward_white_and_only_near_marks() {
        let (clean, dusty) = one_speck("golden200", false, 0.3, 20.5, 2.0, 0.8);
        let c = dusty[20 * 64 + 20];
        assert!((c[1] - (0.3 + 0.8 * 0.7)).abs() < 1e-3, "speck centre {c:?}");
        assert_eq!(dusty[40 * 64 + 40], clean[40 * 64 + 40], "far from the speck nothing changes");
        assert!(dusty.iter().all(|px| px[..3].iter().all(|&v| v <= 1.0)));
    }

    #[test]
    fn dust_is_added_after_halation() {
        // A near-white speck is not a light source: 6 px away the frame is as without it.
        let (clean, dusty) = one_speck("tungsten800", true, 0.1, 32.5, 1.5, 1.0);
        assert!(dusty[32 * 64 + 32][0] > 0.9);
        assert_eq!(dusty[32 * 64 + 38], clean[32 * 64 + 38]);
    }

    #[test]
    fn settings_round_trip_and_clamp() {
        let s = FilmSettings { stock: Some("vivid100".into()), format: stocks::FilmFormat::Super16, tone: false, grain_amount: 1.5, ..Default::default() };
        let mut t = FilmSettings::default();
        t.apply_json(&s.to_json());
        assert_eq!(t, s);
        let mut u = FilmSettings::default();
        u.apply_json(&serde_json::json!({ "stock": "bogus", "grain_amount": 9.0, "halation_amount": -1.0, "format": "70mm" }));
        assert_eq!(u.stock, None);
        assert_eq!(u.grain_amount, 2.0);
        assert_eq!(u.halation_amount, 0.0);
        assert_eq!(u.format, stocks::FilmFormat::Mm35);
        assert!(super::supported::<crate::stabilization::RGBA8>() && super::supported::<crate::stabilization::RGBA16>());
        assert!(!super::supported::<crate::stabilization::BGRA8>() && !super::supported::<crate::stabilization::RGBAf>() && !super::supported::<crate::stabilization::Luma16>());
    }
}
