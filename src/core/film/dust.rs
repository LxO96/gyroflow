// Copyright © 2026 Gyroflow

//! White dust, as on a scanned negative: specks on every frame, the odd hair, and rarely a drop.
//! Every mark is on one frame only. Generated on the CPU per frame from the clip seed, so
//! preview, export and every backend agree; the film apply pass draws them last.

/// How many marks a frame can carry (`FilmParams::marks` holds 3 rows each).
pub const MAX_MARKS: usize = 16;
/// One mark: `[kind, x0, y0, r]`, `[x1, y1, x2, y2]` (hair) or `[a1, phase1, a2, phase2]`
/// (drop outline), `[strength, 0, 0, 0]`. Positions and radius in render px.
pub type Mark = [[f32; 4]; 3];
pub const SPECK: f32 = 0.0;
pub const HAIR: f32 = 1.0;
pub const DROP: f32 = 2.0;
use super::noise::hash4;

/// Marks smaller than this are drawn at this radius, dimmed by area, never as a hard pixel.
pub const MIN_RADIUS_PX: f64 = 0.7;

/// This frame's marks. Every mark sits on this one frame of film, so none carries over.
pub fn marks(seed: u32, frame: u32, fps: f64, amount: f64, buf_w: usize, buf_h: usize, pitch_um: f64) -> Vec<Mark> {
    let fps = fps.max(1.0);
    let (w, h) = (buf_w as f64, buf_h as f64);
    // Uniform in [0, 1) from (frame, stream, index): independent draws per purpose.
    let u = |f: u32, stream: u32, i: u32| (hash4(seed, f, 0xD5 ^ (stream << 8), i) >> 8) as f64 / 16_777_216.0;
    let mut out = Vec::new();

    // A drop, about `amount` every 20 s.
    if u(frame, 1, 0) < amount / (20.0 * fps) {
        let r = (60.0 + 140.0 * u(frame, 1, 2)) / 2.0 / pitch_um;
        let (r, s) = widen(r, 0.6 + 0.3 * u(frame, 1, 3));
        out.push([
            [DROP, (u(frame, 1, 4) * w) as f32, (u(frame, 1, 5) * h) as f32, r],
            [(0.5 * u(frame, 1, 6) - 0.25) as f32, (std::f64::consts::TAU * u(frame, 1, 7)) as f32, (0.5 * u(frame, 1, 8) - 0.25) as f32, (std::f64::consts::TAU * u(frame, 1, 9)) as f32],
            [s, 0.0, 0.0, 0.0],
        ]);
    }

    // At most one hair per frame, about `amount` every 4 s.
    if u(frame, 2, 0) < amount / (4.0 * fps) {
        let len = (300.0 + 1200.0 * u(frame, 2, 1)) / pitch_um;
        let (r, s) = widen((3.0 + 5.0 * u(frame, 2, 2)) / 2.0 / pitch_um, 0.5 + 0.4 * u(frame, 2, 3));
        let (x0, y0) = (u(frame, 2, 4) * w, u(frame, 2, 5) * h);
        let th = std::f64::consts::TAU * u(frame, 2, 6);
        let (x2, y2) = (x0 + len * th.cos(), y0 + len * th.sin());
        // Control point off the midpoint, sideways by up to 20 % of the length: a gentle curve.
        let bend = len * 0.4 * (u(frame, 2, 7) - 0.5);
        let (x1, y1) = ((x0 + x2) / 2.0 - bend * th.sin(), (y0 + y2) / 2.0 + bend * th.cos());
        out.push([[HAIR, x0 as f32, y0 as f32, r], [x1 as f32, y1 as f32, x2 as f32, y2 as f32], [s, 0.0, 0.0, 0.0]]);
    }

    // Specks: Poisson(2.5·amount), at least one from amount 1, at most ceil(4·amount).
    let mut n = poisson(2.5 * amount, |i| u(frame, 3, i));
    if amount >= 1.0 { n = n.max(1); }
    n = n.min((4.0 * amount).ceil() as u32);
    for i in 0..n {
        let k = 100 + 8 * i;
        let r = (8.0 + 32.0 * u(frame, 3, k) * u(frame, 3, k + 1)) / 2.0 / pitch_um;
        let peak = if u(frame, 3, k + 2) < 0.05 { 0.9 + 0.1 * u(frame, 3, k + 3) } else { 0.3 + 0.3 * u(frame, 3, k + 3) };
        let (r, s) = widen(r, peak);
        out.push([[SPECK, (u(frame, 3, k + 4) * w) as f32, (u(frame, 3, k + 5) * h) as f32, r], [0.0; 4], [s, 0.0, 0.0, 0.0]]);
    }
    out.truncate(MAX_MARKS);
    out
}

/// Radius and strength as drawn: below `MIN_RADIUS_PX` the mark is widened and dimmed by area.
fn widen(r: f64, strength: f64) -> (f32, f32) {
    if r >= MIN_RADIUS_PX { (r as f32, strength as f32) } else { (MIN_RADIUS_PX as f32, (strength * (r / MIN_RADIUS_PX).powi(2)) as f32) }
}

/// Knuth's Poisson sampler on the uniforms `u(0), u(1), ..`.
fn poisson(lambda: f64, u: impl Fn(u32) -> f64) -> u32 {
    let l = (-lambda).exp();
    let (mut k, mut p) = (0u32, 1.0);
    loop {
        p *= u(k);
        if p <= l || k >= 64 { return k; }
        k += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const S8_1080: f64 = 4010.0 / 1080.0;
    fn kinds(m: &[Mark], k: f32) -> usize { m.iter().filter(|m| m[0][0] == k).count() }

    #[test]
    fn speck_counts_follow_the_amount() {
        let counts = |a: f64| (0..2000).map(|f| kinds(&marks(5, f, 25.0, a, 1920, 1080, S8_1080), SPECK)).collect::<Vec<_>>();
        let c1 = counts(1.0);
        assert!(c1.iter().all(|&n| (1..=4).contains(&n)), "amount 1 must give 1..=4 specks per frame");
        let mean = c1.iter().sum::<usize>() as f64 / c1.len() as f64;
        assert!((2.2..2.8).contains(&mean), "mean {mean}");
        let c04 = counts(0.4);
        assert!(c04.iter().any(|&n| n == 0) && c04.iter().all(|&n| n <= 2), "amount 0.4 thins dust out");
        assert!(counts(2.0).iter().all(|&n| n <= 8));
    }

    #[test]
    fn hairs_and_drops_have_their_rates() {
        let all: Vec<Vec<Mark>> = (0..20000).map(|f| marks(6, f, 25.0, 1.0, 1920, 1080, S8_1080)).collect();
        let hairs: usize = all.iter().map(|m| kinds(m, HAIR)).sum();
        assert!((140..=260).contains(&hairs), "hairs {hairs}, want about 20000/(4·25) = 200");
        // About 20000/(20·25) = 40 drops, one frame each.
        let with_drop = all.iter().filter(|m| kinds(m, DROP) > 0).count();
        assert!((20..=70).contains(&with_drop), "frames with a drop {with_drop}");
    }

    #[test]
    fn sizes_are_in_microns_and_scale_with_the_preview() {
        for f in 0..500 {
            for m in marks(8, f, 25.0, 1.0, 1920, 1080, S8_1080).iter().filter(|m| m[0][0] == SPECK) {
                let r = m[0][3] as f64;
                assert!(r >= 8.0 / 2.0 / S8_1080 - 1e-4 && r <= 40.0 / 2.0 / S8_1080 + 1e-4, "speck r {r}");
            }
            let full = marks(8, f, 25.0, 1.0, 1920, 1080, S8_1080);
            let quarter = marks(8, f, 25.0, 1.0, 480, 270, S8_1080 * 4.0);
            assert_eq!(full.len(), quarter.len());
            for (a, b) in full.iter().zip(&quarter) {
                assert!((b[0][1] - a[0][1] / 4.0).abs() < 1e-3 && (b[0][2] - a[0][2] / 4.0).abs() < 1e-3, "position scales with the buffer");
                assert!(b[0][3] as f64 >= MIN_RADIUS_PX - 1e-6);
                if a[0][3] as f64 / 4.0 >= MIN_RADIUS_PX { assert!((b[0][3] - a[0][3] / 4.0).abs() < 1e-4); }
            }
        }
    }

    #[test]
    fn tiny_marks_are_widened_and_dimmed_not_shrunk_to_a_pixel() {
        // 120 film at a 720 short side: 78 µm per pixel, so specks and hairs are far below a pixel.
        let pitch = 56000.0 / 720.0;
        let mut seen = 0;
        for f in 0..2000 {
            for m in marks(9, f, 25.0, 1.0, 1280, 720, pitch) {
                assert!(m[0][3] as f64 >= MIN_RADIUS_PX - 1e-6);
                if m[0][0] == SPECK { assert!(m[2][0] < 0.3, "a sub-pixel speck must be dimmed: {}", m[2][0]); seen += 1; }
            }
        }
        assert!(seen > 0);
    }

    #[test]
    fn a_drop_is_on_one_frame_only() {
        // A drop sits on one frame of film, so the next frame never shows it again.
        let mut seen = 0;
        for f in 0..40000u32 {
            let (a, b) = (marks(10, f, 25.0, 2.0, 1920, 1080, S8_1080), marks(10, f + 1, 25.0, 2.0, 1920, 1080, S8_1080));
            for d in a.iter().filter(|m| m[0][0] == DROP) {
                seen += 1;
                assert!(!b.iter().any(|m| m[0][0] == DROP && m[0][1..] == d[0][1..]), "drop at frame {f} repeats on the next frame");
            }
        }
        assert!(seen > 20, "only {seen} drops found");
    }

    #[test]
    fn marks_fit_the_array_and_are_deterministic() {
        for f in 0..3000 { assert!(marks(2, f, 25.0, 2.0, 1920, 1080, S8_1080).len() <= MAX_MARKS); }
        assert_eq!(marks(3, 77, 25.0, 1.0, 1920, 1080, S8_1080), marks(3, 77, 25.0, 1.0, 1920, 1080, S8_1080));
        assert_ne!(marks(3, 77, 25.0, 1.0, 1920, 1080, S8_1080), marks(3, 78, 25.0, 1.0, 1920, 1080, S8_1080));
    }
}
