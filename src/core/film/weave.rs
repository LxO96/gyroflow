// Copyright © 2026 Gyroflow

//! Frame wiggle (gate weave): each frame sits a little off in the camera gate. Mostly jitter
//! along the film's transport direction (the frame's short side), independent per frame, plus a
//! slower sideways weave. Sizes in µm on the film, so small gauges wiggle most.

use super::noise::{ gaussian, hash4 };

/// σ of the per-frame jitter along the short side, µm at amount 1.
pub const JITTER_UM: f64 = 10.0;
/// σ of the slow weave along the long side, µm at amount 1.
pub const WEAVE_UM: f64 = 5.0;
/// Offsets are clamped to this many σ, and the zoom covers exactly that.
pub const CLAMP_SIGMAS: f64 = 3.0;

/// One frame's wiggle, in render pixels of the buffer it was made for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Weave {
    /// Image x, y.
    pub offset: [f32; 2],
    /// >= 1: how much the frame is zoomed in so the offset never shows an edge.
    pub zoom: f32,
}

impl Weave {
    /// Applies the wiggle to the main warp. `translation2d` is added to the output position
    /// before projecting, and its adaptive-zoom centre term was divided by `fov`, so it scales
    /// with the zoom; the offset itself is in output pixels and is added as is.
    pub fn apply(&self, kp: &mut crate::stabilization::KernelParams) {
        kp.fov /= self.zoom;
        kp.translation2d = [kp.translation2d[0] * self.zoom + self.offset[0], kp.translation2d[1] * self.zoom + self.offset[1]];
    }
}

/// (short-side jitter, long-side weave) in µm at amount 1, unclamped, for frame `frame`.
pub(crate) fn frame_offset_um(seed: u32, frame: u32, fps: f64) -> (f64, f64) {
    let jitter = JITTER_UM * gaussian(hash4(seed, frame, 0x57, 1));
    // Three slow sinusoids, frequencies and phases fixed per clip. Each has variance 1/2.
    let t = frame as f64 / fps.max(1.0);
    let u = |k: u32, salt: u32| (hash4(seed, k, 0x57, salt) >> 8) as f64 / 16_777_216.0;
    let sum: f64 = (0..3).map(|k| {
        let f = 0.3 + 1.2 * u(k, 2);
        let phase = std::f64::consts::TAU * u(k, 3);
        (std::f64::consts::TAU * f * t + phase).sin()
    }).sum();
    (jitter, WEAVE_UM * sum / 1.5f64.sqrt())
}

/// The wiggle for frame `frame` on a `buf_w` x `buf_h` buffer, `pitch_um` µm of film per pixel.
pub(crate) fn weave(seed: u32, frame: u32, fps: f64, amount: f64, buf_w: usize, buf_h: usize, pitch_um: f64) -> Weave {
    let (j, w) = frame_offset_um(seed, frame, fps);
    let (mj, mw) = (CLAMP_SIGMAS * JITTER_UM * amount, CLAMP_SIGMAS * WEAVE_UM * amount);
    let (j, w) = (j * amount, w * amount);
    let (j, w) = (j.clamp(-mj, mj) / pitch_um, w.clamp(-mw, mw) / pitch_um);
    let (mj, mw) = (mj / pitch_um, mw / pitch_um);
    let (bw, bh) = (buf_w.max(1) as f64, buf_h.max(1) as f64);
    // The film moves through the gate along the frame's short side; on a tie, image y.
    let portrait = buf_w < buf_h;
    let (offset, (mx, my)) = if portrait { ([j, w], (mj, mw)) } else { ([w, j], (mw, mj)) };
    let zoom = (1.0 + 2.0 * mx / bw).max(1.0 + 2.0 * my / bh);
    Weave { offset: [offset[0] as f32, offset[1] as f32], zoom: zoom as f32 }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn std_and_lag1(xs: &[f64]) -> (f64, f64) {
        let n = xs.len() as f64;
        let m = xs.iter().sum::<f64>() / n;
        let v = xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / n;
        let c = xs.windows(2).map(|p| (p[0] - m) * (p[1] - m)).sum::<f64>() / (n - 1.0);
        (v.sqrt(), c / v)
    }

    #[test]
    fn jitter_and_weave_have_their_sigma_and_weave_is_slow() {
        let (j, w): (Vec<f64>, Vec<f64>) = (0..5000).map(|f| frame_offset_um(1234, f, 25.0)).unzip();
        let ((sj, lj), (sw, lw)) = (std_and_lag1(&j), std_and_lag1(&w));
        assert!((sj / JITTER_UM - 1.0).abs() < 0.05 && lj.abs() < 0.05, "jitter σ {sj} lag1 {lj}");
        assert!((sw / WEAVE_UM - 1.0).abs() < 0.15 && lw > 0.9, "weave σ {sw} lag1 {lw}");
    }

    #[test]
    fn offsets_are_clamped_to_three_sigma_and_scaled_by_amount_format_and_preview() {
        // Super 8 (4.01 mm) at a 1080 short side: 1080 / 4010 px per µm.
        let pitch = 4010.0 / 1080.0;
        for f in 0..3000 {
            let full = weave(7, f, 25.0, 2.0, 1920, 1080, pitch);
            assert!(full.offset[1].abs() as f64 <= 3.0 * JITTER_UM * 2.0 / pitch + 1e-4);
            assert!(full.offset[0].abs() as f64 <= 3.0 * WEAVE_UM * 2.0 / pitch + 1e-4);
            // A quarter-size preview buffer has 4x the µm per pixel.
            let quarter = weave(7, f, 25.0, 2.0, 480, 270, pitch * 4.0);
            for i in 0..2 { assert!((quarter.offset[i] - full.offset[i] / 4.0).abs() < 1e-4); }
        }
        let a1 = weave(7, 5, 25.0, 1.0, 1920, 1080, pitch);
        let a2 = weave(7, 5, 25.0, 2.0, 1920, 1080, pitch);
        let (j, _) = frame_offset_um(7, 5, 25.0);
        if j.abs() < 3.0 * JITTER_UM { assert!((a2.offset[1] - 2.0 * a1.offset[1]).abs() < 1e-4); }
    }

    #[test]
    fn portrait_jitter_runs_along_x() {
        let pitch = 4010.0 / 1080.0;
        let xs: Vec<f64> = (0..2000).map(|f| weave(9, f, 25.0, 1.0, 1080, 1920, pitch).offset[0] as f64).collect();
        let ys: Vec<f64> = (0..2000).map(|f| weave(9, f, 25.0, 1.0, 1080, 1920, pitch).offset[1] as f64).collect();
        assert!(std_and_lag1(&xs).1.abs() < 0.1, "portrait x should be the per-frame jitter");
        assert!(std_and_lag1(&ys).1 > 0.9, "portrait y should be the slow weave");
    }

    #[test]
    fn zoom_covers_the_largest_offset_on_every_side() {
        let pitch = 4010.0 / 1080.0;
        for (w, h) in [(1920usize, 1080usize), (1080, 1920), (1000, 1000)] {
            let z = weave(3, 0, 25.0, 2.0, w, h, pitch).zoom as f64;
            for f in 0..3000 {
                let o = weave(3, f, 25.0, 2.0, w, h, pitch).offset;
                // Zooming by z leaves (z - 1)·size/2 px of picture beyond each edge.
                assert!(o[0].abs() as f64 <= (z - 1.0) * w as f64 / 2.0 + 1e-3, "x {} at {w}x{h}", o[0]);
                assert!(o[1].abs() as f64 <= (z - 1.0) * h as f64 / 2.0 + 1e-3, "y {} at {w}x{h}", o[1]);
            }
        }
        assert_eq!(weave(3, 0, 25.0, 0.0, 1920, 1080, pitch), Weave { offset: [0.0, 0.0], zoom: 1.0 });
    }

    #[test]
    fn apply_scales_the_zoom_centre_and_adds_the_offset() {
        let mut kp = crate::stabilization::KernelParams::default();
        kp.fov = 2.0;
        kp.translation2d = [4.0, -2.0];
        Weave { offset: [1.0, 3.0], zoom: 1.25 }.apply(&mut kp);
        assert_eq!(kp.fov, 1.6);
        assert_eq!(kp.translation2d, [6.0, 0.5]);
    }

    #[test]
    fn deterministic_per_clip_and_frame() {
        assert_eq!(frame_offset_um(11, 40, 25.0), frame_offset_um(11, 40, 25.0));
        assert_ne!(frame_offset_um(11, 40, 25.0), frame_offset_um(11, 41, 25.0));
        assert_ne!(frame_offset_um(11, 40, 25.0), frame_offset_um(12, 40, 25.0));
    }
}
