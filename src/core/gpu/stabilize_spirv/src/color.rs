// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright © 2026 Adrian <adrian.eddy at gmail>

//! Colour adjustments for the rust-gpu backend.
//!
//! This arithmetic is a deliberate, ratified duplicate of `crate::color::apply_color`
//! (src/core/color/mod.rs) and `crate::color::sample_trilinear` (src/core/color/lut.rs) in
//! `gyroflow-core`. Every operation, and their order, must stay identical to that reference:
//!
//! - the lerps are written out as `a + (b - a) * t` and must NOT be replaced with
//!   `glam::Vec3::lerp`, which is `self * (1.0 - s) + rhs * s` and is not bit-identical;
//! - the luma is an explicit left-associated sum, not `Vec3::dot`, which may contract to an
//!   FMA chain with different rounding;
//! - the interpolation fraction is derived from the *clamped* base index, matching
//!   `frac[c] = pos - i0 as f32` in `sample_trilinear`.
//!
//! `gyroflow-core`'s `gpu::spirv_color_tests` asserts exact `f32` equality against the
//! reference; any divergence introduced here will fail there.

use spirv_std::glam::{ Vec3, Vec4, Vec4Swizzles };
use crate::types::KernelParams;
#[cfg(target_arch = "spirv")]
#[allow(unused_imports)]
use crate::types::Float;

/// Mirrored from `LUT_DATA_OFFSET` in src/core/stabilization/mod.rs (it equals
/// `COEFFS.len()`); a change there must be made here too.
pub const LUT_DATA_OFFSET: usize = 496;

fn lerp3(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    a + (b - a) * t
}

fn lut_fetch(coeffs: &[f32], r: i32, g: i32, b: i32, n: i32) -> Vec3 {
    let rc = r.clamp(0, n - 1);
    let gc = g.clamp(0, n - 1);
    let bc = b.clamp(0, n - 1);
    let idx = LUT_DATA_OFFSET + ((bc * n * n + gc * n + rc) * 3) as usize;
    Vec3::new(coeffs[idx], coeffs[idx + 1], coeffs[idx + 2])
}

fn lut_sample(coeffs: &[f32], rgb: Vec3, n: i32, domain_min: f32, domain_max: f32) -> Vec3 {
    let scale = 1.0 / (domain_max - domain_min).max(1e-9);
    let normalized = ((rgb - Vec3::splat(domain_min)) * scale).clamp(Vec3::ZERO, Vec3::ONE);
    let pos = normalized * (n - 1) as f32;
    let floored = pos.floor();
    // The fraction is taken from the clamped base, not from `pos - floored`, so it matches
    // `sample_trilinear`'s `frac[c] = pos - i0 as f32` by construction.
    let bx = (floored.x as i32).clamp(0, n - 1);
    let by = (floored.y as i32).clamp(0, n - 1);
    let bz = (floored.z as i32).clamp(0, n - 1);
    let f = pos - Vec3::new(bx as f32, by as f32, bz as f32);

    let c000 = lut_fetch(coeffs, bx,     by,     bz,     n);
    let c100 = lut_fetch(coeffs, bx + 1, by,     bz,     n);
    let c010 = lut_fetch(coeffs, bx,     by + 1, bz,     n);
    let c110 = lut_fetch(coeffs, bx + 1, by + 1, bz,     n);
    let c001 = lut_fetch(coeffs, bx,     by,     bz + 1, n);
    let c101 = lut_fetch(coeffs, bx + 1, by,     bz + 1, n);
    let c011 = lut_fetch(coeffs, bx,     by + 1, bz + 1, n);
    let c111 = lut_fetch(coeffs, bx + 1, by + 1, bz + 1, n);

    let c00 = lerp3(c000, c100, f.x);
    let c10 = lerp3(c010, c110, f.x);
    let c01 = lerp3(c001, c101, f.x);
    let c11 = lerp3(c011, c111, f.x);
    let c0  = lerp3(c00, c10, f.y);
    let c1  = lerp3(c01, c11, f.y);
    lerp3(c0, c1, f.z)
}

/// Mirrored from `EXPOSURE_KNEE` and `CONTRAST_PIVOT` in src/core/color/mod.rs.
const EXPOSURE_KNEE: f32 = 0.75;
const CONTRAST_PIVOT: f32 = 0.42;
/// `KernelParamsFlags::SOURCE_SLOG3`.
const SOURCE_SLOG3: i32 = 16384;

fn slog3_to_linear(x: f32) -> f32 {
    if x >= 0.16736099 {
        (((x * 1023.0 - 420.0) / 261.5) * 3.3219281).exp2() * 0.19 - 0.01
    } else {
        (x * 1023.0 - 95.0) * 0.00014761785
    }
}

fn linear_to_slog3(l: f32) -> f32 {
    if l >= 0.01125 {
        (420.0 + ((l + 0.01) / 0.19).log2() * 78.719344) / 1023.0
    } else {
        (l * 6774.2484 + 95.0) / 1023.0
    }
}

fn hermite(t: f32, m0: f32, m1: f32) -> f32 {
    let t2 = t * t;
    let t3 = t2 * t;
    (3.0 * t2 - 2.0 * t3) + m0 * (t3 - 2.0 * t2 + t) + m1 * (t3 - t2)
}

fn contrast_gain(luma: f32, k: f32) -> f32 {
    let l = luma.clamp(0.0, 1.0);
    if l > 1e-6 {
        let mid = 1.0 + k;
        let end = 1.0 - k;
        let curved = if l < CONTRAST_PIVOT {
            CONTRAST_PIVOT * hermite(l / CONTRAST_PIVOT, end, mid)
        } else {
            CONTRAST_PIVOT + (1.0 - CONTRAST_PIVOT) * hermite((l - CONTRAST_PIVOT) / (1.0 - CONTRAST_PIVOT), mid, end)
        };
        curved / l
    } else {
        1.0 - k
    }
}

pub fn apply_color(px: Vec4, coeffs: &[f32], params: &KernelParams) -> Vec4 {
    let max_value = params.max_pixel_value;
    let inv_max = if max_value > 0.0 { 1.0 / max_value } else { 1.0 };
    let mut c = px.xyz() * inv_max;
    let source_slog3 = (params.flags & SOURCE_SLOG3) != 0;
    let exposure_gain = params.color_params_1.x;

    // 1. Exposure on S-Log3 footage, in linear light, before the LUT
    if source_slog3 && exposure_gain != 1.0 {
        c = Vec3::new(
            linear_to_slog3(slog3_to_linear(c.x) * exposure_gain),
            linear_to_slog3(slog3_to_linear(c.y) * exposure_gain),
            linear_to_slog3(slog3_to_linear(c.z) * exposure_gain),
        );
    }

    // 2. LUT, blended by strength
    let lut_size = params.color_params_2.w as i32;
    let lut_strength = params.color_params_1.w;
    // The length check mirrors the CPU path, which slices the LUT out of the coeffs buffer
    // with `coeffs.get(start..start + count)` and falls back to no LUT if it is too short.
    // It never fires for the wgpu/OpenCL buffers, which are always built by
    // `build_coeffs_buffer`; it exists because the Qt RHI entry point passes an empty
    // slice for `coeffs` until Task 11 gives it a real LUT binding.
    // `lut_size` comes from a saturating float cast, so bound it before cubing: in i32 the
    // product overflows above ~860 (panic on a debug host build, wrap in SPIR-V, and a
    // wrapped-negative product would make this guard trivially true). 64 is the maximum
    // `parse_cube` accepts (src/core/color/lut.rs).
    let n = lut_size.clamp(0, 64) as usize;
    let lut_fits = lut_size >= 2 && lut_size <= 64 && coeffs.len() >= LUT_DATA_OFFSET + n * n * n * 3;
    if (params.flags & 8192) != 0 && lut_fits && lut_strength > 0.0 {
        let graded = lut_sample(coeffs, c, lut_size, params.color_params_3.x, params.color_params_3.y);
        c = c + (graded - c) * lut_strength;
    }

    // 3. Exposure on display-referred footage: a gain, plus a highlight shoulder when brightening
    if !source_slog3 {
        let g = exposure_gain;
        c = c * g;
        let peak = c.x.max(c.y).max(c.z);
        if g > 1.0 && peak > EXPOSURE_KNEE {
            let a = (g - 1.0) / ((1.0 - EXPOSURE_KNEE) * (g - EXPOSURE_KNEE));
            let over = peak - EXPOSURE_KNEE;
            let scale = (EXPOSURE_KNEE + over / (1.0 + a * over)) / peak;
            c = c * scale;
        }
    }

    // 4. White balance
    c = c * Vec3::new(params.color_params_2.x, params.color_params_2.y, params.color_params_2.z);

    // 5. Contrast: an S-curve on luma about mid grey, as a single gain
    let contrast = params.color_params_1.y;
    if contrast != 0.0 {
        c = c * contrast_gain(0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z, contrast);
    }

    // 6. Shadows / highlights: a cubic Bezier tone curve on luma, applied as a single gain.
    // A step-for-step duplicate of `apply_color` in src/core/color/mod.rs, which carries the
    // derivation and the monotonicity bound. Operation order must not be rearranged.
    let tone_luma = (0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z).clamp(0.0, 1.0);
    let inv_luma = 1.0 - tone_luma;
    let tone = 1.0 + params.color_params_3.z * inv_luma * inv_luma + params.color_params_3.w * tone_luma * inv_luma;
    c = c * tone;

    // 7. Saturation around luma
    let luma = 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
    c = Vec3::splat(luma) + (c - Vec3::splat(luma)) * params.color_params_1.z;

    Vec4::new(c.x * max_value, c.y * max_value, c.z * max_value, px.w)
}
