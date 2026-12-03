// Copyright © 2026 Gyroflow

//! What the GPU film chain does, in f32, pass by pass. Both kernels are tested against this.
//! Values are 0..1; `max_value` is ignored here.

use super::params::*;
use super::noise::{ gaussian_f32, hash4, NOISE_SALT, FINE_SALT };

fn decode(v: f32) -> f32 { if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) } }
fn encode(x: f32) -> f32 { if x <= 0.0031308 { x * 12.92 } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 } }
fn smoothstep(a: f32, b: f32, x: f32) -> f32 { let t = ((x - a) / (b - a)).clamp(0.0, 1.0); t * t * (3.0 - 2.0 * t) }
/// In-shader weights: `exp(-k²/2σ²)`, normalised by their sum over [-r, r].
fn weights(r: i32, sigma: f32) -> Vec<f32> {
    let w: Vec<f32> = (-r..=r).map(|k| (-((k * k) as f32) / (2.0 * sigma * sigma)).exp()).collect();
    let s: f32 = w.iter().sum();
    w.into_iter().map(|x| x / s).collect()
}
/// `std(u)`, linearly interpolated between the 201 table entries. Interpolated rather than
/// nearest (Photo360 rounds): a nearest lookup flips at each step boundary, so f32 differences
/// between backends showed up as whole-step jumps in grain amplitude.
pub(crate) fn std_of(p: &FilmParams, u: f32) -> f32 {
    let f = u.clamp(0.0, 1.0) * 200.0;
    let i = (f.floor() as usize).min(199);
    let t = f - i as f32;
    p.std_table[i] * (1.0 - t) + p.std_table[i + 1] * t
}

/// The export pixel under render pixel `x`.
fn export_px(x: i32, inv_p: f32) -> u32 { ((x as f32 + 0.5) * inv_p).floor() as i32 as u32 }

/// Pass G1 then the vertical half of G2: per field, the clump noise times `grain_k` plus the
/// fine noise (a 2-D kernel in G2) times `fine_k`. Colour has a fourth field the three layers
/// share: layer = `grain_common`·shared + `grain_indep`·own.
fn noise_field(w: usize, h: usize, p: &FilmParams) -> Vec<[f32; 3]> {
    let bw = p.flags & FLAG_BW != 0;
    let layers = if bw { 1 } else { 4 };
    let r = p.grain_radius;
    let k = weights(r, p.grain_sigma);
    let mut g1 = vec![[0f32; 4]; w * h];
    for y in 0..h { for x in 0..w { for l in 0..layers {
        let mut s = 0.0;
        for i in -r..=r {
            let xx = (x as i32 + i).clamp(0, w as i32 - 1);
            s += k[(i + r) as usize] * gaussian_f32(hash4(export_px(xx, p.inv_p), export_px(y as i32, p.inv_p), p.seeds[l], NOISE_SALT));
        }
        g1[y * w + x][l] = s;
    } } }
    let rf = p.fine_radius;
    let kf = weights(rf, p.fine_sigma);
    let mut out = vec![[0f32; 3]; w * h];
    for y in 0..h { for x in 0..w {
        let mut g = [0f32; 4];
        for l in 0..layers {
            let mut s = 0.0;
            for i in -r..=r { s += k[(i + r) as usize] * g1[(y as i32 + i).clamp(0, h as i32 - 1) as usize * w + x][l]; }
            let mut f = 0.0;
            for j in -rf..=rf {
                let ey = export_px((y as i32 + j).clamp(0, h as i32 - 1), p.inv_p);
                let mut row = 0.0;
                for i in -rf..=rf {
                    let ex = export_px((x as i32 + i).clamp(0, w as i32 - 1), p.inv_p);
                    row += kf[(i + rf) as usize] * gaussian_f32(hash4(ex, ey, p.seeds[l], FINE_SALT));
                }
                f += kf[(j + rf) as usize] * row;
            }
            g[l] = p.grain_k * s + p.fine_k * f;
        }
        out[y * w + x] = if bw { [g[0], 0.0, 0.0] } else { [0, 1, 2].map(|l| p.grain_common * g[3] + p.grain_indep * g[l]) };
    } }
    out
}

/// Passes H1-H3: the halation field at 1/f resolution.
fn halo_field(src: &[[f32; 4]], w: usize, h: usize, p: &FilmParams) -> Vec<f32> {
    let (f, hw, hh) = (p.halo_f as usize, p.halo_w as usize, p.halo_h as usize);
    let mut a = vec![0f32; hw * hh];
    for j in 0..hh { for i in 0..hw {
        let mut s = 0.0;
        for b in 0..f { for c in 0..f {
            let px = src[(j * f + b).min(h - 1) * w + (i * f + c).min(w - 1)];
            let y = 0.2126 * decode(px[0]) + 0.7152 * decode(px[1]) + 0.0722 * decode(px[2]);
            s += smoothstep(0.75, 1.0, y) * y;
        } }
        a[j * hw + i] = s / (f * f) as f32;
    } }
    let r = p.halo_radius;
    let k = weights(r, p.halo_sigma);
    let mut b = vec![0f32; hw * hh];
    for j in 0..hh { for i in 0..hw {
        b[j * hw + i] = (-r..=r).map(|t| k[(t + r) as usize] * a[j * hw + (i as i32 + t).clamp(0, hw as i32 - 1) as usize]).sum();
    } }
    for j in 0..hh { for i in 0..hw {
        a[j * hw + i] = (-r..=r).map(|t| k[(t + r) as usize] * b[(j as i32 + t).clamp(0, hh as i32 - 1) as usize * hw + i]).sum();
    } }
    a
}

/// Bilinear, clamp-to-edge, at halo-texel coordinates (texel centres at +0.5).
fn sample_halo(field: &[f32], p: &FilmParams, hx: f32, hy: f32) -> f32 {
    let (fx, fy) = (hx - 0.5, hy - 0.5);
    let (x0, y0) = (fx.floor() as i32, fy.floor() as i32);
    let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
    let at = |x: i32, y: i32| field[y.clamp(0, p.halo_h - 1) as usize * p.halo_w as usize + x.clamp(0, p.halo_w - 1) as usize];
    (at(x0, y0) * (1.0 - tx) + at(x0 + 1, y0) * tx) * (1.0 - ty) + (at(x0, y0 + 1) * (1.0 - tx) + at(x0 + 1, y0 + 1) * tx) * ty
}

/// Pass S1 then the vertical half of G2: the image in linear light, blurred by the film's own
/// resolution.
fn soft_field(src: &[[f32; 4]], w: usize, h: usize, p: &FilmParams) -> Vec<[f32; 3]> {
    let r = p.soft_radius;
    let k = weights(r, p.soft_sigma);
    let mut s1 = vec![[0f32; 3]; w * h];
    for y in 0..h { for x in 0..w {
        let mut s = [0f32; 3];
        for i in -r..=r {
            let c = src[y * w + (x as i32 + i).clamp(0, w as i32 - 1) as usize];
            for l in 0..3 { s[l] += k[(i + r) as usize] * decode(c[l]); }
        }
        s1[y * w + x] = s;
    } }
    let mut out = vec![[0f32; 3]; w * h];
    for y in 0..h { for x in 0..w {
        let mut s = [0f32; 3];
        for i in -r..=r {
            let c = s1[(y as i32 + i).clamp(0, h as i32 - 1) as usize * w + x];
            for l in 0..3 { s[l] += k[(i + r) as usize] * c[l]; }
        }
        out[y * w + x] = s;
    } }
    out
}

/// 0..1 when `t` runs from `a` up to `b`, smooth at both ends.
fn sstep(a: f32, b: f32, t: f32) -> f32 { let t = ((t - a) / (b - a)).clamp(0.0, 1.0); t * t * (3.0 - 2.0 * t) }
/// Squared distance from `(px, py)` to the segment `a`-`b`.
fn seg_d2(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let (dx, dy) = (bx - ax, by - ay);
    let l2 = dx * dx + dy * dy;
    let t = if l2 > 0.0 { (((px - ax) * dx + (py - ay) * dy) / l2).clamp(0.0, 1.0) } else { 0.0 };
    let (qx, qy) = (ax + t * dx - px, ay + t * dy - py);
    qx * qx + qy * qy
}

/// Combined dust strength (0..1) at the point `(px, py)` (a pixel centre), from the frame's
/// marks (`film::dust::Mark`): specks and hairs Gaussian across, drops flat-topped with an
/// uneven outline. Marks combine as `1 − Π(1 − s)`.
pub fn dust_at(p: &FilmParams, px: f32, py: f32) -> f32 {
    let mut keep = 1.0f32;
    for i in 0..(p.dust_count.max(0) as usize).min(super::dust::MAX_MARKS) {
        let (m0, m1, s) = (p.marks[3 * i], p.marks[3 * i + 1], p.marks[3 * i + 2][0]);
        let (kind, cx, cy, r) = (m0[0], m0[1], m0[2], m0[3]);
        let v = if kind == super::dust::HAIR {
            let ext = 3.0 * r;
            if px < cx.min(m1[0]).min(m1[2]) - ext || px > cx.max(m1[0]).max(m1[2]) + ext || py < cy.min(m1[1]).min(m1[3]) - ext || py > cy.max(m1[1]).max(m1[3]) + ext { continue; }
            // The quadratic curve as 8 straight segments.
            let at = |t: f32| { let u = 1.0 - t; (u * u * cx + 2.0 * u * t * m1[0] + t * t * m1[2], u * u * cy + 2.0 * u * t * m1[1] + t * t * m1[3]) };
            let mut d2 = f32::MAX;
            let mut a = at(0.0);
            for k in 1..=8 {
                let b = at(k as f32 / 8.0);
                d2 = d2.min(seg_d2(px, py, a.0, a.1, b.0, b.1));
                a = b;
            }
            s * (-d2 / (2.0 * r * r)).exp()
        } else {
            let (dx, dy) = (px - cx, py - cy);
            if dx.abs() > 3.0 * r || dy.abs() > 3.0 * r { continue; }
            let d2 = dx * dx + dy * dy;
            if kind == super::dust::DROP {
                let th = dy.atan2(dx);
                let rt = r * (1.0 + m1[0] * (th + m1[1]).cos() + m1[2] * (2.0 * th + m1[3]).cos());
                s * (1.0 - sstep(0.8, 1.2, d2.sqrt() / rt))
            } else {
                s * (-d2 / (2.0 * r * r)).exp()
            }
        };
        keep *= 1.0 - v;
    }
    1.0 - keep
}

pub fn render(src: &[[f32; 4]], w: usize, h: usize, p: &FilmParams) -> Vec<[f32; 4]> {
    let noise = (p.flags & FLAG_GRAIN != 0).then(|| noise_field(w, h, p));
    let halo = (p.flags & FLAG_HALATION != 0).then(|| halo_field(src, w, h, p));
    let soft = (p.flags & FLAG_SOFTEN != 0).then(|| soft_field(src, w, h, p));
    let bw = p.flags & FLAG_BW != 0;
    let mut out = vec![[0f32; 4]; w * h];
    for y in 0..h { for x in 0..w {
        let c = src[y * w + x];
        let mut lin = match &soft { Some(s) => s[y * w + x], None => [decode(c[0]), decode(c[1]), decode(c[2])] };
        if let Some(field) = &halo {
            let f = p.halo_f as f32;
            let hv = sample_halo(field, p, (x as f32 + 0.5) / f, (y as f32 + 0.5) / f);
            for i in 0..3 { lin[i] += p.halo_strength * hv * p.halo_tint[i]; }
        }
        if bw {
            let l = p.sens[0][0] * lin[0] + p.sens[0][1] * lin[1] + p.sens[0][2] * lin[2];
            lin = [l; 3];
        }
        let mut u = [0f32; 3];
        if p.flags & FLAG_TONE != 0 {
            for i in 0..3 {
                let e = p.sens[i][0] * lin[0] + p.sens[i][1] * lin[1] + p.sens[i][2] * lin[2];
                let log_e = e.max(1e-5).log10() + p.fit_b;
                let d = p.u_min[i] + p.range[i] / (1.0 + (-p.k[i] * (log_e - p.log_e0[i])).exp());
                let film = p.fit_umin_a + p.fit_s * (d - p.fit_umin_a);
                let plain = encode(lin[i].max(0.0));
                u[i] = plain + p.tone_mix * (film - plain);
            }
        } else {
            for i in 0..3 { u[i] = encode(lin[i].max(0.0)); }
        }
        let mut o = if p.flags & FLAG_TONE != 0 {
            [0, 1, 2].map(|i| (p.cross[i][0] * u[0] + p.cross[i][1] * u[1] + p.cross[i][2] * u[2]).clamp(0.0, 1.0))
        } else {
            u.map(|v| v.clamp(0.0, 1.0))
        };
        // Grain after crosstalk: the saturating matrix would turn independent layer noise into colour noise.
        if let Some(n) = &noise {
            let n = n[y * w + x];
            for i in 0..3 {
                let sd = std_of(p, o[i]);
                o[i] = (o[i] + sd * n[if bw { 0 } else { i }]).clamp(0.0, 1.0);
            }
        }
        // Dust last: it blocks light on the negative, so it is white and has no halation.
        if p.flags & FLAG_DUST != 0 {
            let m = dust_at(p, x as f32 + 0.5, y as f32 + 0.5);
            if m > 0.0 { for v in o.iter_mut() { *v += m * (1.0 - *v); } }
        }
        out[y * w + x] = [o[0], o[1], o[2], c[3]];
    } }
    out
}
