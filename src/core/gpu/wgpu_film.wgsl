// Copyright © 2026 Gyroflow
// Film chain. Mirror of `film::reference` (Rust) and opencl_film.cl.
// SCALAR (f32 or u32) and FILM_ROUND (round, or nothing for f32) are substituted by wgpu.rs.

struct FilmParams {
    width: i32, height: i32, stride: i32, flags: u32,
    halo_f: i32, halo_w: i32, halo_h: i32, halo_radius: i32,
    grain_radius: i32, max_value: f32, grain_k: f32, grain_sigma: f32,
    halo_sigma: f32, halo_strength: f32, inv_p: f32, fit_b: f32,
    fit_s: f32, fit_umin_a: f32, tone_mix: f32, fine_k: f32,
    fine_sigma: f32, fine_radius: i32, grain_common: f32, grain_indep: f32,
    soft_sigma: f32, soft_radius: i32, dust_count: i32, pad2: f32,
    seeds: vec4<u32>,
    halo_tint: vec4<f32>, log_e0: vec4<f32>, k: vec4<f32>, u_min: vec4<f32>, range: vec4<f32>,
    sens: array<vec4<f32>, 3>,
    cross: array<vec4<f32>, 3>,
    std_table: array<vec4<f32>, 64>,
    marks: array<vec4<f32>, 48>,
}

@group(0) @binding(0) var<uniform> p: FilmParams;
@group(0) @binding(1) var src: texture_2d<SCALAR>;
@group(0) @binding(2) var aux_a: texture_2d<f32>;
@group(0) @binding(3) var aux_b: texture_2d<f32>;
@group(0) @binding(4) var aux_c: texture_2d<f32>;

const FILM_TONE: u32 = 1u;
const FILM_GRAIN: u32 = 2u;
const FILM_HALO: u32 = 4u;
const FILM_BW: u32 = 8u;
const FILM_SOFTEN: u32 = 16u;

@vertex
fn film_vertex(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 4>(vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, 1.0));
    return vec4<f32>(pos[i], 0.0, 1.0);
}

fn pcg(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
fn hash4(a: u32, b: u32, c: u32, d: u32) -> u32 { return pcg(a ^ pcg(b ^ pcg(c ^ pcg(d)))); }
fn film_gauss(h: u32) -> f32 {
    let h1 = pcg(h);
    let h2 = pcg(h1);
    let u1 = max(f32(h1 >> 8u) / 16777216.0, 1.0 / 16777216.0);
    let u2 = f32(h2 >> 8u) / 16777216.0;
    return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
}
fn dec(v: f32) -> f32 { if (v <= 0.04045) { return v / 12.92; } return pow((v + 0.055) / 1.055, 2.4); }
fn enc(x: f32) -> f32 { if (x <= 0.0031308) { return x * 12.92; } return 1.055 * pow(x, 1.0 / 2.4) - 0.055; }
fn sstep(a: f32, b: f32, x: f32) -> f32 { let t = clamp((x - a) / (b - a), 0.0, 1.0); return t * t * (3.0 - 2.0 * t); }
fn gw(k: i32, s: f32) -> f32 { return exp(-f32(k * k) / (2.0 * s * s)); }
fn export_px(x: i32) -> u32 { return u32(i32(floor((f32(x) + 0.5) * p.inv_p))); }
fn load_px(x: i32, y: i32) -> vec4<f32> { return vec4<f32>(textureLoad(src, vec2<i32>(x, y), 0)) / p.max_value; }

// H1
@fragment
fn film_halo_source(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let i = i32(pos.x); let j = i32(pos.y); let f = p.halo_f;
    var s = 0.0;
    for (var b = 0; b < f; b = b + 1) {
        for (var a = 0; a < f; a = a + 1) {
            let c = load_px(min(i * f + a, p.width - 1), min(j * f + b, p.height - 1));
            let y = 0.2126 * dec(c.x) + 0.7152 * dec(c.y) + 0.0722 * dec(c.z);
            s = s + sstep(0.75, 1.0, y) * y;
        }
    }
    return vec4<f32>(s / f32(f * f), 0.0, 0.0, 0.0);
}

fn halo_blur(pos: vec4<f32>, horizontal: bool) -> vec4<f32> {
    let i = i32(pos.x); let j = i32(pos.y); let r = p.halo_radius;
    var s = 0.0; var ws = 0.0;
    for (var t = -r; t <= r; t = t + 1) {
        let w = gw(t, p.halo_sigma);
        var c = vec2<i32>(i, clamp(j + t, 0, p.halo_h - 1));
        if (horizontal) { c = vec2<i32>(clamp(i + t, 0, p.halo_w - 1), j); }
        s = s + w * textureLoad(aux_a, c, 0).x;
        ws = ws + w;
    }
    return vec4<f32>(s / ws, 0.0, 0.0, 0.0);
}
// H2, H3
@fragment fn film_halo_blur_x(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> { return halo_blur(pos, true); }
@fragment fn film_halo_blur_y(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> { return halo_blur(pos, false); }

// G1: B&W one field, colour three layers plus the shared one in w.
@fragment
fn film_noise_blur_x(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let x = i32(pos.x); let y = i32(pos.y); let r = p.grain_radius;
    var layers = 4;
    if ((p.flags & FILM_BW) != 0u) { layers = 1; }
    let ey = export_px(y);
    var n = vec4<f32>(0.0); var ws = 0.0;
    for (var t = -r; t <= r; t = t + 1) {
        let w = gw(t, p.grain_sigma);
        let ex = export_px(clamp(x + t, 0, p.width - 1));
        for (var l = 0; l < layers; l = l + 1) {
            n[l] = n[l] + w * film_gauss(hash4(ex, ey, p.seeds[l], 0x3C6EF372u));
        }
        ws = ws + w;
    }
    return n / ws;
}

// S1: the image in linear light, blurred horizontally by the film's own resolution.
@fragment
fn film_soften_x(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let x = i32(pos.x); let y = i32(pos.y); let r = p.soft_radius;
    var s = vec4<f32>(0.0); var ws = 0.0;
    for (var t = -r; t <= r; t = t + 1) {
        let w = gw(t, p.soft_sigma);
        let c = load_px(clamp(x + t, 0, p.width - 1), y);
        s = s + w * vec4<f32>(dec(c.x), dec(c.y), dec(c.z), 0.0);
        ws = ws + w;
    }
    return s / ws;
}

fn sample_halo(hx: f32, hy: f32) -> f32 {
    let fx = hx - 0.5; let fy = hy - 0.5;
    let x0 = i32(floor(fx)); let y0 = i32(floor(fy));
    let tx = fx - f32(x0); let ty = fy - f32(y0);
    let xa = clamp(x0, 0, p.halo_w - 1); let xb = clamp(x0 + 1, 0, p.halo_w - 1);
    let ya = clamp(y0, 0, p.halo_h - 1); let yb = clamp(y0 + 1, 0, p.halo_h - 1);
    let h = aux_b;
    return (textureLoad(h, vec2<i32>(xa, ya), 0).x * (1.0 - tx) + textureLoad(h, vec2<i32>(xb, ya), 0).x * tx) * (1.0 - ty)
         + (textureLoad(h, vec2<i32>(xa, yb), 0).x * (1.0 - tx) + textureLoad(h, vec2<i32>(xb, yb), 0).x * tx) * ty;
}

fn seg_d2(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let dx = bx - ax; let dy = by - ay; let l2 = dx * dx + dy * dy;
    var t = 0.0;
    if (l2 > 0.0) { t = clamp(((px - ax) * dx + (py - ay) * dy) / l2, 0.0, 1.0); }
    let qx = ax + t * dx - px; let qy = ay + t * dy - py;
    return qx * qx + qy * qy;
}
// Mirrors `reference::dust_at`.
fn dust_at(px: f32, py: f32) -> f32 {
    var keep = 1.0;
    let n = min(max(p.dust_count, 0), 16);
    for (var i = 0; i < n; i = i + 1) {
        let m0 = p.marks[3 * i]; let m1 = p.marks[3 * i + 1];
        let s = p.marks[3 * i + 2].x; let cx = m0.y; let cy = m0.z; let r = m0.w;
        var v = 0.0;
        if (m0.x == 1.0) {
            let ext = 3.0 * r;
            if (px < min(min(cx, m1.x), m1.z) - ext || px > max(max(cx, m1.x), m1.z) + ext || py < min(min(cy, m1.y), m1.w) - ext || py > max(max(cy, m1.y), m1.w) + ext) { continue; }
            var d2 = 3.4e38; var ax = cx; var ay = cy;
            for (var k = 1; k <= 8; k = k + 1) {
                let t = f32(k) / 8.0; let u = 1.0 - t;
                let bx = u * u * cx + 2.0 * u * t * m1.x + t * t * m1.z; let by = u * u * cy + 2.0 * u * t * m1.y + t * t * m1.w;
                d2 = min(d2, seg_d2(px, py, ax, ay, bx, by));
                ax = bx; ay = by;
            }
            v = s * exp(-d2 / (2.0 * r * r));
        } else {
            let dx = px - cx; let dy = py - cy;
            if (abs(dx) > 3.0 * r || abs(dy) > 3.0 * r) { continue; }
            let d2 = dx * dx + dy * dy;
            if (m0.x == 2.0) {
                let th = atan2(dy, dx);
                let rt = r * (1.0 + m1.x * cos(th + m1.y) + m1.z * cos(2.0 * th + m1.w));
                v = s * (1.0 - sstep(0.8, 1.2, sqrt(d2) / rt));
            } else {
                v = s * exp(-d2 / (2.0 * r * r));
            }
        }
        keep = keep * (1.0 - v);
    }
    return 1.0 - keep;
}

// G2: aux_a = G1 noise, aux_b = halo field, aux_c = S1 soft image.
@fragment
fn film_apply(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<SCALAR> {
    let x = i32(pos.x); let y = i32(pos.y);
    let c = load_px(x, y);
    var lin = vec3<f32>(dec(c.x), dec(c.y), dec(c.z));
    if ((p.flags & FILM_SOFTEN) != 0u) {
        let r = p.soft_radius;
        var s = vec4<f32>(0.0); var ws = 0.0;
        for (var t = -r; t <= r; t = t + 1) {
            let w = gw(t, p.soft_sigma);
            s = s + w * textureLoad(aux_c, vec2<i32>(x, clamp(y + t, 0, p.height - 1)), 0);
            ws = ws + w;
        }
        lin = (s / ws).xyz;
    }
    if ((p.flags & FILM_HALO) != 0u) {
        let f = f32(p.halo_f);
        lin = lin + p.halo_strength * sample_halo((f32(x) + 0.5) / f, (f32(y) + 0.5) / f) * p.halo_tint.xyz;
    }
    if ((p.flags & FILM_BW) != 0u) {
        lin = vec3<f32>(dot(p.sens[0].xyz, lin));
    }
    var u = vec3<f32>(0.0);
    for (var i = 0; i < 3; i = i + 1) {
        if ((p.flags & FILM_TONE) != 0u) {
            let e = dot(p.sens[i].xyz, lin);
            let log_e = log(max(e, 1e-5)) / log(10.0) + p.fit_b;
            let d = p.u_min[i] + p.range[i] / (1.0 + exp(-p.k[i] * (log_e - p.log_e0[i])));
            let film = p.fit_umin_a + p.fit_s * (d - p.fit_umin_a);
            let plain = enc(max(lin[i], 0.0));
            u[i] = plain + p.tone_mix * (film - plain);
        } else {
            u[i] = enc(max(lin[i], 0.0));
        }
    }
    var o = clamp(u, vec3<f32>(0.0), vec3<f32>(1.0));
    if ((p.flags & FILM_TONE) != 0u) {
        o = clamp(vec3<f32>(dot(p.cross[0].xyz, u), dot(p.cross[1].xyz, u), dot(p.cross[2].xyz, u)), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    // Grain after crosstalk: the saturating matrix would turn independent layer noise into colour noise.
    if ((p.flags & FILM_GRAIN) != 0u) {
        let r = p.grain_radius;
        var n = vec4<f32>(0.0); var ws = 0.0;
        for (var t = -r; t <= r; t = t + 1) {
            let w = gw(t, p.grain_sigma);
            n = n + w * textureLoad(aux_a, vec2<i32>(x, clamp(y + t, 0, p.height - 1)), 0);
            ws = ws + w;
        }
        n = n / ws;
        let bw = (p.flags & FILM_BW) != 0u;
        var layers = 4;
        if (bw) { layers = 1; }
        // Fine dye-cloud field: a small 2-D kernel straight on the hashed noise.
        let rf = p.fine_radius;
        var wsf = 0.0;
        for (var t = -rf; t <= rf; t = t + 1) { wsf = wsf + gw(t, p.fine_sigma); }
        var fine = vec4<f32>(0.0);
        for (var j = -rf; j <= rf; j = j + 1) {
            let ey = export_px(clamp(y + j, 0, p.height - 1));
            var row = vec4<f32>(0.0);
            for (var i = -rf; i <= rf; i = i + 1) {
                let ex = export_px(clamp(x + i, 0, p.width - 1));
                let wi = gw(i, p.fine_sigma) / wsf;
                for (var l = 0; l < layers; l = l + 1) {
                    row[l] = row[l] + wi * film_gauss(hash4(ex, ey, p.seeds[l], 0x9E3779B9u));
                }
            }
            fine = fine + (gw(j, p.fine_sigma) / wsf) * row;
        }
        let g4 = p.grain_k * n + p.fine_k * fine;
        // Colour layers share most of their grain; B&W has the one field.
        var g = p.grain_common * vec3<f32>(g4.w) + p.grain_indep * g4.xyz;
        if (bw) { g = vec3<f32>(g4.x); }
        for (var i = 0; i < 3; i = i + 1) {
            // Linear between table entries; mirrors `reference::std_of`.
            let fu = o[i] * 200.0;
            let i0 = min(i32(floor(fu)), 199);
            let i1 = i0 + 1;
            let tt = fu - f32(i0);
            let sd = p.std_table[i0 / 4][i0 % 4] * (1.0 - tt) + p.std_table[i1 / 4][i1 % 4] * tt;
            o[i] = clamp(o[i] + sd * g[i], 0.0, 1.0);
        }
    }
    // Dust last: white, no halation.
    if ((p.flags & 32u) != 0u) {
        let m = dust_at(f32(x) + 0.5, f32(y) + 0.5);
        if (m > 0.0) { o = o + m * (vec3<f32>(1.0) - o); }
    }
    return vec4<SCALAR>(FILM_ROUND(vec4<f32>(o, c.w) * p.max_value));
}
