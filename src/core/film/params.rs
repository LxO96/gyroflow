// Copyright © 2026 Gyroflow

//! The film chain's per-frame uniform block. Mirrored field for field by `FilmParams` in
//! `gpu/opencl_film.cl` and `gpu/wgpu_film.wgsl`: 112 bytes of scalars, then 16-byte rows.

pub const FLAG_TONE: u32 = 1;
pub const FLAG_GRAIN: u32 = 2;
pub const FLAG_HALATION: u32 = 4;
pub const FLAG_BW: u32 = 8;
/// Blur the image by the film and lens's own resolution before anything else.
pub const FLAG_SOFTEN: u32 = 16;
/// Draw white dust marks after everything else.
pub const FLAG_DUST: u32 = 32;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct FilmParams {
    /// Filled by the backend from the buffers it is given.
    pub width: i32, pub height: i32, pub stride: i32, pub flags: u32,
    pub halo_f: i32, pub halo_w: i32, pub halo_h: i32, pub halo_radius: i32,
    /// Grain is two independent noise fields per layer, each blurred to unit variance by
    /// `grain_k` / `fine_k` times its share of the amplitude: clumps (separable blur in two
    /// passes) and fine dye-cloud detail (a small 2-D kernel in the apply pass, radius 0..=2).
    pub grain_radius: i32, pub max_value: f32, pub grain_k: f32, pub grain_sigma: f32,
    pub halo_sigma: f32, pub halo_strength: f32, pub inv_p: f32, pub fit_b: f32,
    pub fit_s: f32, pub fit_umin_a: f32,
    /// 0..1: blend from the grade's own sRGB tone (0) to the stock's curve (1).
    pub tone_mix: f32, pub fine_k: f32,
    /// Colour grain per layer = `grain_common`·shared field + `grain_indep`·its own field.
    pub fine_sigma: f32, pub fine_radius: i32, pub grain_common: f32, pub grain_indep: f32,
    /// How many of `marks` this frame draws.
    pub soft_sigma: f32, pub soft_radius: i32, pub dust_count: i32, pub _pad2: f32,
    pub seeds: [u32; 4],
    pub halo_tint: [f32; 4],
    pub log_e0: [f32; 4],
    pub k: [f32; 4],
    pub u_min: [f32; 4],
    pub range: [f32; 4],
    pub sens: [[f32; 4]; 3],
    pub cross: [[f32; 4]; 3],
    /// Relative grain strength at `u = i / 200`, i in 0..=200, 1 at mid grey; the rest is
    /// padding (WGSL wants vec4 rows).
    pub std_table: [f32; 256],
    /// Dust marks, 3 rows each (`film::dust::Mark`).
    pub marks: [[f32; 4]; 3 * super::dust::MAX_MARKS],
}

impl Default for FilmParams { fn default() -> Self { bytemuck::Zeroable::zeroed() } }

impl FilmParams {
    pub fn is_active(&self) -> bool { self.flags & (FLAG_TONE | FLAG_GRAIN | FLAG_HALATION | FLAG_SOFTEN | FLAG_DUST) != 0 }
}
