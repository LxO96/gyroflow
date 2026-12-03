# Film Wiggle and Dust Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add two film options, frame wiggle (gate weave) and white dust (specks, hairs, drops), sized in µm on the film and deterministic per clip and frame.

**Architecture:** Wiggle is a per-frame output-pixel offset plus a small edge-covering zoom, computed by the film module and applied to the main warp's `KernelParams` (`translation2d`, `fov`) where the preview and the export fill `transform.film`. Dust marks are generated on the CPU per frame into a fixed array in `FilmParams` and drawn as the last step of the film apply pass (CPU reference, OpenCL, wgpu).

**Tech Stack:** Rust (gyroflow-core), OpenCL C, WGSL, QML, argh CLI.

**Spec:** `docs/superpowers/specs/2026-12-02-film-weave-and-dust-design.md`

## Global Constraints

- Build and test with the env from `.superpowers/sdd/2026-08-03-color-lut/build-env.ps1` (dot-source it); never bare `cargo` at the repo root. Unit tests: `cd src/core; cargo test film`. GPU tests: `$env:RUSTFLAGS = "-L native=C:/Users/Leo/Gits/gyroflow/ext/vcpkg/installed/x64-windows/lib"; cargo test --features use-opencl film_gpu -- --ignored --nocapture`.
- All touched files are LF; edit with the Edit tool or a UTF-8 Python script (`open(..., encoding='utf-8', newline='')`), never `sed -i` or `Set-Content`.
- Do not commit: the user commits. Each task ends with tests green instead.
- µm per render pixel is `gate_mm·1000 / (export_short·p)`, `p = min(1, buf_short / export_short)`, exactly as grain uses it (`FilmContext::frame_params`).
- Both new toggles default **off**; amounts 0..2, default 1, clamped like `grain_amount`.
- GPU kernels must match `film::reference` to ≤ 1 code at 16 bit, as the existing GPU tests assert.
- Wiggle: short-side jitter σ 10 µm independent per frame; long-side weave σ 5 µm, smooth over ~1 s; each axis clamped to 3σ; zoom covers the 3σ offset on each side.
- Dust: specks Poisson mean `2.5·a`, at least 1 when `a ≥ 1`, at most `ceil(4·a)`, 8–40 µm across, peak 0.3–0.6 with 1 in 20 at 0.9–1.0; hairs `a` per 4 s, 3–8 µm thick, 0.3–1.5 mm long; drops `a` per 20 s, 60–200 µm, 2–4 frames, moving with the wiggle; marks under 0.7 px are drawn at 0.7 px with strength × (size/0.7)²; lift `o = o + s·(1 − o)`; drawn after grain.

## Review Focus

1. Portrait output (9:16): jitter must run along the image's short side (x), weave along y. Test in Task 2.
2. Zero-margin crop with wiggle at 200 %: no edge may show. Test in Task 2 (zoom ≥ needed per axis).
3. Dust alone or wiggle alone (tone, grain, halation all off) must still run the chain. Test in Task 1.
4. Preview at 1/4 size (`p = 0.25`): wiggle offset and mark sizes scale by `p`. Tests in Tasks 2 and 3.
5. Frame 0 and clip start: drops that would have started before frame 0 must not index negative frames or panic. Test in Task 3.

---

### Task 1: Settings for wiggle and dust

**Files:**
- Modify: `src/core/film/mod.rs` (`FilmSettings`, its `Default`, `set_param`, `set_flag`, `to_json`, `apply_json`, `FilmContext::new`; tests)
- Modify: `src/core/film/params.rs` (`FLAG_DUST`, `is_active`)

**Interfaces:**
- Produces: `FilmSettings { weave: bool, weave_amount: f64, dust: bool, dust_amount: f64, .. }`; JSON keys `"weave"`, `"weave_amount"`, `"dust"`, `"dust_amount"`; `params::FLAG_DUST: u32 = 32`; `FilmContext::weave_on(&self) -> bool`, `FilmContext::dust_on(&self) -> bool` (toggle on and amount > 0).

- [ ] **Step 1: Write the failing tests** in `film/mod.rs` tests:

```rust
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
fn wiggle_or_dust_alone_keeps_the_chain() {
    let base = FilmSettings { stock: Some("golden200".into()), tone: false, grain: false, halation: false, ..Default::default() };
    assert!(FilmContext::new(base.clone(), 256, 25.0, "x").is_none());
    assert!(FilmContext::new(FilmSettings { weave: true, ..base.clone() }, 256, 25.0, "x").is_some());
    let c = FilmContext::new(FilmSettings { dust: true, ..base }, 256, 25.0, "x").unwrap();
    assert!(c.frame_params(256, 256, 0, 1.0).is_active());
}
```

- [ ] **Step 2: Run** `cargo test film::tests::weave` and `film::tests::wiggle` — expect compile errors (fields missing).
- [ ] **Step 3: Implement** the fields and flag. `FilmContext::new` treats `weave_on || dust_on` as parts alongside tone/grain/halation. `is_active` includes `FLAG_DUST`. (Task 3 sets `FLAG_DUST` in `frame_params`; until then make `frame_params` set `FLAG_DUST` when `dust_on()` so the second test passes.)
- [ ] **Step 4: Run** `cargo test film` — all pass, including the existing `settings_round_trip_and_clamp`.

---

### Task 2: Wiggle offset and zoom, applied to the warp

**Files:**
- Create: `src/core/film/weave.rs`
- Modify: `src/core/film/mod.rs` (`pub mod weave;`, `FilmContext::weave_for`)
- Modify: `src/core/lib.rs:1292-1294` (preview), `src/rendering/mod.rs:1146-1149` (export)

**Interfaces:**
- Consumes: `FilmContext::weave_on()`, `FilmContext::{seed, fps, export_short, settings}`.
- Produces:
  - `pub struct Weave { pub offset: [f32; 2], pub zoom: f32 }` in `film::weave`, `offset` in render px (image x, y), `zoom ≥ 1`.
  - `impl Weave { pub fn apply(&self, kp: &mut crate::stabilization::KernelParams) }`: `kp.fov /= zoom`; `kp.translation2d = [t.x·zoom + offset.x, t.y·zoom + offset.y]` (the existing adaptive-zoom centre term is divided by `fov`, so it scales with the zoom).
  - `FilmContext::weave_for(&self, buf_w: usize, buf_h: usize, source_timestamp_us: i64) -> Option<Weave>` — `None` when wiggle is off.
  - `pub const JITTER_UM: f64 = 10.0; pub const WEAVE_UM: f64 = 5.0;`
  - `pub(crate) fn frame_offset_um(seed: u32, frame: u32, fps: f64) -> (f64, f64)` — (short-side jitter, long-side weave) in µm at amount 1, unclamped; the slow weave is a sum of three sinusoids with clip-seeded frequencies in 0.3–1.5 Hz and random phases, scaled to σ = `WEAVE_UM` (σ of a sum of three unit sinusoids is √1.5).

- [ ] **Step 1: Write the failing tests** in `weave.rs`:

```rust
#[test] fn jitter_and_weave_have_their_sigma_and_weave_is_slow() {
    // 5000 frames at 25 fps: jitter σ ≈ 10 µm with lag-1 ≈ 0; weave σ ≈ 5 µm with lag-1 > 0.9.
}
#[test] fn offsets_are_clamped_to_three_sigma_and_scaled_by_amount_format_and_preview() {
    // Super 8, 1920x1080 export, amount 2: |offset.y| ≤ 3·10·2 µm in px (1080/4010 px per µm), |offset.x| ≤ 3·5·2 µm.
    // Same frame with a 480x270 buffer: offset is exactly 1/4.
}
#[test] fn portrait_jitter_runs_along_x() {
    // 1080x1920 export: the per-frame (jittery) component is in offset[0]; offset[1] is the slow one.
}
#[test] fn zoom_covers_the_largest_offset_on_every_side() {
    // zoom ≥ max(1 + 2·max_x/W, 1 + 2·max_y/H) for the clamped maxima at that amount; zoom == 1 at amount 0.
}
#[test] fn apply_scales_the_zoom_centre_and_adds_the_offset() {
    // kp.fov = 2, translation2d = [4, -2]; Weave { offset: [1, 3], zoom: 1.25 } → fov 1.6, translation2d [6, 0.5].
}
#[test] fn deterministic_per_clip_and_frame() { /* same seed/frame twice → equal; next frame → different. */ }
```

- [ ] **Step 2: Run** `cargo test film::weave` — fails (module missing).
- [ ] **Step 3: Implement** `weave.rs` and `FilmContext::weave_for`. Frame number from `source_timestamp_us` exactly as `frame_params` does. Jitter from `noise::gaussian(hash4(seed, frame, 0x57, 1))`. Px per µm = `1 / pitch_um` with the grain's `pitch_um`. Short side = the smaller of the buffer's w and h; on a tie use y.
- [ ] **Step 4: Hook it in.** In both `lib.rs` and `rendering/mod.rs`, right after `transform.film = ctx.frame_params(..)`: `if let Some(w) = ctx.weave_for(w, h, source_timestamp_us) { w.apply(&mut transform.kernel_params); }` with the same buffer size passed to `frame_params`.
- [ ] **Step 5: Run** `cargo test film` and the GPU tests — all pass.

---

### Task 3: Dust marks per frame

**Files:**
- Create: `src/core/film/dust.rs`
- Modify: `src/core/film/params.rs` (mark array), `src/core/film/mod.rs` (`frame_params` fills it; layout test), `src/core/gpu/opencl_film.cl` and `src/core/gpu/wgpu_film.wgsl` (struct mirror only)

**Interfaces:**
- Consumes: `FilmContext::{seed, fps, dust_on, weave_for}`, `params::FLAG_DUST`.
- Produces:
  - `FilmParams` gains `pub dust_count: i32` (replacing `_pad1`) and, after `std_table`, `pub marks: [[f32; 4]; 3 * MAX_MARKS]` with `pub const MAX_MARKS: usize = 16;`. Mark `i` is rows `3i..3i+3`:
    - row 0: `[kind, x0, y0, r]` — kind 0 speck, 1 hair, 2 drop; centre or first point and radius (half thickness for hairs), render px.
    - row 1: `[x1, y1, x2, y2]` — hair control and end points; for drops `[a1, phase1, a2, phase2]` (radius modulation `r·(1 + a1·cos(θ+phase1) + a2·cos(2θ+phase2))`, |a| ≤ 0.25).
    - row 2: `[strength, 0, 0, 0]`.
  - `pub fn marks(seed: u32, frame: u32, fps: f64, amount: f64, buf_w: usize, buf_h: usize, pitch_um: f64, drift: impl Fn(u32) -> [f32; 2]) -> Vec<[[f32; 4]; 3]>` in `film::dust` — at most `MAX_MARKS`; `drift(f)` is the wiggle offset in render px of frame `f` (zero when wiggle is off). Drops sit on the film, so a drop is drawn at `start_pos − drift(frame)`, where `start_pos` is its place in the unshifted frame.
  - Sub-0.7 px rule applied here (radius and strength), so kernels never see a radius under 0.7.

- [ ] **Step 1: Write the failing tests** in `dust.rs`:

```rust
#[test] fn speck_counts_follow_the_amount() {
    // 2000 frames at a=1: every frame 1..=4 specks, mean in 2.2..2.8 (the floor at 1 raises it a little).
    // a=0.4: some frames have 0, none more than 2. a=2: none more than 8.
}
#[test] fn hairs_and_drops_have_their_rates() {
    // 25 fps, a=1, 20000 frames: hairs starting ≈ 20000/(4·25)=200 (±30 %); drops ≈ 40 (±40 %), each 2..=4 frames long.
}
#[test] fn sizes_are_in_microns_and_scale_with_the_preview() {
    // Super 8 at 1080 (3.71 µm/px): speck r in 8/2/3.71..40/2/3.71 px; same frame at p=0.25 → r × 0.25 but ≥ 0.7.
}
#[test] fn tiny_marks_are_widened_and_dimmed_not_shrunk_to_a_pixel() {
    // 120 format at 720 short side: every radius ≥ 0.7, strength ≤ the undimmed value.
}
#[test] fn drops_follow_the_wiggle() {
    // A drop alive on frames f and f+1 is drawn at positions differing by −(drift(f+1) − drift(f)).
}
#[test] fn first_frames_do_not_look_before_frame_zero() { let _ = marks(1, 0, 25.0, 2.0, 64, 64, 10.0, |_| [0.0; 2]); }
#[test] fn deterministic() { /* equal twice; differs next frame */ }
```

Also update `film_params_has_the_layout_every_kernel_mirrors` to the new size and `marks` offset (`size_of` = 1328 + 768 = 2096, `marks` at 1328).

- [ ] **Step 2: Run** `cargo test film::dust` — fails.
- [ ] **Step 3: Implement** `dust.rs`: per-frame draws from `hash4(seed, frame, 0xD5, i)`; drops are found by scanning start frames `frame.saturating_sub(3)..=frame` (each a start with probability `a/(20·fps)`, lifetime 2–4 from its own hash). Brightness: specks 0.3–0.6, with probability 1/20 0.9–1.0; hairs 0.5–0.9; drops 0.6–0.9. `frame_params` sets `FLAG_DUST`, `dust_count` and `marks` when `dust_on()`, with `drift` from `weave_for` (export size scaled by `p`, matching the buffer).
- [ ] **Step 4: Mirror the struct** in `opencl_film.cl` (`int dust_count` in place of `pad1`, `float4 marks[48]` after `std_table`) and `wgpu_film.wgsl` (`dust_count: i32`, `marks: array<vec4<f32>, 48>`), drawing nothing yet.
- [ ] **Step 5: Run** `cargo test film` and the GPU tests — pass.

---

### Task 4: Drawing dust (reference, OpenCL, wgpu)

**Files:**
- Modify: `src/core/film/reference.rs`, `src/core/gpu/opencl_film.cl`, `src/core/gpu/wgpu_film.wgsl`, `src/core/film/tests_gpu.rs`, `src/core/film/mod.rs` (tests)

**Interfaces:**
- Consumes: the mark layout from Task 3.
- Produces: `reference::dust_at(p: &FilmParams, x: f32, y: f32) -> f32` (combined strength 0..1 at a pixel centre), mirrored as `dust_at` in both kernels.

Per mark, at pixel centre `(x + 0.5, y + 0.5)`: skip unless inside the mark's bounding box (+3r). Speck: `s·exp(-d²/(2r²))`. Drop: same with `r` modulated by angle (Task 3 layout), and a flatter top: `s·smoothstep(1.2, 0.8, d/r_θ)`. Hair: distance to the quadratic Bézier via 8 straight segments, `s·exp(-d²/(2r²))`. Marks combine as `1 − Π(1 − s_i)`. Apply after grain: `o = o + m·(1 − o)` per channel.

- [ ] **Step 1: Write the failing tests:**

```rust
// mod.rs
#[test] fn dust_lifts_toward_white_and_only_near_marks() {
    // Grey 0.3 frame, one hand-placed speck (r 2, s 0.8) at (20,20), grain/halation off:
    // pixel (20,20) > 0.8; pixel (40,40) == 0.3 exactly; no channel above 1.
}
#[test] fn dust_is_added_after_halation() {
    // A near-white speck on a dark frame with halation 1: pixels 6 px away equal the no-dust render.
}
// tests_gpu.rs: add `dust_params(max)` = `params(max)` with one speck, one hair and one drop on screen,
// and run it through both existing `matches_the_reference` tests (≤ 1 code at 16 bit, RGBA8 too).
```

- [ ] **Step 2: Run** — fail.
- [ ] **Step 3: Implement** `dust_at` in the reference and both kernels, applied as the last step of `film_apply`.
- [ ] **Step 4: Run** `cargo test film` and the GPU tests — pass, max diff ≤ 1 code.

---

### Task 5: Film panel and CLI

**Files:**
- Modify: `src/ui/menu/Film.qml`, `src/cli.rs`

**Interfaces:**
- Consumes: JSON keys and `set_film_flag` / `set_film_param` names from Task 1.

- [ ] **Step 1: QML.** After the Halation checkbox: `CheckBox { id: weaveCb; text: qsTr("Wiggle"); checked: false; onCheckedChanged: controller.set_film_flag("weave", checked); tooltip: qsTr("Frame-to-frame unsteadiness of film in the camera gate.") }` and `CheckBox { id: dustCb; text: qsTr("Dust"); checked: false; ... "dust" ...; tooltip: qsTr("White specks, hairs and the occasional drop, as on a scanned negative.") }`, both `visible: root.filmOn`. After the Halation slider: `Wiggle amount` and `Dust amount` sliders (`from: 0; to: 200; value: 1.0; defaultValue: 1.0; scaler: 100.0; unit: "%"`), visible when their box is checked, calling `set_film_param("weave_amount"| "dust_amount", value)`. `loadGyroflow` reads all four keys like the existing ones.
- [ ] **Step 2: CLI.** `/// film frame wiggle amount, 0.0 to 2.0 (turns wiggle on)` `film_weave: Option<f64>` and `/// film dust amount, 0.0 to 2.0 (turns dust on)` `film_dust: Option<f64>`; each inserts `"weave": true, "weave_amount": v` (resp. dust).
- [ ] **Step 3: Verify.** `just run`; open a graded clip, Film → Golden 200, Super 8, tick Wiggle and Dust: the picture jitters vertically by a few px with no edge showing, 1–4 specks per frame. Save and reopen the project: both boxes and sliders restored. `gyroflow --help` lists the two flags.
