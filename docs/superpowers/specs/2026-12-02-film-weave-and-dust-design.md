# Film: frame wiggle and dust — design

## Intent

The film simulation (Film panel: stock, format, tone, grain, halation) makes graded footage look
shot on film. Watching real reference footage (a scanned negative, small gauge), two things it
still lacks stood out:

- **Frame wiggle (gate weave):** the picture shifts slightly from frame to frame, as film does in
  a camera gate.
- **Dust:** every frame carries a few small white specks, and occasionally a hair or a drop of
  something. On a scanned or printed negative anything that blocks light comes out **white**.
  The user specifically noticed near-white specks with no halation around them.

Both follow the format the way grain now does: sizes are in µm on the film, so Super 8 shows them
most and 35 mm / 120 least.

## Goals

- Two new film options, each with an on/off and an amount slider, in the Film panel under the
  existing Grain and Halation rows.
- Deterministic: the same clip and frame give the same wiggle and dust in preview and export, and
  on OpenCL, wgpu and the CPU reference.
- Saved in the project file's `film` section; old projects load with both off.

## Non-goals

- Black dust (reversal film, e.g. projected Kodachrome). Out of scope for now; the drawing should
  not make it hard to add later (a sign on the mark's value).
- Scratches running down many frames, flicker, frame-line/perf visibility, splices.
- Rotation or scale wobble: wiggle is translation only.

## Anti-goals (would make it a failure even if it works)

- Frame edges (black or repeated border) coming into view because of the wiggle.
- Dust that looks like dead or stuck pixels: hard square single pixels, or the same speck in the
  same place on consecutive frames.
- Halation around dust specks: they are added after halation.
- Preview and export disagreeing.

## Behaviour

### Frame wiggle

- Mostly **vertical jitter** (the claw pulls each frame down a slightly different amount),
  independent per frame: σ ≈ 10 µm on the film at amount 100 %.
- A smaller, **slower sideways weave**: σ ≈ 5 µm, smooth over roughly a second (e.g. a
  low-pass-filtered random walk or a sum of a few slow sinusoids with random phases per clip).
- Converted to output pixels with the same µm-per-pixel as grain: `gate_mm·1000 / export_short`.
  At a 1080 short side, amount 100 %: Super 8 ≈ 2.7 px vertical σ, 35 mm ≈ 0.45 px.
- Amount slider 0–200 %, default 100 %.
- The strong jitter runs along the frame's **short side**, the film's transport direction
  (image-vertical for landscape output, image-horizontal for portrait), and the slow weave along
  the long side. This matches the µm conversion, which already treats the short side as the
  gate height. *(Designer's call.)*
- Seeded from the clip seed (`FilmContext::seed`) and frame number, like grain.

### Dust

All marks are white (they lift the pixel toward 1.0), soft-edged, sized in µm on the film,
and drawn after grain, halation, tone and crosstalk: the very last step before output.

| Kind | How often (amount 100 %) | Size on film | Lifetime | Look |
|---|---|---|---|---|
| Speck | 1–4 per frame, mean ≈ 2.5 (Poisson, then at least 1) | 8–40 µm across (about a grain clump up to a few) | 1 frame | Mostly a soft light lift (peak ≈ 0.3–0.6 toward white); about 1 in 20 near-white (≈ 0.9–1.0) |
| Hair / fibre | about 1 per 4 s | 3–8 µm thick, 0.3–1.5 mm long, gently curved | 1 frame | Thin white curved line |
| Drop / blotch | about 1 per 20 s | 60–200 µm across, irregular | 1 frame (user, 2026-12-03: it is on the film, not the scanner) | Larger soft white shape |

- Amount slider 0–200 %, default 100 %, scaling how often marks appear (not their size).
- Speck count per frame at amount `a`: Poisson with mean `2.5·a`, clamped to at least 1 when
  `a ≥ 1` (so 100 % matches the reference: never a clean frame) and at least 0 below that (so the
  slider can thin dust out), and at most `ceil(4·a)`. Hairs and drops: their rates times `a`.
  *(Designer's call; the user described the reference at its natural level, not the slider.)*
- Every mark lasts one frame, so none needs to follow the wiggle.
- Sizes convert to pixels with the same µm-per-pixel as grain; a mark below ~0.7 px is drawn at
  ~0.7 px with reduced strength so it never aliases into a hard pixel.
- In the preview at reduced size (`p < 1`) marks scale down with the image, like grain.

## Approaches considered

**Wiggle — where the shift happens.**

1. **In the stabilization warp (chosen).** Add the per-frame offset to `KernelParams::translation2d`
   (output-pixel units, added to `out_pos` before the lens/rotation mapping in all backends).
   One resample, the film code owns the maths, the warp only applies it.
2. In the film chain: shift the finished frame in the film shader. Rejected: a second resample
   softens the image and the shifted-in edge has to be invented.

The user chose 1.

**Dust — how it is drawn.** One sensible way: generate each frame's marks on the CPU (positions,
sizes, shapes, strengths) from the clip seed and frame number, upload them as a short list with the
film params, and have the film apply pass add each mark's contribution to the pixels it covers.
Drawing them on the CPU over the output buffer was rejected: the film chain runs on the GPU and the
frame is not on the CPU at that point in the preview.

## How (decided)

- **Settings:** `FilmSettings` gains `weave: bool`, `weave_amount: f64` (0..2, default 1),
  `dust: bool`, `dust_amount: f64` (0..2, default 1). Both toggles default **off** (new look, and
  old projects must not change). They go through the existing `set_flag` / `set_param` /
  `to_json` / `apply_json` and so through `controller.set_film_flag` / `set_film_param`, the
  project file and the export manager clone with no new controller API.
- **Wiggle placement:** where `lib.rs` fills `transform.film` from the film context
  (`frame_params`), it also adds the context's wiggle offset for that frame to
  `transform.kernel_params.translation2d`. The offset comes from a new `FilmContext` method
  (output px, for the buffer size it is given, scaled like the preview factor `p`).
  So wiggle runs exactly when the film chain's context exists (graded output, SDR), following the
  same gate as the rest of the film options.
- **Edges:** when wiggle is on, the frame is zoomed in just enough that the wiggle can never show
  an edge: by the wiggle's maximum offset (clamped at 3σ per axis) on each side. The offset itself
  is clamped to that same 3σ. Mechanism is the builder's choice (scaling the kernel's `fov`, or an
  equivalent), but the result must hold on a crop with zero stabilization margin.
- **Dust params:** a fixed-size array of marks appended to `FilmParams` (and mirrored in
  `opencl_film.cl` / `wgpu_film.wgsl`), with a count; a flag `FLAG_DUST`. Cap: 16 marks per frame
  (specks are ≤ 4 at 100 %, ≤ 8 at 200 %, plus at most one hair and one drop; anything beyond the
  cap is dropped). Hairs are stored as a short quadratic curve (three points) plus thickness.
- **Order in the apply pass:** soften → halation → tone/curve → crosstalk → grain → **dust**.
- **CPU reference** (`film::reference`) renders dust the same way; GPU tests compare both kernels
  to it as today (≤ 1 code at 16 bit), with a frame that has every mark kind on screen.
- **CLI:** `--film-weave <amount>` and `--film-dust <amount>` set the toggle on and the amount,
  next to the existing `--film-grain` etc.
- **UI:** two checkboxes and two sliders in `Film.qml`, following the Grain/Halation pattern, with
  tooltips: Wiggle ("Frame-to-frame unsteadiness of film in the camera gate") and Dust ("White
  specks, hairs and the occasional drop, as on a scanned negative").

- **Both render paths:** the preview fills `transform.film` in `lib.rs` (`process_pixels`), the
  export in `src/rendering/mod.rs`; wiggle and its edge zoom go in both.
- **Either option alone keeps the chain running:** `FilmContext::new` and `FilmParams::is_active`
  count wiggle and dust as parts, like tone, grain and halation.
- **Edge zoom and the adaptive-zoom centre:** `translation2d` already carries the adaptive-zoom
  centre divided by `fov` (`frame_transform.rs`); if the edge zoom changes `fov`, that term is
  recomputed for the new `fov` before the wiggle offset is added.
- **Stabilization bypassed in the preview:** wiggle still applies (it is added after the bypass
  zeroes `translation2d`), since it belongs to the film look, not the stabilization.
- **Lift:** a mark of strength `s` at a pixel sets `o = o + s·(1 − o)` in output space.

## Left to the builder

- The exact random processes (Poisson sampling, size distributions within the ranges above, the
  slow sideways weave's shape), as long as they are deterministic from (clip seed, frame).
- The soft-edge profile of specks and drops (Gaussian or smoothstep), and how irregular drops look.
- How a mark's per-pixel cost is kept low (e.g. bounding-box test before evaluating).
- Exact placement of the new fields in `FilmParams`, keeping the 16-byte row layout and the layout
  test in `film/mod.rs` updated.
