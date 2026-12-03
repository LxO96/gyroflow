// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright © 2021-2022 Adrian <adrian.eddy at gmail>

use ocl::*;
use ocl::core::{ ImageDescriptor, MemObjectType, GlTextureTarget };
use parking_lot::RwLock;
use std::ops::DerefMut;
use super::*;
use crate::stabilization::distortion_models::DistortionModel;
use crate::stabilization::KernelParams;

pub struct OclWrapper {
    kernel: Kernel,
    src: Buffer<u8>,
    dst: Buffer<u8>,

    queue: Queue,

    image_src: Option<(ocl::Image::<u8>, u64)>,
    image_dst: Option<(ocl::Image::<u8>, u64)>,

    buf_params: Buffer<u8>,
    buf_drawing: Buffer<u8>,
    buf_mesh_data: Buffer<f32>,
    buf_matrices: Buffer<f32>,
    #[allow(dead_code)] // Written once at creation, then only read by the kernel
    buf_coeffs: Buffer<f32>,

    /// The chroma smoothing pass (`opencl_chroma_filter.cl`), when this output and format
    /// support it: CPU outputs only, not half-float.
    chroma: Option<OclChroma>,
    chroma_warned: std::sync::atomic::AtomicBool,

    /// The film chain's program source, prepared at creation when this output and format can
    /// run it (CPU output, packed RGBA8/16). The chain itself is built on first use: its
    /// buffers are big (16 B/px) and most renders never ask for film.
    film_src: Option<String>,
    film: std::sync::OnceLock<Option<OclFilm>>,
}

#[cfg(test)]
thread_local! {
    /// Test-only: makes building the chroma pass fail, as a driver rejecting its kernel would.
    pub(crate) static FAIL_CHROMA_BUILD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Test-only: makes building the film chain fail.
    pub(crate) static FAIL_FILM_BUILD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct OclFilm {
    halo_source: Kernel,
    halo_blur_x: Kernel,
    halo_blur_y: Kernel,
    noise_blur_x: Kernel,
    soften_x: Kernel,
    apply: Kernel,
    params: Buffer<u8>,
    dst: Buffer<u8>,
    /// g1, halo_a, halo_b, s1: bound as kernel args, owned here.
    _scratch: [Buffer<f32>; 4],
}

struct OclChroma {
    kernel: Kernel,
    dst: Buffer<u8>,
    guide: Option<Buffer<u8>>,
    params: Buffer<u8>,
}

pub struct CtxWrapper {
    pub device: Device,
    pub context: Context,
    pub platform: Platform,

    pub surface_checksum: u32
}

lazy_static::lazy_static! {
    static ref CONTEXT: RwLock<Option<CtxWrapper>> = RwLock::new(None);
}

const EXCLUSIONS: &[&'static str] = &["Microsoft Basic Render Driver"];

impl OclWrapper {
    fn get_properties(buffers: Option<&Buffers>) -> ocl::builders::ContextProperties {
        let mut props = ocl::builders::ContextProperties::new();
        if let Some(buffers) = buffers {
            match &buffers.input.data {
                BufferSource::OpenGL { context: _context, .. } => {
                    props = ocl_interop::get_properties_list();
                }
                #[cfg(target_os = "windows")]
                BufferSource::DirectX11 { device, .. } => {
                    props.set_property_value(ocl::enums::ContextPropertyValue::D3d11DeviceKhr(*device));
                },
                _ => { }
            }
        }
        props
    }

    pub fn list_devices() -> Vec<String> {
        let devices = std::panic::catch_unwind(|| -> Vec<String> {
            let mut ret = Vec::new();
            for p in Platform::list() {
                if let Ok(devs) = Device::list(p, Some(ocl::flags::DeviceType::new().gpu().accelerator())) {
                    ret.extend(devs.into_iter().filter_map(|x| Some(format!("{} {}: {}", p.name().ok()?, x.name().ok()?, x.version().ok()?))));
                }
            }
            ret.drain(..).filter(|x| !EXCLUSIONS.iter().any(|e| x.contains(e))).collect()
        });
        match devices {
            Ok(devices) => { return devices; },
            Err(e) => {
                if let Some(s) = e.downcast_ref::<&str>() {
                    log::error!("Failed to initialize OpenCL {}", s);
                } else if let Some(s) = e.downcast_ref::<String>() {
                    log::error!("Failed to initialize OpenCL {}", s);
                } else {
                    log::error!("Failed to initialize OpenCL {:?}", e);
                }
            }
        }
        Vec::new()
    }
    pub fn get_info() -> Option<String> {
        let lock = CONTEXT.read();
        if let Some(ref ctx) = *lock {
            ctx.device.name().ok()
        } else {
            None
        }
    }

    pub fn set_device(index: usize, buffers: &Buffers) -> ocl::Result<()> {
        let mut i = 0;
        for p in Platform::list() {
            if let Ok(devs) = Device::list(p, Some(ocl::flags::DeviceType::new().gpu().accelerator())) {
                for d in devs {
                    if EXCLUSIONS.iter().any(|x| d.name().unwrap_or_default().contains(x)) { continue; }
                    if i == index {
                        ::log::debug!("OpenCL Platform: {}, Device: {} {}", p.name()?, d.vendor()?, d.name()?);

                        let context = Context::builder()
                            .properties(Self::get_properties(Some(buffers)))
                            .platform(p)
                            .devices(d)
                            .build()?;

                        *CONTEXT.write() = Some(CtxWrapper { device: d, context, platform: p, surface_checksum: buffers.get_checksum() });
                        return Ok(());
                    }
                    i += 1;
                }
            }
        }
        Err(ocl::BufferCmdError::MapUnavailable.into())
    }

    pub fn initialize_context(buffers: Option<&Buffers>) -> ocl::Result<(String, String)> {
        // List all devices
        Platform::list().iter().for_each(|p| {
            if let Ok(devs) = Device::list(p, Some(ocl::flags::DeviceType::new().gpu().accelerator())) {
                ::log::debug!("OpenCL devices: {:?} {:?} {:?}", p.name(), p.version(), devs.iter().filter_map(|x| x.name().ok()).collect::<Vec<String>>());
            }
        });

        let mut platform = None;
        let mut device = None;
        let preference = [ "nvidia", "quadro", "radeon", "geforce", "firepro", "accelerated parallel processing", "graphics" ];
        'outer: for pref in preference {
            for p in Platform::list() {
                if let Ok(devs) = Device::list(p, Some(ocl::flags::DeviceType::new().gpu().accelerator())) {
                    for d in devs.iter() {
                        let name = format!("{} {}", p.name().unwrap_or_default(),  d.name().unwrap_or_default());
                        if name.to_ascii_lowercase().contains(pref) {
                            platform = Some(p);
                            device = Some(*d);
                            break 'outer;
                        }
                    }
                }
            }
        }
        if device.is_none() {
            // Try first GPU
            'outer2: for p in Platform::list() {
                if let Ok(devs) = Device::list(p, Some(ocl::flags::DeviceType::new().gpu().accelerator())) {
                    for d in devs.iter() {
                        if let Ok(ocl::core::DeviceInfoResult::Type(typ)) = d.info(ocl::core::DeviceInfo::Type) {
                            if typ == ocl::DeviceType::GPU {
                                platform = Some(p);
                                device = Some(*d);
                                break 'outer2;
                            }
                        }
                    }
                }
            }
        }
        if device.is_none() { return Err(ocl::BufferCmdError::MapUnavailable.into()); }
        let platform = platform.unwrap();
        let device = device.unwrap();
        ::log::debug!("OpenCL Platform: {}, ext: {:?} Device: {} {}", platform.name()?, platform.extensions()?, device.vendor()?, device.name()?);

        let context = Context::builder()
            .properties(Self::get_properties(buffers))
            .platform(platform)
            .devices(device)
            .build()?;

        let name = format!("{} {}", device.vendor()?, device.name()?);
        let list_name = format!("[OpenCL] {} {}", platform.name()?, device.name()?);

        *CONTEXT.write() = Some(CtxWrapper { device, context, platform, surface_checksum: buffers.map(|x| x.get_checksum()).unwrap_or_default() });

        Ok((name, list_name))
    }

    pub fn new(params: &KernelParams, ocl_names: (&str, &str, &str, &str), distortion_model: DistortionModel, digital_lens: Option<DistortionModel>, buffers: &Buffers, drawing_len: usize, lut: Option<std::sync::Arc<crate::color::Lut3D>>) -> ocl::Result<Self> {
        if params.height < 4 || params.output_height < 4 || params.stride < 1 { return Err(ocl::BufferCmdError::AlreadyMapped.into()); }

        let mut kernel = include_str!("opencl_undistort.cl").to_string();
        // let mut kernel = std::fs::read_to_string("D:/programowanie/projekty/Rust/gyroflow/src/core/gpu/opencl_undistort.cl").unwrap();

        let mut lens_model_functions = distortion_model.opencl_functions().to_string();
        let default_digital_lens = "float2 digital_undistort_point(float2 uv, __global KernelParams *p) { return uv; }
                                        float2 digital_distort_point(float2 uv, __global KernelParams *p) { return uv; }";
        lens_model_functions.push_str(digital_lens.as_ref().map(|x| x.opencl_functions()).unwrap_or(default_digital_lens));

        let mut extensions = String::new();
        if ocl_names.1 == "convert_half4" {
            extensions.push_str(r#"
                #pragma OPENCL EXTENSION cl_khr_fp16 : enable
                half4 convert_half4(float4 v) { half4 out = 0.0; vstore_half4_rte(v, 0, (half *)&out); return out; }
                float4 convert_half4_to_float4(half4 v) { return vload_half4(0, (half*)&v); }
            "#);
        }

        kernel = kernel.replace("LENS_MODEL_FUNCTIONS;", &lens_model_functions)
                       .replace("EXTENSIONS;", &extensions)
                       .replace("DATA_CONVERTF", ocl_names.3)
                       .replace("DATA_TYPEF", ocl_names.2)
                       .replace("DATA_CONVERT", ocl_names.1)
                       .replace("DATA_TYPE", ocl_names.0)
                       .replace("PIXEL_BYTES", &format!("{}", params.bytes_per_pixel))
                       .replace("INTERPOLATION", &format!("{}", params.interpolation));

        // The partial correction's 2D polish is for a lens with terms that aren't radial only: the others' solve along the
        // ray's radius is the answer, and their kernel compiles without it
        if !distortion_model.has_non_radial_terms() {
            while let Some(pos) = kernel.find("{non_radial}") {
                kernel.replace_range(pos..kernel.find("{/non_radial}").unwrap() + 13, "");
            }
        }

        for i in 0..31 {
            let v = 1 << i;
            if v == 4 { continue; } // Fill with background can be different per frame
            kernel = kernel.replace(&format!("(params->flags & {v})"), if (params.flags & v) == v { "true" } else { "false" });
        }

        {
            let ctx = CONTEXT.read();
            let context_initialized = ctx.is_some();
            if !context_initialized || ctx.as_ref().unwrap().surface_checksum != buffers.get_checksum() {
                drop(ctx);
                Self::initialize_context(Some(buffers))?;
            }
        }
        let mut lock = CONTEXT.write();
        if let Some(ref mut ctx) = *lock {
            let mut ocl_queue = Queue::new(&ctx.context, ctx.device, None)?;

            let in_desc  = ImageDescriptor::new(MemObjectType::Image2d, buffers.input.size.0,  buffers.input.size.1,  1, 1, buffers.input.size.2,  0, None);
            let out_desc = ImageDescriptor::new(MemObjectType::Image2d, buffers.output.size.0, buffers.output.size.1, 1, 1, buffers.output.size.2, 0, None);

            let mut resolve_texture = |buf: &BufferDescription, is_in: bool, ocl_queue: &mut Queue, desc: ImageDescriptor, _other_img: Option<&(ocl::Image<u8>, u64)>| -> ocl::Result<(Buffer<u8>, Option<(ocl::Image<u8>, u64)>)> {
                match &buf.data {
                    BufferSource::Cpu { buffer } => {
                        let flags = if is_in { MemFlags::new().read_only().host_write_only() }
                                    // read_write: the chroma pass reads the main kernel's output.
                                    else     { MemFlags::new().read_write().host_read_only().alloc_host_ptr() };
                        // The centre frame occupies offset 0 of the input buffer; any temporal
                        // reference frames are uploaded right after it at i * pitch (see
                        // undistort_image below), so the buffer must be sized for all of them up
                        // front - it is not resized per-frame. It is pitched by what the kernel
                        // steps by, and sized for the largest window rather than for this
                        // emission's reference count - see `reference_frame_pitch`.
                        let len = match (is_in && !buffers.references.is_empty()).then(|| super::reference_frame_pitch(params, &buffers.input, buffer.len())) {
                            Some(Some(pitch)) => pitch * super::MAX_GATHER_FRAMES,
                            // Either not the input, or the geometry is inconsistent - allocate a
                            // single frame, which makes `undistort_image` refuse to gather below.
                            _ => buffer.len(),
                        };
                        Ok((Buffer::builder().queue(ocl_queue.clone()).len(len).flags(flags).build()?, None))
                    },
                    BufferSource::OpenCL { queue, .. } => {
                        if !queue.is_null() {
                            let queue_core = unsafe { core::CommandQueue::from_raw_copied_ptr(*queue) };
                            let device_core = queue_core.device()?;
                            let context_core = queue_core.context()?;
                            *ctx.device.deref_mut() = device_core;
                            *ctx.context.deref_mut() = context_core;

                            *ocl_queue = Queue::new(&ctx.context, ctx.device, None)?;
                            *ocl_queue.deref_mut() = queue_core;
                        }
                        let flags = if is_in { MemFlags::new().read_only().host_no_access() }
                                    else     { MemFlags::new().read_write().host_no_access() };
                        // `undistort_image` binds the output, and the input if it's not copied, to the kernel directly, so they only need a placeholder
                        let len = if is_in && buf.texture_copy { buf.size.1 * buf.size.2 } else { 4 };
                        Ok((Buffer::builder().queue(ocl_queue.clone()).len(len).flags(flags).build()?, None))
                    },
                    BufferSource::OpenGL { texture, .. } => {
                        let flags = if is_in { MemFlags::new().read_only() }
                                    else     { MemFlags::new().write_only() };

                        let img = Image::from_gl_texture(ocl_queue.clone(), flags, desc, GlTextureTarget::GlTexture2d, 0, *texture)?;

                        let flags = if is_in { MemFlags::new().read_only().host_no_access() }
                                    else     { MemFlags::new().read_write().host_no_access() };

                        Ok((Buffer::builder().queue(ocl_queue.clone()).len(buf.size.1 * buf.size.2).flags(flags).build()?, Some((img, *texture as u64))))
                    },
                    #[cfg(target_os = "windows")]
                    BufferSource::DirectX11 { texture, .. } => {
                        if is_in {
                            let img = Image::from_d3d11_texture2d(ocl_queue.clone(), MemFlags::new().read_only(), desc, *texture, 0)?;
                            Ok((Buffer::builder().queue(ocl_queue.clone()).len(img.pixel_count() * params.bytes_per_pixel as usize).flags(MemFlags::new().read_only().host_no_access()).build()?, Some((img, *texture as u64))))
                        } else {
                            let img = match &buffers.input.data {
                                BufferSource::DirectX11 { texture: in_texture, .. } if *texture == *in_texture => {
                                    Some((_other_img.unwrap().0.clone(), *texture as u64))
                                },
                                _ => Some((Image::from_d3d11_texture2d(ocl_queue.clone(), MemFlags::new().write_only(), desc, *texture, 0)?, *texture as u64))
                            };
                            Ok((Buffer::builder().queue(ocl_queue.clone()).len(img.as_ref().unwrap().0.pixel_count() * params.bytes_per_pixel as usize).flags(MemFlags::new().read_write().host_no_access()).build()?, img))
                        }
                    },
                    _ => panic!("Unsupported buffer {:?}", buf.data)
                }
            };
            let (source_buffer, image_src) = resolve_texture(&buffers.input, true, &mut ocl_queue, in_desc, None)?;
            let (dest_buffer, image_dst) = resolve_texture(&buffers.output, false, &mut ocl_queue, out_desc, image_src.as_ref())?;


            let program = Program::builder()
                .src(&kernel)
                .devices(ctx.device)
                .build(&ctx.context)?;

            let max_matrix_count = 16 * if (params.flags & 16) == 16 { params.width } else { params.height };
            let flags = MemFlags::new().read_only().host_write_only();

            let buf_params   = Buffer::builder().queue(ocl_queue.clone()).flags(flags).len(std::mem::size_of::<KernelParams>()).build()?;
            let buf_drawing  = Buffer::builder().queue(ocl_queue.clone()).flags(flags).len(drawing_len.max(4)).build()?;
            let buf_matrices = Buffer::builder().queue(ocl_queue.clone()).flags(flags).len(max_matrix_count as usize * super::MAX_GATHER_FRAMES).build()?;
            let buf_mesh_data = Buffer::builder().queue(ocl_queue.clone()).flags(flags).len(crate::gyro_source::splines::MAX_BUFFER_SIZE).build()?;

            // Unlike the other backends, OpenCL keeps its interpolation tables as `__constant`
            // literals inside the .cl, so this buffer exists only to carry the LUT payload.
            // It is still built with `build_coeffs_buffer`, and therefore still starts with the
            // 496 interpolation coefficients, so that LUT_DATA_OFFSET is the same everywhere.
            // The buffer contents are static for the lifetime of this instance; a LUT change
            // produces a different `get_current_key` and therefore a fresh OclWrapper.
            let coeffs_data = crate::stabilization::build_coeffs_buffer(lut.as_deref());
            let buf_coeffs = Buffer::builder().queue(ocl_queue.clone()).flags(flags).len(coeffs_data.len()).build()?;
            buf_coeffs.write(&coeffs_data).enq()?;

            let mut builder = Kernel::builder();
            unsafe {
                builder.program(&program).name("undistort_image").queue(ocl_queue.clone())
                    .global_work_size((buffers.output.size.0, buffers.output.size.1))
                    .disable_arg_type_check()
                    .arg(&source_buffer)  // 0
                    .arg(&dest_buffer)    // 1
                    .arg(&buf_params)     // 2
                    .arg(&buf_matrices)   // 3
                    .arg(&buf_drawing)    // 4
                    .arg(&buf_mesh_data)  // 5
                    .arg(&buf_coeffs);    // 6
            }

            let kernel = builder.build()?;

            // Built in a closure so that any failure (a driver rejecting the kernel, no memory
            // for the scratch buffer) costs only the pass, never the wrapper: skipping the pass
            // is its only failure mode, and OpenCL must keep working for everyone else.
            let build_chroma = || -> ocl::Result<OclChroma> {
                #[cfg(test)]
                if FAIL_CHROMA_BUILD.with(|f| f.get()) { return Err(ocl::Error::from(String::from("forced chroma build failure"))); }
                let guide_type = ocl_names.0.trim_end_matches(|c: char| c.is_ascii_digit());
                let src = include_str!("opencl_chroma_filter.cl")
                    .replace("DATA_CONVERTF", ocl_names.3)
                    .replace("DATA_TYPEF", ocl_names.2)
                    .replace("DATA_CONVERT", ocl_names.1)
                    .replace("DATA_TYPE", ocl_names.0)
                    .replace("GUIDE_TYPE", guide_type)
                    .replace("PIXEL_BYTES", &format!("{}", params.bytes_per_pixel))
                    .replace("ROUND_OFFSET", if ocl_names.0.starts_with('u') { "0.5f" } else { "0.0f" });
                let program = Program::builder().src(&src).devices(ctx.device).build(&ctx.context)?;
                // read_write: the film chain reads the chroma pass's output.
                let cdst = Buffer::<u8>::builder().queue(ocl_queue.clone()).len(dest_buffer.len()).flags(MemFlags::new().read_write().host_read_only().alloc_host_ptr()).build()?;
                let cguide = match &buffers.guide {
                    Some(g) => Some(Buffer::<u8>::builder().queue(ocl_queue.clone()).len((g.size.1 * g.size.2).max(4)).flags(MemFlags::new().read_only().host_write_only()).build()?),
                    None => None,
                };
                let cparams = Buffer::<u8>::builder().queue(ocl_queue.clone()).len(std::mem::size_of::<crate::denoise::chroma_filter::ChromaFilterParams>()).flags(MemFlags::new().read_only().host_write_only()).build()?;
                let mut b = Kernel::builder();
                unsafe {
                    b.program(&program).name("chroma_filter").queue(ocl_queue.clone())
                        .global_work_size((buffers.output.size.0, buffers.output.size.1))
                        .disable_arg_type_check()
                        .arg(&dest_buffer)                            // 0: the main kernel's output
                        .arg(&cdst)                                   // 1
                        .arg(cguide.as_ref().unwrap_or(&dest_buffer)) // 2: unused in RGB mode
                        .arg(&cparams);                               // 3
                }
                Ok(OclChroma { kernel: b.build()?, dst: cdst, guide: cguide, params: cparams })
            };
            let chroma = if matches!(buffers.output.data, BufferSource::Cpu { .. }) && ocl_names.1 != "convert_half4" {
                match build_chroma() {
                    Ok(c) => Some(c),
                    Err(e) => { log::warn!("Chroma smoothing is unavailable on this OpenCL device and will be skipped: {e:?}"); None }
                }
            } else { None };

            let film_src = (matches!(buffers.output.data, BufferSource::Cpu { .. }) && matches!(ocl_names.0, "uchar4" | "ushort4")).then(|| {
                include_str!("opencl_film.cl")
                    .replace("DATA_CONVERTF", ocl_names.3)
                    .replace("DATA_TYPEF", ocl_names.2)
                    .replace("DATA_CONVERT", ocl_names.1)
                    .replace("DATA_TYPE", ocl_names.0)
                    .replace("PIXEL_BYTES", &format!("{}", params.bytes_per_pixel))
                    .replace("ROUND_OFFSET", "0.5f")
            });

            // Clear the drawing buffer
            buf_drawing.write(&vec![0u8; buf_drawing.len()]).enq()?;

            Ok(Self {
                kernel,
                queue: ocl_queue,
                src: source_buffer,
                dst: dest_buffer,
                image_src,
                image_dst,
                buf_params,
                buf_drawing,
                buf_matrices,
                buf_mesh_data,
                buf_coeffs,
                chroma,
                chroma_warned: Default::default(),
                film_src,
                film: Default::default(),
            })
        } else {
            Err(ocl::BufferCmdError::AlreadyMapped.into())
        }
    }

    pub fn undistort_image(&self, buffers: &mut Buffers, itm: &crate::stabilization::FrameTransform, drawing_buffer: &[u8]) -> ocl::Result<()> {
        // How many references actually made it into the input buffer. The kernel walks frames
        // 1..reference_count contiguously, so a reference that fails to upload truncates the
        // window rather than merely being absent - everything after it would be read from a
        // slot that was never written. Counting successful uploads (and stopping at the first
        // failure) is what keeps `reference_count` describing the buffer's real contents.
        let mut uploaded_references = 0usize;
        // Block layout the kernel indexes into: frame f starts at f * matrix_count * 16
        // floats. Centre first, then references in temporal order - mirrors wgpu.rs.
        let mut all_matrices: Vec<[f32; 16]> = Vec::with_capacity(itm.matrices.len() * (1 + itm.reference_matrices.len()));
        all_matrices.extend_from_slice(&itm.matrices);
        for block in &itm.reference_matrices {
            debug_assert_eq!(block.len(), itm.matrices.len(), "every reference block must match the centre block length or the kernel's stride arithmetic is wrong");
            all_matrices.extend_from_slice(block);
        }
        let matrices = unsafe { std::slice::from_raw_parts(all_matrices.as_ptr() as *const f32, all_matrices.len() * 16) };

        let mut _temp1 = None;
        let mut _temp2 = None;

        if self.buf_matrices.len() < matrices.len() { log::error!("Buffer size mismatch matrices! {} vs {}", self.buf_matrices.len(), matrices.len()); return Ok(()); }

        if let Some(ref tex) = self.image_src {
            let len = tex.0.pixel_count() * itm.kernel_params.bytes_per_pixel as usize;
            if len != self.src.len() { log::error!("Buffer size mismatch image_src! {} vs {}", self.src.len(), len);  return Ok(()); }
        }
        if let Some(ref tex) = self.image_dst {
            let len = tex.0.pixel_count() * itm.kernel_params.bytes_per_pixel as usize;
            if len != self.dst.len() { log::error!("Buffer size mismatch image_dst! {} vs {}", self.dst.len(), len);  return Ok(()); }
        }

        if !drawing_buffer.is_empty() {
            if self.buf_drawing.len() != drawing_buffer.len() { log::error!("Buffer size mismatch drawing_buffer! {} vs {}", self.buf_drawing.len(), drawing_buffer.len()); return Ok(()); }
            self.buf_drawing.write(drawing_buffer).enq()?;
        }
        if !itm.mesh_data.is_empty() {
            if self.buf_mesh_data.len() < itm.mesh_data.len() { log::error!("Buffer size mismatch buf_mesh_data! {} vs {}", self.buf_mesh_data.len(), itm.mesh_data.len()); return Ok(()); }
            self.buf_mesh_data.write(&itm.mesh_data).enq()?;
        }
        match buffers.input.data {
            BufferSource::None => { },
            BufferSource::Cpu { ref buffer } => {
                let pitch = super::reference_frame_pitch(&itm.kernel_params, &buffers.input, buffer.len()).unwrap_or(buffer.len());
                let required_len = if buffers.references.is_empty() { buffer.len() } else { pitch * (1 + buffers.references.len()) };
                if self.src.len() < required_len { log::error!("Buffer size mismatch input! {} vs {}", self.src.len(), required_len);  return Ok(()); }
                self.src.write(buffer as &[u8]).enq()?;

                // Reference frames go in as offsets into the same enlarged input buffer,
                // right after the centre frame, matching the frame * height * stride stride
                // the kernel's sample_bilinear reads with.
                for (i, r) in buffers.references.iter().enumerate() {
                    debug_assert_eq!(r.size.1, buffers.input.size.1, "reference frame {i} has a different height ({}) than the centre frame ({}) - the kernel's frame*height*stride offset arithmetic would be wrong", r.size.1, buffers.input.size.1);
                    debug_assert_eq!(r.size.2, buffers.input.size.2, "reference frame {i} has a different stride ({}) than the centre frame ({}) - the kernel's frame*height*stride offset arithmetic would be wrong", r.size.2, buffers.input.size.2);
                    if let BufferSource::Cpu { buffer: ref rbuf } = r.data {
                        self.src.write(rbuf as &[u8]).offset((i + 1) * pitch).enq()?;
                        uploaded_references += 1;
                    } else {
                        // Stop rather than skip: the slots are contiguous, so continuing would
                        // leave this one unwritten and every later reference read from the
                        // wrong offset. Truncating the window costs some denoising strength;
                        // gathering uninitialised device memory would corrupt the output.
                        log::warn!("Reference frame {i} upload is not implemented for this backend yet; denoising will use the {uploaded_references} reference(s) before it");
                        break;
                    }
                }
            },
            BufferSource::OpenCL { texture, .. } => unsafe {
                if buffers.input.texture_copy {
                    let len = self.src.len();

                    use ocl::core::AsMem;
                    ocl::ffi::clEnqueueCopyBuffer(self.queue.as_ptr(), texture, self.src.as_mem().as_ptr(), 0, 0, len, 0, std::ptr::null(), std::ptr::null_mut());
                } else {
                    let siz = std::mem::size_of::<ocl::ffi::cl_mem>() as usize;
                    self.kernel.set_arg_unchecked(0, core::ArgVal::from_raw(siz, &texture as *const _ as *const std::ffi::c_void, true))?;
                }
            },
            BufferSource::OpenGL { texture, .. } => {
                if let Some(ref tex) = self.image_src {
                    let mut img = &tex.0;
                    if tex.1 != texture as u64 {
                        let desc = ImageDescriptor::new(MemObjectType::Image2d, buffers.input.size.0,  buffers.input.size.1,  1, 1, buffers.input.size.2,  0, None);
                        _temp1 = Some(Image::<u8>::from_gl_texture(self.queue.clone(), MemFlags::new().read_only(), desc, GlTextureTarget::GlTexture2d, 0, texture)?);
                        img = _temp1.as_ref().unwrap();
                    }
                    img.cmd().gl_acquire().enq()?;
                    let _ = img.cmd().copy_to_buffer(&self.src, 0).enq();
                    img.cmd().gl_release().enq()?;
                }
            },
            #[cfg(target_os = "windows")]
            BufferSource::DirectX11 { .. } => {
                if let Some(ref tex) = self.image_src {
                    tex.0.cmd().d3d11_acquire().enq()?;
                    let _ = tex.0.cmd().copy_to_buffer(&self.src, 0).enq();
                    tex.0.cmd().d3d11_release().enq()?;
                }
            },
            _ => panic!("Unsupported input buffer {:?}", buffers.input.data)
        }
        match buffers.output.data {
            BufferSource::OpenCL { texture, .. } => {
                unsafe {
                    let siz = std::mem::size_of::<ocl::ffi::cl_mem>() as usize;
                    self.kernel.set_arg_unchecked(1, core::ArgVal::from_raw(siz, &texture as *const _ as *const std::ffi::c_void, true))?;
                }
            },
            _ => { }
        }

        let mut kernel_params = itm.kernel_params;
        kernel_params.reference_count = (1 + uploaded_references) as f32;
        self.buf_params.write(bytemuck::bytes_of(&kernel_params)).enq()?;
        self.buf_matrices.write(matrices).enq()?;

        unsafe { self.kernel.enq()?; }

        let chroma_ran = self.run_chroma(buffers, &itm.chroma_filter)?;
        let film_src = match (&self.chroma, chroma_ran) { (Some(c), true) => &c.dst, _ => &self.dst };
        let film_ran = self.run_film(buffers, film_src, &itm.film)?;

        match &mut buffers.output.data {
            BufferSource::None => { },
            BufferSource::Cpu { buffer, .. } => {
                if film_ran {
                    self.film.get().and_then(|f| f.as_ref()).unwrap().dst.read(&mut **buffer).enq()?;
                } else {
                    film_src.read(&mut **buffer).enq()?;
                }
            },
            BufferSource::OpenGL { texture, .. } => {
                if let Some(ref tex) = self.image_dst {
                    let mut img = &tex.0;
                    if tex.1 != *texture as u64 {
                        let desc = ImageDescriptor::new(MemObjectType::Image2d, buffers.output.size.0,  buffers.output.size.1,  1, 1, buffers.output.size.2,  0, None);
                        _temp2 = Some(Image::<u8>::from_gl_texture(self.queue.clone(), MemFlags::new().write_only(), desc, GlTextureTarget::GlTexture2d, 0, *texture)?);
                        img = _temp2.as_ref().unwrap();
                    }

                    img.cmd().gl_acquire().enq()?;
                    if let SpatialDims::Three(w, h, d) = img.dims() {
                        let _ = self.dst.cmd().copy_to_image(&img, [0, 0, 0], [*w, *h, *d]).enq();
                    }
                    img.cmd().gl_release().enq()?;

                }
            },
            #[cfg(target_os = "windows")]
            BufferSource::DirectX11 { .. } => {
                if let Some(ref tex) = self.image_dst {
                    tex.0.cmd().d3d11_acquire().enq()?;
                    if let SpatialDims::Three(w, h, d) = tex.0.dims() {
                        let _ = self.dst.cmd().copy_to_image(&tex.0, [0, 0, 0], [*w, *h, *d]).enq();
                    }
                    tex.0.cmd().d3d11_release().enq()?;
                }
            }
            _ => { }
        }

        // self.queue.finish();

        Ok(())
    }

    /// Builds the film chain on first use, for `pixels` output pixels. `None` (reason kept for
    /// the Film panel) when this output cannot run it or the driver rejects it; the wrapper
    /// keeps working either way. The source buffer is bound per frame in `run_film`.
    fn film_chain(&self, pixels: usize) -> Option<&OclFilm> {
        self.film.get_or_init(|| {
            let Some(code) = &self.film_src else { crate::film::set_last_skip("this output or pixel format is not supported by the film chain".into()); return None; };
            let build = || -> ocl::Result<OclFilm> {
                #[cfg(test)]
                if FAIL_FILM_BUILD.with(|f| f.get()) { return Err(ocl::Error::from(String::from("forced film build failure"))); }
                let program = Program::builder().src(code.as_str()).devices(self.queue.device()).build(&self.queue.context())?;
                let scratch = |len: usize| Buffer::<f32>::builder().queue(self.queue.clone()).len(len.max(1)).flags(MemFlags::new().read_write().host_no_access()).build();
                // Halo grids are at most the frame (f = 1); g1 and s1 hold one float4 per pixel.
                let (g1, halo_a, halo_b, s1) = (scratch(pixels * 4)?, scratch(pixels)?, scratch(pixels)?, scratch(pixels * 4)?);
                let params = Buffer::<u8>::builder().queue(self.queue.clone()).len(std::mem::size_of::<crate::film::FilmParams>()).flags(MemFlags::new().read_only().host_write_only()).build()?;
                let dst = Buffer::<u8>::builder().queue(self.queue.clone()).len(self.dst.len()).flags(MemFlags::new().write_only().host_read_only().alloc_host_ptr()).build()?;
                let kernel = |name: &str| { let mut b = Kernel::builder(); unsafe { b.program(&program).name(name).queue(self.queue.clone()).global_work_size(1).disable_arg_type_check(); } b };
                let halo_source  = kernel("film_halo_source").arg(&self.dst).arg(&halo_a).arg(&params).build()?;
                let halo_blur_x  = kernel("film_halo_blur").arg(&halo_a).arg(&halo_b).arg(&params).arg(1i32).build()?;
                let halo_blur_y  = kernel("film_halo_blur").arg(&halo_b).arg(&halo_a).arg(&params).arg(0i32).build()?;
                let noise_blur_x = kernel("film_noise_blur_x").arg(&g1).arg(&params).build()?;
                let soften_x     = kernel("film_soften_x").arg(&self.dst).arg(&s1).arg(&params).build()?;
                let apply        = kernel("film_apply").arg(&self.dst).arg(&g1).arg(&halo_a).arg(&s1).arg(&dst).arg(&params).build()?;
                Ok(OclFilm { halo_source, halo_blur_x, halo_blur_y, noise_blur_x, soften_x, apply, params, dst, _scratch: [g1, halo_a, halo_b, s1] })
            };
            match build() {
                Ok(f) => Some(f),
                Err(e) => { crate::film::set_last_skip(format!("the OpenCL film chain failed to build: {e:?}")); None }
            }
        }).as_ref()
    }

    /// Runs the film chain on `src` (the chroma pass's output when it ran, else the main
    /// kernel's) if it applies. Returns whether it ran.
    fn run_film(&self, buffers: &Buffers, src: &Buffer<u8>, p: &crate::film::FilmParams) -> ocl::Result<bool> {
        if !p.is_active() { return Ok(false); }
        let (w, h) = (buffers.output.size.0, buffers.output.size.1);
        let Some(f) = self.film_chain(w * h) else { return Ok(false); };
        // Per frame: the chroma pass may run on one frame and not the next.
        f.halo_source.set_arg(0, src)?;
        f.soften_x.set_arg(0, src)?;
        f.apply.set_arg(0, src)?;
        let mut kp = *p;
        kp.width = w as i32;
        kp.height = h as i32;
        kp.stride = buffers.output.size.2 as i32;
        f.params.write(bytemuck::bytes_of(&kp)).enq()?;
        unsafe {
            if kp.flags & crate::film::params::FLAG_HALATION != 0 {
                let g = (kp.halo_w as usize, kp.halo_h as usize);
                f.halo_source.cmd().global_work_size(g).enq()?;
                f.halo_blur_x.cmd().global_work_size(g).enq()?;
                f.halo_blur_y.cmd().global_work_size(g).enq()?;
            }
            if kp.flags & crate::film::params::FLAG_GRAIN != 0 {
                f.noise_blur_x.cmd().global_work_size((w, h)).enq()?;
            }
            if kp.flags & crate::film::params::FLAG_SOFTEN != 0 {
                f.soften_x.cmd().global_work_size((w, h)).enq()?;
            }
            f.apply.cmd().global_work_size((w, h)).enq()?;
        }
        Ok(true)
    }

    /// Runs the chroma pass if it applies. Returns whether it ran. Skipping is the pass's only
    /// failure mode (see the spec), so a reason to skip warns once and leaves the frame alone.
    fn run_chroma(&self, buffers: &Buffers, p: &crate::denoise::chroma_filter::ChromaFilterParams) -> ocl::Result<bool> {
        use crate::denoise::chroma_filter::MODE_PLANAR;
        if !p.is_active() { return Ok(false); }
        let skip = |why: &str| {
            if !self.chroma_warned.swap(true, std::sync::atomic::Ordering::Relaxed) { log::warn!("Chroma smoothing skipped: {why}"); }
            Ok(false)
        };
        let Some(c) = &self.chroma else { return skip("this output or pixel format is not supported"); };
        let mut kp = *p;
        kp.width = buffers.output.size.0 as i32;
        kp.height = buffers.output.size.1 as i32;
        kp.stride = buffers.output.size.2 as i32;
        if p.mode == MODE_PLANAR {
            let (Some(g), Some(gbuf)) = (&buffers.guide, &c.guide) else { return skip("no luma guide for a chroma plane"); };
            let BufferSource::Cpu { buffer } = &g.data else { return skip("the luma guide is not a CPU buffer"); };
            let len = g.size.1 * g.size.2;
            if buffer.len() < len || gbuf.len() < len { return skip("the luma guide is smaller than its size says"); }
            gbuf.write(&buffer[..len]).enq()?;
            kp.guide_width = g.size.0 as i32;
            kp.guide_height = g.size.1 as i32;
            kp.guide_stride = g.size.2 as i32;
        }
        c.params.write(bytemuck::bytes_of(&kp)).enq()?;
        unsafe { c.kernel.enq()?; }
        Ok(true)
    }
}

pub fn is_buffer_supported(buffers: &Buffers) -> bool {
    match buffers.input.data {
        BufferSource::None           => false,
        BufferSource::Cpu     { .. } => true,
        BufferSource::OpenGL  { .. } => true,
        BufferSource::OpenCL  { .. } => true,
        #[cfg(target_os = "windows")]
        BufferSource::DirectX11 { .. } => true,
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        BufferSource::Vulkan  { .. } => false,
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        BufferSource::CUDABuffer{ .. } => false,
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        BufferSource::Metal { .. } | BufferSource::MetalBuffer { .. } => false,
    }
}
