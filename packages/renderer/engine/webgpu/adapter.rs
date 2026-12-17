//! `navigator.gpu.requestAdapter()` and `GPUAdapter.requestDevice()`.

use std::sync::{Arc, LazyLock, Mutex};

use napi::bindgen_prelude::Function;
use napi_derive::napi;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::desc::{DeviceDescriptor, parse};
use super::errors::ErrorSink;
use super::registry::{AdapterEntry, DeviceEntry, Resource, napi_error, registry};

static INSTANCE: LazyLock<wgpu::Instance> = LazyLock::new(|| {
    wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env())
});

pub(super) fn instance() -> &'static wgpu::Instance {
    &INSTANCE
}

/// WebGPU feature names that this implementation supports end to end. `subgroups`
/// is deliberately absent: naga does not accept `enable subgroups;` yet.
const FEATURES: &[(&str, wgpu::Features)] = &[
    ("depth-clip-control", wgpu::Features::DEPTH_CLIP_CONTROL),
    ("depth32float-stencil8", wgpu::Features::DEPTH32FLOAT_STENCIL8),
    ("texture-compression-bc", wgpu::Features::TEXTURE_COMPRESSION_BC),
    (
        "texture-compression-bc-sliced-3d",
        wgpu::Features::TEXTURE_COMPRESSION_BC_SLICED_3D,
    ),
    ("texture-compression-etc2", wgpu::Features::TEXTURE_COMPRESSION_ETC2),
    ("texture-compression-astc", wgpu::Features::TEXTURE_COMPRESSION_ASTC),
    (
        "texture-compression-astc-sliced-3d",
        wgpu::Features::TEXTURE_COMPRESSION_ASTC_SLICED_3D,
    ),
    ("timestamp-query", wgpu::Features::TIMESTAMP_QUERY),
    ("indirect-first-instance", wgpu::Features::INDIRECT_FIRST_INSTANCE),
    ("shader-f16", wgpu::Features::SHADER_F16),
    ("rg11b10ufloat-renderable", wgpu::Features::RG11B10UFLOAT_RENDERABLE),
    ("bgra8unorm-storage", wgpu::Features::BGRA8UNORM_STORAGE),
    ("float32-filterable", wgpu::Features::FLOAT32_FILTERABLE),
    ("float32-blendable", wgpu::Features::FLOAT32_BLENDABLE),
    ("clip-distances", wgpu::Features::CLIP_DISTANCES),
    ("dual-source-blending", wgpu::Features::DUAL_SOURCE_BLENDING),
];

macro_rules! limits_table {
    ($($name:literal => $field:ident),* $(,)?) => {
        fn limits_to_json(limits: &wgpu::Limits) -> Map<String, Value> {
            let mut map = Map::new();
            $(map.insert($name.to_owned(), json!(limits.$field));)*
            map
        }

        fn apply_limit(limits: &mut wgpu::Limits, name: &str, value: f64) -> Result<(), String> {
            match name {
                $($name => limits.$field = value as _,)*
                _ => return Err(format!("OperationError: unknown limit {name}")),
            }
            Ok(())
        }
    };
}

limits_table! {
    "maxTextureDimension1D" => max_texture_dimension_1d,
    "maxTextureDimension2D" => max_texture_dimension_2d,
    "maxTextureDimension3D" => max_texture_dimension_3d,
    "maxTextureArrayLayers" => max_texture_array_layers,
    "maxBindGroups" => max_bind_groups,
    "maxBindingsPerBindGroup" => max_bindings_per_bind_group,
    "maxDynamicUniformBuffersPerPipelineLayout" => max_dynamic_uniform_buffers_per_pipeline_layout,
    "maxDynamicStorageBuffersPerPipelineLayout" => max_dynamic_storage_buffers_per_pipeline_layout,
    "maxSampledTexturesPerShaderStage" => max_sampled_textures_per_shader_stage,
    "maxSamplersPerShaderStage" => max_samplers_per_shader_stage,
    "maxStorageBuffersPerShaderStage" => max_storage_buffers_per_shader_stage,
    "maxStorageTexturesPerShaderStage" => max_storage_textures_per_shader_stage,
    "maxUniformBuffersPerShaderStage" => max_uniform_buffers_per_shader_stage,
    "maxUniformBufferBindingSize" => max_uniform_buffer_binding_size,
    "maxStorageBufferBindingSize" => max_storage_buffer_binding_size,
    "minUniformBufferOffsetAlignment" => min_uniform_buffer_offset_alignment,
    "minStorageBufferOffsetAlignment" => min_storage_buffer_offset_alignment,
    "maxVertexBuffers" => max_vertex_buffers,
    "maxBufferSize" => max_buffer_size,
    "maxVertexAttributes" => max_vertex_attributes,
    "maxVertexBufferArrayStride" => max_vertex_buffer_array_stride,
    "maxInterStageShaderVariables" => max_inter_stage_shader_variables,
    "maxColorAttachments" => max_color_attachments,
    "maxColorAttachmentBytesPerSample" => max_color_attachment_bytes_per_sample,
    "maxComputeWorkgroupStorageSize" => max_compute_workgroup_storage_size,
    "maxComputeInvocationsPerWorkgroup" => max_compute_invocations_per_workgroup,
    "maxComputeWorkgroupSizeX" => max_compute_workgroup_size_x,
    "maxComputeWorkgroupSizeY" => max_compute_workgroup_size_y,
    "maxComputeWorkgroupSizeZ" => max_compute_workgroup_size_z,
    "maxComputeWorkgroupsPerDimension" => max_compute_workgroups_per_dimension,
}

fn clamp_to_adapter(defaults: &wgpu::Limits, adapter: &wgpu::Limits) -> wgpu::Limits {
    let mut out = defaults.clone();
    let wanted = limits_to_json(defaults);
    let available = limits_to_json(adapter);
    for (name, value) in wanted {
        let (Some(value), Some(limit)) = (value.as_f64(), available.get(&name).and_then(Value::as_f64)) else {
            continue;
        };
        let alignment = name.starts_with("min");
        let clamped = if alignment { value.max(limit) } else { value.min(limit) };
        let _ = apply_limit(&mut out, &name, clamped);
    }
    out
}

fn limits_object(limits: &wgpu::Limits) -> Map<String, Value> {
    let mut map = limits_to_json(limits);
    // Derived WebGPU limits that wgpu does not track separately.
    map.insert(
        "maxBindGroupsPlusVertexBuffers".to_owned(),
        json!(limits.max_bind_groups + limits.max_vertex_buffers),
    );
    for stage in ["Vertex", "Fragment"] {
        map.insert(
            format!("maxStorageBuffersIn{stage}Stage"),
            json!(limits.max_storage_buffers_per_shader_stage),
        );
        map.insert(
            format!("maxStorageTexturesIn{stage}Stage"),
            json!(limits.max_storage_textures_per_shader_stage),
        );
    }
    map
}

fn feature_names(features: wgpu::Features) -> Vec<&'static str> {
    let mut names = vec!["core-features-and-limits"];
    names.extend(
        FEATURES
            .iter()
            .filter(|(_, flag)| features.contains(*flag))
            .map(|(name, _)| *name),
    );
    names
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase", default)]
struct AdapterOptions {
    power_preference: Option<String>,
    force_fallback_adapter: bool,
}

/// Returns `null` (no adapter) or `{ id, features, limits, info, isFallbackAdapter }`.
#[napi]
pub fn webgpu_request_adapter(options_json: String) -> napi::Result<Option<String>> {
    let options: AdapterOptions = parse(&options_json, "GPURequestAdapterOptions").map_err(napi_error)?;
    let power_preference = match options.power_preference.as_deref() {
        Some("low-power") => wgpu::PowerPreference::LowPower,
        Some("high-performance") => wgpu::PowerPreference::HighPerformance,
        _ => wgpu::PowerPreference::HighPerformance,
    };
    let request = |force_fallback_adapter| {
        pollster::block_on(instance().request_adapter(&wgpu::RequestAdapterOptions {
            power_preference,
            force_fallback_adapter,
            compatible_surface: None,
        }))
    };
    let adapter = match request(options.force_fallback_adapter) {
        Ok(adapter) => adapter,
        Err(_) if !options.force_fallback_adapter => match request(true) {
            Ok(adapter) => adapter,
            Err(_) => return Ok(None),
        },
        Err(_) => return Ok(None),
    };
    let info = adapter.get_info();
    let features = feature_names(adapter.features());
    let limits = limits_object(&adapter.limits());
    let is_fallback = info.device_type == wgpu::DeviceType::Cpu;
    let id = registry().insert(Resource::Adapter(Arc::new(AdapterEntry { adapter })));
    Ok(Some(
        json!({
            "id": id,
            "features": features,
            "limits": limits,
            "isFallbackAdapter": is_fallback,
            "info": {
                "vendor": vendor_name(info.vendor),
                "architecture": "",
                "device": info.name,
                "description": format!("{} ({:?}, {})", info.name, info.backend, info.driver),
                "backend": format!("{:?}", info.backend).to_lowercase(),
            },
        })
        .to_string(),
    ))
}

fn vendor_name(vendor: u32) -> String {
    match vendor {
        0x1002 => "amd".to_owned(),
        0x10DE => "nvidia".to_owned(),
        0x8086 => "intel".to_owned(),
        0x106B => "apple".to_owned(),
        0x13B5 => "arm".to_owned(),
        0x5143 => "qualcomm".to_owned(),
        0 => String::new(),
        other => format!("0x{other:04x}"),
    }
}

/// Creates a device. `on_event` receives JSON for `uncapturederror` and `lost`.
/// Returns `{ id, features, limits }` or throws `"OperationError: …"` / `"TypeError: …"`.
#[napi]
pub fn webgpu_request_device(
    adapter_id: u32,
    descriptor_json: String,
    on_event: Function<'_, String, ()>,
) -> napi::Result<String> {
    let descriptor: DeviceDescriptor = parse(&descriptor_json, "GPUDeviceDescriptor").map_err(napi_error)?;
    let adapter = registry().adapter(adapter_id).map_err(napi_error)?.clone();
    let adapter = &adapter.adapter;
    let mut required_features = wgpu::Features::empty();
    for name in &descriptor.required_features {
        if name == "core-features-and-limits" {
            continue;
        }
        let Some((_, flag)) = FEATURES.iter().find(|(known, _)| known == name) else {
            return Err(napi_error(format!("TypeError: unknown or unsupported feature {name}")));
        };
        if !adapter.features().contains(*flag) {
            return Err(napi_error(format!("TypeError: adapter does not support feature {name}")));
        }
        required_features |= *flag;
    }
    let adapter_limits = adapter.limits();
    // WebGPU defaults (clamped where a downlevel adapter cannot meet them), raised
    // to what the page asked for.
    let mut required_limits = clamp_to_adapter(&wgpu::Limits::defaults(), &adapter_limits);
    let current = limits_to_json(&required_limits);
    for (name, value) in &descriptor.required_limits {
        let Some(value) = value else { continue };
        let Some(default) = current.get(name).and_then(Value::as_f64) else {
            // Derived limits (maxBindGroupsPlusVertexBuffers, …) are accepted when met.
            if limits_object(&adapter_limits).get(name).and_then(Value::as_f64).is_some_and(|limit| *value <= limit) {
                continue;
            }
            return Err(napi_error(format!("OperationError: unknown or unsupported limit {name}")));
        };
        // A requested limit only ever improves on the default.
        let better = if name.starts_with("min") { value.min(default) } else { value.max(default) };
        apply_limit(&mut required_limits, name, better).map_err(napi_error)?;
    }
    if !required_limits.check_limits(&adapter_limits) {
        return Err(napi_error("OperationError: requested limits exceed the adapter limits"));
    }
    // Native textures used by the media pool need adapter-specific format features.
    let extra = adapter.features()
        & (wgpu::Features::TEXTURE_FORMAT_16BIT_NORM
            | wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES);
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: descriptor.label.as_deref(),
        required_features: required_features | extra,
        required_limits: required_limits.clone(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: memory_hints_from_env(),
        trace: wgpu::Trace::Off,
    }))
    .map_err(|error| napi_error(format!("OperationError: {error}")))?;

    let events = on_event
        .build_threadsafe_function::<String>()
        .callee_handled::<false>()
        .weak::<true>()
        .build()?;
    let errors = Arc::new(ErrorSink::new(Some(events)));
    let sink = Arc::clone(&errors);
    device.on_uncaptured_error(Arc::new(move |error| sink.report_wgpu(error)));
    let sink = Arc::clone(&errors);
    device.set_device_lost_callback(move |reason, message| {
        let reason = match reason {
            wgpu::DeviceLostReason::Destroyed => "destroyed",
            _ => "unknown",
        };
        sink.mark_lost(reason, &message);
    });
    let storage = |format| {
        extra.contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
            && adapter
                .get_texture_format_features(format)
                .allowed_usages
                .contains(wgpu::TextureUsages::STORAGE_BINDING)
    };
    let i420 = storage(wgpu::TextureFormat::R8Unorm);
    let nv12 = i420 && storage(wgpu::TextureFormat::Rg8Unorm);
    let p010 = extra.contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM)
        && storage(wgpu::TextureFormat::R16Unorm)
        && storage(wgpu::TextureFormat::Rg16Unorm);
    let entry = Arc::new(DeviceEntry {
        backend: adapter.get_info().backend,
        device,
        queue,
        errors,
        media_support: [nv12, i420, p010],
        media: Default::default(),
        limits: required_limits.clone(),
        last_submission: Mutex::new(None),
        frames: Mutex::new(Default::default()),
    });
    let id = registry().insert(Resource::Device(entry));
    Ok(json!({
        "id": id,
        "features": feature_names(required_features),
        "limits": limits_object(&required_limits),
    })
    .to_string())
}

fn memory_hints_from_env() -> wgpu::MemoryHints {
    // WebGPU callers can create one device per session in a single process.
    // `MemoryUsage` keeps Vulkan/DX12 suballocator blocks modest (8-64 MiB
    // device, 4-32 MiB host) instead of reserving 384+ MiB VRAM + 128 MiB GTT
    // per device; set HEADLESS_THREE_MEMORY_HINTS=performance to override.
    match std::env::var("HEADLESS_THREE_MEMORY_HINTS")
        .ok()
        .as_deref()
        .map(str::trim)
    {
        Some("performance") => wgpu::MemoryHints::Performance,
        _ => wgpu::MemoryHints::MemoryUsage,
    }
}

/// Format capabilities for `GPUCanvasContext.configure()` and texture checks.
#[napi]
pub fn webgpu_adapter_format_features(adapter_id: u32, format: String) -> napi::Result<Vec<String>> {
    let format: wgpu::TextureFormat =
        serde_json::from_value(Value::String(format.clone())).map_err(|_| napi_error(format!("TypeError: unknown format {format}")))?;
    let adapter = registry().adapter(adapter_id).map_err(napi_error)?.clone();
    let features = adapter.adapter.get_texture_format_features(format);
    let mut out = Vec::new();
    let usages = features.allowed_usages;
    if usages.contains(wgpu::TextureUsages::RENDER_ATTACHMENT) {
        out.push("render-attachment".to_owned());
    }
    if usages.contains(wgpu::TextureUsages::STORAGE_BINDING) {
        out.push("storage-binding".to_owned());
    }
    if features.flags.contains(wgpu::TextureFormatFeatureFlags::FILTERABLE) {
        out.push("filterable".to_owned());
    }
    if features.flags.contains(wgpu::TextureFormatFeatureFlags::BLENDABLE) {
        out.push("blendable".to_owned());
    }
    Ok(out)
}
