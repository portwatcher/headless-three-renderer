//! Buffers (with asynchronous mapping), textures, views, samplers, query sets,
//! error scopes and object release.

use std::collections::HashSet;
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use napi::bindgen_prelude::{Buffer, Object, Uint8Array};
use napi::{Env, JsValue};
use napi_derive::napi;

use super::desc::{
    BufferDescriptor, Id, QuerySetDescriptor, SamplerDescriptor, TextureDescriptor,
    TextureViewDescriptor, parse,
};
use super::errors::ErrorKind;
use super::registry::{
    BufferEntry, DeviceEntry, QuerySetEntry, Resource, TextureEntry, label, napi_error, registry,
};

/// Resolver of the status promises (0 success, 1 failure).
pub(super) type StatusResolver = Box<dyn FnOnce(Env) -> napi::Result<u32>>;

pub(super) fn device(id: u32) -> napi::Result<Arc<DeviceEntry>> {
    registry().device(id).cloned().map_err(napi_error)
}

pub(super) fn buffer(id: u32) -> napi::Result<Arc<BufferEntry>> {
    registry().buffer(id).cloned().map_err(napi_error)
}

pub(super) fn texture(id: u32) -> napi::Result<Arc<TextureEntry>> {
    registry().texture(id).cloned().map_err(napi_error)
}

fn clamp_external_bytes(bytes: u64) -> i64 {
    bytes.min(i64::MAX as u64) as i64
}

fn estimate_texture_bytes(desc: &TextureDescriptor) -> i64 {
    let (block_w, block_h) = desc.format.block_dimensions();
    let block_bytes = desc.format.block_copy_size(None).unwrap_or(4) as u64;
    let width_blocks = desc.size.width.max(1).div_ceil(block_w.max(1)) as u64;
    let height_blocks = desc.size.height.max(1).div_ceil(block_h.max(1)) as u64;
    let layers = desc.size.depth_or_array_layers.max(1) as u64;
    let samples = desc.sample_count.max(1) as u64;
    let base = width_blocks
        .saturating_mul(height_blocks)
        .saturating_mul(layers)
        .saturating_mul(samples)
        .saturating_mul(block_bytes);
    let total = if desc.mip_level_count > 1 {
        base.saturating_add(base / 3)
    } else {
        base
    };
    clamp_external_bytes(total)
}

#[napi]
pub fn webgpu_create_buffer(env: Env, device_id: u32, descriptor_json: String) -> napi::Result<u32> {
    let desc: BufferDescriptor = parse(&descriptor_json, "GPUBufferDescriptor").map_err(napi_error)?;
    let device = device(device_id)?;
    let Some(usage) = wgpu::BufferUsages::from_bits(desc.usage) else {
        device.errors.validation(format!("invalid GPUBufferUsage bits {:#x}", desc.usage));
        return create_invalid_buffer(device_id, &device, desc.size);
    };
    if desc.size > device.limits.max_buffer_size {
        device.errors.report(ErrorKind::OutOfMemory, format!("buffer size {} exceeds maxBufferSize", desc.size));
        return create_invalid_buffer(device_id, &device, 4);
    }
    let buffer = device.device.create_buffer(&wgpu::BufferDescriptor {
        label: label(&desc.label),
        size: desc.size,
        usage,
        mapped_at_creation: desc.mapped_at_creation,
    });
    let external_bytes = clamp_external_bytes(desc.size);
    let id = registry().insert_owned(
        device_id,
        external_bytes,
        Resource::Buffer(Arc::new(BufferEntry {
            buffer,
            device,
            size: desc.size,
        })),
    );
    if external_bytes > 0 {
        let _ = env.adjust_external_memory(external_bytes);
    }
    Ok(id)
}

fn create_invalid_buffer(device_id: Id, device: &Arc<DeviceEntry>, size: u64) -> napi::Result<u32> {
    // An error object: a destroyed buffer, so every later use is a validation error.
    let buffer = device.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("invalid buffer"),
        size: size.min(4),
        usage: wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    buffer.destroy();
    Ok(registry().insert_owned(
        device_id,
        0,
        Resource::Buffer(Arc::new(BufferEntry {
            buffer,
            device: Arc::clone(device),
            size,
        })),
    ))
}

/// Resolves with 0 when mapped, 1 when the map failed or was aborted.
#[napi(ts_return_type = "Promise<number>")]
pub fn webgpu_buffer_map_async(
    env: Env,
    buffer_id: u32,
    mode: u32,
    offset: f64,
    size: f64,
) -> napi::Result<Object<'static>> {
    let entry = buffer(buffer_id)?;
    let (deferred, promise) = env.create_deferred::<u32, StatusResolver>()?;
    let offset = offset as u64;
    let size = size as u64;
    let mode = match mode {
        1 => wgpu::MapMode::Read,
        2 => wgpu::MapMode::Write,
        _ => {
            entry.device.errors.validation("mapAsync mode must be exactly one of READ or WRITE");
            deferred.resolve(Box::new(|_| Ok(1)));
            return Ok(Object::from_raw(env.raw(), promise.raw()));
        }
    };
    if size == 0 || offset.checked_add(size).is_none_or(|end| end > entry.size) || offset % 8 != 0 || size % 4 != 0 {
        entry.device.errors.validation(format!(
            "mapAsync range {offset}+{size} is invalid for a buffer of {} bytes",
            entry.size
        ));
        deferred.resolve(Box::new(|_| Ok(1)));
        return Ok(Object::from_raw(env.raw(), promise.raw()));
    }
    let (sender, receiver) = mpsc::channel();
    entry
        .buffer
        .map_async(mode, offset..offset + size, move |result| {
            let _ = sender.send(result.is_ok());
        });
    let device = entry.device.device.clone();
    std::thread::Builder::new()
        .name("webgpu-map".to_owned())
        .spawn(move || {
            let status = wait_for_callback(&device, &receiver);
            deferred.resolve(Box::new(move |_| Ok(if status { 0 } else { 1 })));
        })
        .map_err(|error| napi_error(format!("failed to start map wait thread: {error}")))?;
    Ok(Object::from_raw(env.raw(), promise.raw()))
}

/// wgpu panics on misuse that WebGPU reports as an exception; keep it an exception.
pub(super) fn guard<T>(f: impl FnOnce() -> T) -> napi::Result<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).map_err(|panic| {
        let message = panic
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| panic.downcast_ref::<&str>().map(|s| (*s).to_owned()))
            .unwrap_or_else(|| "wgpu panicked".to_owned());
        napi_error(format!("OperationError: {message}"))
    })
}

/// Polls the device off the JavaScript thread until a wgpu callback reports.
pub(super) fn wait_for_callback(device: &wgpu::Device, receiver: &mpsc::Receiver<bool>) -> bool {
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        match receiver.try_recv() {
            Ok(status) => return status,
            Err(mpsc::TryRecvError::Disconnected) => return false,
            Err(mpsc::TryRecvError::Empty) => {}
        }
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(Duration::from_millis(50)),
        });
        if let Ok(status) = receiver.recv_timeout(Duration::from_millis(1)) {
            return status;
        }
        if Instant::now() > deadline {
            return false;
        }
    }
}

#[napi]
pub fn webgpu_buffer_read_mapped(buffer_id: u32, offset: f64, size: f64) -> napi::Result<Buffer> {
    let entry = buffer(buffer_id)?;
    let offset = offset as u64;
    let size = size as u64;
    if size == 0 {
        return Ok(Buffer::from(Vec::new()));
    }
    guard(|| entry.buffer.get_mapped_range(offset..offset + size).to_vec()).map(Buffer::from)
}

#[napi]
pub fn webgpu_buffer_write_mapped(buffer_id: u32, offset: f64, data: Uint8Array) -> napi::Result<()> {
    let entry = buffer(buffer_id)?;
    let offset = offset as u64;
    if data.is_empty() {
        return Ok(());
    }
    guard(|| {
        let mut view = entry
            .buffer
            .get_mapped_range_mut(offset..offset + data.len() as u64);
        view.copy_from_slice(&data);
    })
}

#[napi]
pub fn webgpu_buffer_unmap(buffer_id: u32) -> napi::Result<()> {
    buffer(buffer_id)?.buffer.unmap();
    Ok(())
}

#[napi]
pub fn webgpu_buffer_destroy(env: Env, buffer_id: u32) -> napi::Result<()> {
    let removed = registry().remove_entry(buffer_id);
    if let Some(entry) = removed {
        if entry.external_bytes > 0 {
            let _ = env.adjust_external_memory(-entry.external_bytes);
        }
        if let Resource::Buffer(buffer_entry) = entry.resource {
            let dev = buffer_entry.device.device.clone();
            buffer_entry.buffer.destroy();
            drop(buffer_entry);
            let _ = dev.poll(wgpu::PollType::Poll);
        }
    }
    Ok(())
}

#[napi]
pub fn webgpu_create_texture(env: Env, device_id: u32, descriptor_json: String) -> napi::Result<u32> {
    let desc: TextureDescriptor = parse(&descriptor_json, "GPUTextureDescriptor").map_err(napi_error)?;
    let device = device(device_id)?;
    let usage = wgpu::TextureUsages::from_bits(desc.usage).unwrap_or_else(|| {
        device.errors.validation(format!("invalid GPUTextureUsage bits {:#x}", desc.usage));
        wgpu::TextureUsages::empty()
    });
    let texture = device.device.create_texture(&wgpu::TextureDescriptor {
        label: label(&desc.label),
        size: desc.size.to_wgpu(),
        mip_level_count: desc.mip_level_count,
        sample_count: desc.sample_count,
        dimension: desc.dimension,
        format: desc.format,
        usage,
        view_formats: &desc.view_formats,
    });
    let external_bytes = if usage.is_empty() {
        0
    } else {
        estimate_texture_bytes(&desc)
    };
    let id = registry().insert_owned(
        device_id,
        external_bytes,
        Resource::Texture(Arc::new(TextureEntry {
            texture,
            device,
            device_id,
            format: desc.format,
        })),
    );
    if external_bytes > 0 {
        let _ = env.adjust_external_memory(external_bytes);
    }
    Ok(id)
}

#[napi]
pub fn webgpu_texture_destroy(env: Env, texture_id: u32) -> napi::Result<()> {
    let removed = registry().remove_entry(texture_id);
    if let Some(entry) = removed {
        if entry.external_bytes > 0 {
            let _ = env.adjust_external_memory(-entry.external_bytes);
        }
        if let Resource::Texture(texture_entry) = entry.resource {
            let dev = texture_entry.device.device.clone();
            texture_entry.texture.destroy();
            drop(texture_entry);
            let _ = dev.poll(wgpu::PollType::Poll);
        }
    }
    Ok(())
}

#[napi]
pub fn webgpu_create_view(texture_id: u32, descriptor_json: String) -> napi::Result<u32> {
    let desc: TextureViewDescriptor = if descriptor_json.is_empty() {
        TextureViewDescriptor::default()
    } else {
        parse(&descriptor_json, "GPUTextureViewDescriptor").map_err(napi_error)?
    };
    let entry = texture(texture_id)?;
    let view = entry.texture.create_view(&wgpu::TextureViewDescriptor {
        label: label(&desc.label),
        format: desc.format,
        dimension: desc.dimension,
        usage: desc.usage.and_then(wgpu::TextureUsages::from_bits).filter(|u| !u.is_empty()),
        aspect: desc.aspect.unwrap_or(wgpu::TextureAspect::All),
        base_mip_level: desc.base_mip_level,
        mip_level_count: desc.mip_level_count,
        base_array_layer: desc.base_array_layer,
        array_layer_count: desc.array_layer_count,
    });
    Ok(registry().insert_owned(entry.device_id, 0, Resource::View(view)))
}

#[napi]
pub fn webgpu_create_sampler(device_id: u32, descriptor_json: String) -> napi::Result<u32> {
    let desc: SamplerDescriptor = parse(&descriptor_json, "GPUSamplerDescriptor").map_err(napi_error)?;
    let device = device(device_id)?;
    let sampler = device.device.create_sampler(&wgpu::SamplerDescriptor {
        label: label(&desc.label),
        address_mode_u: desc.address_mode_u,
        address_mode_v: desc.address_mode_v,
        address_mode_w: desc.address_mode_w,
        mag_filter: desc.mag_filter,
        min_filter: desc.min_filter,
        mipmap_filter: desc.mipmap_filter,
        lod_min_clamp: desc.lod_min_clamp,
        lod_max_clamp: desc.lod_max_clamp,
        compare: desc.compare,
        anisotropy_clamp: desc.max_anisotropy,
        border_color: None,
    });
    Ok(registry().insert_owned(device_id, 0, Resource::Sampler(sampler)))
}

#[napi]
pub fn webgpu_create_query_set(device_id: u32, descriptor_json: String) -> napi::Result<u32> {
    let desc: QuerySetDescriptor = parse(&descriptor_json, "GPUQuerySetDescriptor").map_err(napi_error)?;
    let device = device(device_id)?;
    let ty = match desc.kind.as_str() {
        "occlusion" => wgpu::QueryType::Occlusion,
        "timestamp" => wgpu::QueryType::Timestamp,
        other => return Err(napi_error(format!("TypeError: invalid GPUQueryType {other}"))),
    };
    let query_set = device.device.create_query_set(&wgpu::QuerySetDescriptor {
        label: label(&desc.label),
        ty,
        count: desc.count,
    });
    Ok(registry().insert_owned(device_id, 0, Resource::QuerySet(QuerySetEntry { query_set })))
}

#[napi]
pub fn webgpu_query_set_destroy(query_set_id: u32) -> napi::Result<()> {
    // wgpu has no explicit QuerySet::destroy; dropping our handle releases it once idle.
    let removed = registry().remove(query_set_id);
    drop(removed);
    Ok(())
}

fn destroy_device_entry(device: Arc<DeviceEntry>, children: Vec<Resource>) {
    // wgpu reports the loss through the callback; make sure JavaScript hears it once,
    // then clear the weak TSFN so no JS references remain pinned to the destroyed device.
    device.errors.mark_lost("destroyed", "device.destroy() was called");
    device.errors.clear_events();
    let media = device.media.lock().unwrap_or_else(|p| p.into_inner()).take();
    device
        .last_submission
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .take();
    device
        .frames
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clear();
    // Drop child resources and MediaContext first so their wgpu handles release before
    // polling and dropping the device handle itself.
    drop(children);
    drop(media);
    device.device.destroy();
    let _ = device.device.poll(wgpu::PollType::Poll);
    drop(device);
}

/// Drops the registry references of objects that JavaScript no longer holds.
#[napi]
pub fn webgpu_release(env: Env, ids: Vec<u32>) {
    let mut removed: Vec<Resource> = Vec::new();
    let mut destroyed_devices: Vec<(Arc<DeviceEntry>, Vec<Resource>)> = Vec::new();
    let mut poll_device_ids: HashSet<Id> = HashSet::new();
    let mut freed_bytes: i64 = 0;
    let live_devices: Vec<Arc<DeviceEntry>> = {
        let mut reg = registry();
        for id in ids {
            if reg.is_device(id) {
                let (device, children, bytes) = reg.remove_device(id);
                freed_bytes = freed_bytes.saturating_add(bytes);
                if let Some(device) = device {
                    destroyed_devices.push((device, children));
                } else {
                    removed.extend(children);
                }
                continue;
            }
            if let Some(entry) = reg.remove_entry(id) {
                freed_bytes = freed_bytes.saturating_add(entry.external_bytes);
                if let Some(owner) = entry.owner_device {
                    poll_device_ids.insert(owner);
                }
                removed.push(entry.resource);
            }
        }
        poll_device_ids
            .into_iter()
            .filter_map(|id| reg.device(id).ok().cloned())
            .collect()
    };
    if freed_bytes > 0 {
        let _ = env.adjust_external_memory(-freed_bytes);
    }
    drop(removed);
    for (device, children) in destroyed_devices {
        destroy_device_entry(device, children);
    }
    for device in live_devices {
        let _ = device.device.poll(wgpu::PollType::Poll);
    }
}

#[napi]
pub fn webgpu_live_object_count() -> u32 {
    registry().len() as u32
}

#[napi]
pub fn webgpu_push_error_scope(device_id: u32, filter: String) -> napi::Result<()> {
    let kind = ErrorKind::parse(&filter)
        .ok_or_else(|| napi_error(format!("TypeError: invalid GPUErrorFilter {filter}")))?;
    device(device_id)?.errors.push(kind);
    Ok(())
}

/// Returns the captured error as JSON, `null` for none; throws when the stack is empty.
#[napi]
pub fn webgpu_pop_error_scope(device_id: u32) -> napi::Result<Option<String>> {
    let device = device(device_id)?;
    match device.errors.pop() {
        Ok(error) => Ok(error.map(|error| error.to_json())),
        Err(()) => Err(napi_error("OperationError: popErrorScope() called on an empty error scope stack")),
    }
}

/// Errors that the JavaScript layer detects (encoder state machine, …) go through the
/// same scopes and `uncapturederror` path as wgpu's own.
#[napi]
pub fn webgpu_device_report_error(device_id: u32, kind: String, message: String) -> napi::Result<()> {
    let kind = ErrorKind::parse(&kind).unwrap_or(ErrorKind::Validation);
    device(device_id)?.errors.report(kind, message);
    Ok(())
}

/// An invalid command buffer: submitting it is a validation error.
#[napi]
pub fn webgpu_create_invalid_command_buffer() -> u32 {
    registry().insert(Resource::CommandBuffer(None))
}

#[napi]
pub fn webgpu_device_destroy(env: Env, device_id: u32) -> napi::Result<()> {
    let (device, children, freed_bytes) = registry().remove_device(device_id);
    if freed_bytes > 0 {
        let _ = env.adjust_external_memory(-freed_bytes);
    }
    if let Some(device) = device {
        destroy_device_entry(device, children);
    } else {
        drop(children);
    }
    Ok(())
}

/// Non-blocking maintenance: frees finished resources and fires ready callbacks.
#[napi]
pub fn webgpu_device_poll(device_id: u32) -> napi::Result<()> {
    let device = device(device_id)?;
    let _ = device.device.poll(wgpu::PollType::Poll);
    Ok(())
}
