//! GPU media frame pools on a WebGPU device: canvas frames go through the same
//! NV12/P010/I420/nv12-packed conversion as the scene renderer, on the GPU.

use std::sync::Arc;

use napi_derive::napi;

use crate::media_output::{NativeGpuFramePool, NativeGpuFramePoolOptions, parse_pool_options};
use crate::renderer::{GpuFramePool, MediaContext, MediaWorker};

use super::registry::napi_error;
use super::resources::{device, texture};

/// Creates a frame pool on the device of a WebGPU canvas. Frames are captured from
/// canvas textures with `captureAsync()` / `capturePackedAsync()`.
#[napi]
pub fn webgpu_create_frame_pool(
    device_id: u32,
    options: NativeGpuFramePoolOptions,
) -> napi::Result<NativeGpuFramePool> {
    let options = parse_pool_options(options)?;
    let entry = device(device_id)?;
    let context = {
        let mut slot = entry.media.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(context) = slot.as_ref() {
            Arc::clone(context)
        } else {
            let worker = MediaWorker::new().map_err(|error| napi_error(error.to_string()))?;
            let context = Arc::new(MediaContext {
                device: entry.device.clone(),
                queue: entry.queue.clone(),
                backend: entry.backend,
                worker: Arc::new(worker),
                nv12_planes_supported: entry.media_support[0],
                i420_planes_supported: entry.media_support[1],
                p010_planes_supported: entry.media_support[2],
            });
            *slot = Some(Arc::clone(&context));
            context
        }
    };
    GpuFramePool::for_context(context, options)
        .map(|pool| NativeGpuFramePool::new_capture(pool, entry.device.clone()))
        .map_err(|error| napi_error(error.to_string()))
}

/// The wgpu texture behind a WebGPU texture id, with its device.
pub(crate) fn capture_texture(texture_id: u32) -> napi::Result<(wgpu::Texture, wgpu::Device)> {
    let entry = texture(texture_id)?;
    Ok((entry.texture.clone(), entry.device.device.clone()))
}
