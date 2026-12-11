//! Reading a headless canvas frame (any RGBA8/BGRA8 texture) back as tight RGBA8.

use std::sync::{Arc, mpsc};

use napi::{Env, JsValue};
use napi::bindgen_prelude::{Buffer, Object};
use napi_derive::napi;

use super::registry::{TextureEntry, napi_error};
use super::resources::{texture, wait_for_callback};

struct Readback {
    buffer: wgpu::Buffer,
    width: u32,
    height: u32,
    padded_row: u32,
    swizzle: bool,
    force_opaque: bool,
}

fn begin_readback(entry: &Arc<TextureEntry>, force_opaque: bool) -> napi::Result<Readback> {
    let swizzle = match entry.format {
        wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Rgba8UnormSrgb => false,
        wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb => true,
        other => {
            return Err(napi_error(format!(
                "TypeError: readPixels supports rgba8unorm/bgra8unorm canvases, not {other:?}"
            )));
        }
    };
    let size = entry.texture.size();
    let (width, height) = (size.width, size.height);
    let padded_row = (width * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let device = &entry.device;
    let buffer = device.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("headless canvas readback"),
        size: padded_row as u64 * height as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("headless canvas readback"),
        });
    encoder.copy_texture_to_buffer(
        entry.texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row),
                rows_per_image: Some(height),
            },
        },
        size,
    );
    device.queue.submit([encoder.finish()]);
    Ok(Readback {
        buffer,
        width,
        height,
        padded_row,
        swizzle,
        force_opaque,
    })
}

fn finish_readback(readback: &Readback) -> Vec<u8> {
    let mapped = readback.buffer.slice(..).get_mapped_range();
    let row = readback.width as usize * 4;
    let mut out = Vec::with_capacity(row * readback.height as usize);
    for y in 0..readback.height as usize {
        let start = y * readback.padded_row as usize;
        out.extend_from_slice(&mapped[start..start + row]);
    }
    drop(mapped);
    readback.buffer.unmap();
    if readback.swizzle || readback.force_opaque {
        for pixel in out.chunks_exact_mut(4) {
            if readback.swizzle {
                pixel.swap(0, 2);
            }
            if readback.force_opaque {
                pixel[3] = 255;
            }
        }
    }
    out
}

/// Asynchronous readback: the wait runs off the JavaScript thread.
#[napi(ts_return_type = "Promise<Buffer>")]
pub fn webgpu_texture_read_rgba(env: Env, texture_id: u32, force_opaque: bool) -> napi::Result<Object<'static>> {
    let entry = texture(texture_id)?;
    let readback = begin_readback(&entry, force_opaque)?;
    let (deferred, promise) = env.create_deferred::<Buffer, _>()?;
    let (sender, receiver) = mpsc::channel();
    readback
        .buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result.is_ok());
        });
    let device = entry.device.device.clone();
    std::thread::Builder::new()
        .name("webgpu-readback".to_owned())
        .spawn(move || {
            if wait_for_callback(&device, &receiver) {
                let data = finish_readback(&readback);
                deferred.resolve(move |_| Ok(Buffer::from(data)));
            } else {
                deferred.reject(napi_error("OperationError: canvas readback failed"));
            }
        })
        .map_err(|error| napi_error(format!("failed to start readback thread: {error}")))?;
    Ok(Object::from_raw(env.raw(), promise.raw()))
}

/// Blocking readback for scripts and tests that prefer a synchronous API.
#[napi]
pub fn webgpu_texture_read_rgba_sync(texture_id: u32, force_opaque: bool) -> napi::Result<Buffer> {
    let entry = texture(texture_id)?;
    let readback = begin_readback(&entry, force_opaque)?;
    let (sender, receiver) = mpsc::channel();
    readback
        .buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result.is_ok());
        });
    if !wait_for_callback(&entry.device.device, &receiver) {
        return Err(napi_error("OperationError: canvas readback failed"));
    }
    Ok(Buffer::from(finish_readback(&readback)))
}

/// Blocks until all work submitted to the device so far has finished (frame pacing).
#[napi]
pub fn webgpu_device_wait_idle(device_id: u32) -> napi::Result<()> {
    let device = super::resources::device(device_id)?;
    let _ = device.device.poll(wgpu::PollType::wait_indefinitely());
    Ok(())
}

/// Frame pacing for the headless canvas: records the latest submission as a frame
/// boundary and waits while more than `max_frames_in_flight` frames are unfinished.
#[napi]
pub fn webgpu_device_throttle(device_id: u32, max_frames_in_flight: u32) -> napi::Result<()> {
    let device = super::resources::device(device_id)?;
    let latest = device.last_submission.lock().unwrap_or_else(|p| p.into_inner()).take();
    let mut frames = device.frames.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(latest) = latest {
        frames.push_back(latest);
    }
    while frames.len() > max_frames_in_flight as usize {
        let oldest = frames.pop_front().expect("non-empty frame queue");
        let _ = device.device.poll(wgpu::PollType::Wait {
            submission_index: Some(oldest),
            timeout: None,
        });
    }
    Ok(())
}
