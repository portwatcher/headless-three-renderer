//! GPUQueue: submit, writeBuffer, writeTexture, copyExternalImageToTexture and
//! onSubmittedWorkDone.

use std::sync::mpsc;

use napi::{Env, JsValue};
use napi::bindgen_prelude::{Object, Uint8Array};
use napi_derive::napi;

use super::desc::{WriteTextureCommand, parse};
use super::registry::{napi_error, registry};
use super::resources::{StatusResolver, buffer, device, texture, wait_for_callback};

#[napi]
pub fn webgpu_queue_submit(device_id: u32, command_buffer_ids: Vec<u32>) -> napi::Result<()> {
    let device = device(device_id)?;
    let mut buffers = Vec::with_capacity(command_buffer_ids.len());
    let mut invalid = false;
    {
        let mut registry = registry();
        for id in command_buffer_ids {
            match registry.take_command_buffer(id) {
                Ok(Some(buffer)) => {
                    if !invalid {
                        buffers.push(buffer);
                    }
                }
                Ok(None) => {
                    invalid = true;
                }
                Err(message) => return Err(napi_error(message)),
            }
        }
    }
    if invalid {
        drop(buffers);
        device
            .errors
            .validation("GPUQueue.submit(): command buffer is invalid or was already submitted");
        return Ok(());
    }
    let index = device.queue.submit(buffers);
    *device.last_submission.lock().unwrap_or_else(|p| p.into_inner()) = Some(index);
    let _ = device.device.poll(wgpu::PollType::Poll);
    Ok(())
}

#[napi]
pub fn webgpu_queue_write_buffer(buffer_id: u32, offset: f64, data: Uint8Array) -> napi::Result<()> {
    let entry = buffer(buffer_id)?;
    let offset = offset as u64;
    if offset.checked_add(data.len() as u64).is_none_or(|end| end > entry.size) {
        entry.device.errors.validation(format!(
            "writeBuffer range {offset}+{} exceeds the buffer size {}",
            data.len(),
            entry.size
        ));
        return Ok(());
    }
    if data.is_empty() {
        return Ok(());
    }
    entry.device.queue.write_buffer(&entry.buffer, offset, &data);
    Ok(())
}

#[napi]
pub fn webgpu_queue_write_texture(command_json: String, data: Uint8Array) -> napi::Result<()> {
    let command: WriteTextureCommand = parse(&command_json, "writeTexture").map_err(napi_error)?;
    let entry = texture(command.destination.texture)?;
    entry.device.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &entry.texture,
            mip_level: command.destination.mip_level,
            origin: command.destination.origin.to_wgpu(),
            aspect: command.destination.aspect.unwrap_or(wgpu::TextureAspect::All),
        },
        &data,
        wgpu::TexelCopyBufferLayout {
            offset: command.data_layout.offset,
            bytes_per_row: command.data_layout.bytes_per_row,
            rows_per_image: command.data_layout.rows_per_image,
        },
        command.size.to_wgpu(),
    );
    Ok(())
}

/// Source pixels of `copyExternalImageToTexture`: tightly packed RGBA8, top row first.
#[napi(object)]
pub struct ExternalImageSource {
    pub data: Uint8Array,
    pub width: u32,
    pub height: u32,
    pub origin_x: u32,
    pub origin_y: u32,
    pub flip_y: bool,
    pub premultiplied: bool,
}

#[napi(object)]
pub struct ExternalImageDestination {
    pub texture: u32,
    pub mip_level: u32,
    pub origin_x: u32,
    pub origin_y: u32,
    pub origin_z: u32,
    pub premultiplied_alpha: bool,
    pub width: u32,
    pub height: u32,
}

/// Lowers `copyExternalImageToTexture` to `writeTexture`: the CPU applies flipY,
/// alpha premultiplication and the destination format's encoding.
#[napi]
pub fn webgpu_queue_copy_external_image(
    source: ExternalImageSource,
    destination: ExternalImageDestination,
) -> napi::Result<()> {
    let entry = texture(destination.texture)?;
    let (width, height) = (destination.width, destination.height);
    if width == 0 || height == 0 {
        return Ok(());
    }
    if source.origin_x.checked_add(width).is_none_or(|end| end > source.width)
        || source.origin_y.checked_add(height).is_none_or(|end| end > source.height)
    {
        entry.device.errors.validation(format!(
            "copyExternalImageToTexture: {width}x{height} at ({}, {}) exceeds the {}x{} source",
            source.origin_x, source.origin_y, source.width, source.height
        ));
        return Ok(());
    }
    if source.data.len() < (source.width as usize) * (source.height as usize) * 4 {
        return Err(napi_error("TypeError: external image data is shorter than width * height * 4"));
    }
    let Some(texel) = super::image::texel_size(entry.format) else {
        entry.device.errors.validation(format!(
            "copyExternalImageToTexture: destination format {:?} is not supported",
            entry.format
        ));
        return Ok(());
    };
    let bytes = super::image::convert(
        &source,
        width,
        height,
        entry.format,
        destination.premultiplied_alpha,
    );
    entry.device.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &entry.texture,
            mip_level: destination.mip_level,
            origin: wgpu::Origin3d {
                x: destination.origin_x,
                y: destination.origin_y,
                z: destination.origin_z,
            },
            aspect: wgpu::TextureAspect::All,
        },
        &bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * texel),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    Ok(())
}

#[napi(ts_return_type = "Promise<number>")]
pub fn webgpu_queue_work_done(env: Env, device_id: u32) -> napi::Result<Object<'static>> {
    let device = device(device_id)?;
    let (deferred, promise) = env.create_deferred::<u32, StatusResolver>()?;
    let (sender, receiver) = mpsc::channel();
    device.queue.on_submitted_work_done(move || {
        let _ = sender.send(true);
    });
    let handle = device.device.clone();
    std::thread::Builder::new()
        .name("webgpu-work-done".to_owned())
        .spawn(move || {
            let status = wait_for_callback(&handle, &receiver);
            deferred.resolve(Box::new(move |_| Ok(if status { 0 } else { 1 })));
        })
        .map_err(|error| napi_error(format!("failed to start work-done thread: {error}")))?;
    Ok(Object::from_raw(env.raw(), promise.raw()))
}
