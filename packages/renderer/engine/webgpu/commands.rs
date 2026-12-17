//! Replays a GPUCommandEncoder's recorded word stream into a wgpu command buffer.
//!
//! JavaScript records every encoder, render pass, compute pass and render bundle call
//! as 32-bit words (opcodes below must match `api/webgpu/stream.ts`); render bundles
//! are spliced into the pass that executes them. `finish()` is the encoder's only
//! native call, so a frame costs one crossing per command buffer instead of one per
//! draw call. Descriptors that are rare (pass begins, texture copies) travel as JSON
//! strings indexed from the stream.

use napi::bindgen_prelude::Uint32Array;
use napi_derive::napi;

use super::desc::{
    ComputePassDescriptor, CopyCommand, RenderPassDescriptor, TexelCopyBufferInfo,
    TexelCopyTextureInfo, load_op, parse, store_op,
};
use super::registry::{Registry, Resource, registry};
use super::resources::device;

pub(super) mod op {
    pub const BEGIN_RENDER_PASS: u32 = 1;
    pub const BEGIN_COMPUTE_PASS: u32 = 2;
    pub const END_PASS: u32 = 3;
    pub const COPY_B2B: u32 = 4;
    pub const COPY_B2T: u32 = 5;
    pub const COPY_T2B: u32 = 6;
    pub const COPY_T2T: u32 = 7;
    pub const CLEAR_BUFFER: u32 = 8;
    pub const RESOLVE_QUERY_SET: u32 = 9;
    pub const PUSH_DEBUG_GROUP: u32 = 10;
    pub const POP_DEBUG_GROUP: u32 = 11;
    pub const INSERT_DEBUG_MARKER: u32 = 12;
    pub const SET_PIPELINE: u32 = 16;
    pub const SET_BIND_GROUP: u32 = 17;
    pub const SET_VERTEX_BUFFER: u32 = 18;
    pub const SET_INDEX_BUFFER: u32 = 19;
    pub const DRAW: u32 = 20;
    pub const DRAW_INDEXED: u32 = 21;
    pub const DRAW_INDIRECT: u32 = 22;
    pub const DRAW_INDEXED_INDIRECT: u32 = 23;
    pub const SET_VIEWPORT: u32 = 24;
    pub const SET_SCISSOR: u32 = 25;
    pub const SET_BLEND_CONSTANT: u32 = 26;
    pub const SET_STENCIL_REF: u32 = 27;
    pub const BEGIN_OCCLUSION: u32 = 28;
    pub const END_OCCLUSION: u32 = 29;
    pub const DISPATCH: u32 = 30;
    pub const DISPATCH_INDIRECT: u32 = 31;
    pub const NONE: u32 = u32::MAX;
}

struct Reader<'a> {
    words: &'a [u32],
    pos: usize,
}

impl Reader<'_> {
    fn next(&mut self) -> Result<u32, String> {
        let word = *self
            .words
            .get(self.pos)
            .ok_or_else(|| "truncated command stream".to_owned())?;
        self.pos += 1;
        Ok(word)
    }

    fn u64(&mut self) -> Result<u64, String> {
        let lo = self.next()? as u64;
        let hi = self.next()? as u64;
        Ok(lo | (hi << 32))
    }

    /// A 64-bit size where both words `NONE` mean "the rest".
    fn size(&mut self) -> Result<Option<u64>, String> {
        let lo = self.next()?;
        let hi = self.next()?;
        Ok(if lo == op::NONE && hi == op::NONE {
            None
        } else {
            Some(lo as u64 | ((hi as u64) << 32))
        })
    }

    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_bits(self.next()?))
    }

    fn done(&self) -> bool {
        self.pos >= self.words.len()
    }
}

/// Records the stream into a new command buffer and returns its id. Errors found
/// while decoding are validation errors on the device; the command buffer is then
/// invalid (its submit is a validation error), as WebGPU specifies.
#[napi]
pub fn webgpu_encoder_finish(
    device_id: u32,
    label_text: Option<String>,
    words: Uint32Array,
    strings: Vec<String>,
) -> napi::Result<u32> {
    let device = device(device_id)?;
    let mut registry = registry();
    let mut encoder = device
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: label_text.as_deref(),
        });
    let mut reader = Reader {
        words: &words,
        pos: 0,
    };
    let result = encode(&mut encoder, &mut reader, &strings, &registry);
    let buffer = match result {
        Ok(()) => Some(encoder.finish()),
        Err(message) => {
            device.errors.validation(format!("GPUCommandEncoder.finish(): {message}"));
            None
        }
    };
    Ok(registry.insert_owned(device_id, 0, Resource::CommandBuffer(buffer)))
}

fn string<'a>(strings: &'a [String], index: u32) -> Result<&'a str, String> {
    strings
        .get(index as usize)
        .map(String::as_str)
        .ok_or_else(|| format!("missing command string {index}"))
}

fn buffer_slice<'a>(
    buffer: &'a wgpu::Buffer,
    buffer_size: u64,
    offset: u64,
    size: Option<u64>,
) -> Result<Option<wgpu::BufferSlice<'a>>, String> {
    let size = size.unwrap_or(buffer_size.saturating_sub(offset));
    if offset.checked_add(size).is_none_or(|end| end > buffer_size) {
        return Err(format!(
            "buffer range {offset}+{size} exceeds the buffer size {buffer_size}"
        ));
    }
    if size == 0 {
        return Ok(None);
    }
    Ok(Some(buffer.slice(offset..offset + size)))
}

fn encode(
    encoder: &mut wgpu::CommandEncoder,
    reader: &mut Reader<'_>,
    strings: &[String],
    registry: &Registry,
) -> Result<(), String> {
    while !reader.done() {
        match reader.next()? {
            op::BEGIN_RENDER_PASS => {
                let desc: RenderPassDescriptor = parse(string(strings, reader.next()?)?, "GPURenderPassDescriptor")?;
                render_pass(encoder, &desc, reader, registry, strings)?;
            }
            op::BEGIN_COMPUTE_PASS => {
                let desc: ComputePassDescriptor = parse(string(strings, reader.next()?)?, "GPUComputePassDescriptor")?;
                compute_pass(encoder, &desc, reader, registry, strings)?;
            }
            op::COPY_B2B => {
                let source = registry.buffer(reader.next()?)?;
                let source_offset = reader.u64()?;
                let destination = registry.buffer(reader.next()?)?;
                let destination_offset = reader.u64()?;
                let size = reader.size()?;
                encoder.copy_buffer_to_buffer(
                    &source.buffer,
                    source_offset,
                    &destination.buffer,
                    destination_offset,
                    size,
                );
            }
            code @ (op::COPY_B2T | op::COPY_T2B | op::COPY_T2T) => {
                let copy: CopyCommand = parse(string(strings, reader.next()?)?, "copy")?;
                let size = copy.copy_size.to_wgpu();
                match code {
                    op::COPY_B2T => encoder.copy_buffer_to_texture(
                        buffer_info(registry, copy.source_buffer.as_ref())?,
                        texture_info(registry, copy.destination_texture.as_ref())?,
                        size,
                    ),
                    op::COPY_T2B => encoder.copy_texture_to_buffer(
                        texture_info(registry, copy.source_texture.as_ref())?,
                        buffer_info(registry, copy.destination_buffer.as_ref())?,
                        size,
                    ),
                    _ => encoder.copy_texture_to_texture(
                        texture_info(registry, copy.source_texture.as_ref())?,
                        texture_info(registry, copy.destination_texture.as_ref())?,
                        size,
                    ),
                }
            }
            op::CLEAR_BUFFER => {
                let buffer = registry.buffer(reader.next()?)?;
                let offset = reader.u64()?;
                let size = reader.size()?;
                encoder.clear_buffer(&buffer.buffer, offset, size);
            }
            op::RESOLVE_QUERY_SET => {
                let query_set = registry.query_set(reader.next()?)?;
                let first = reader.next()?;
                let count = reader.next()?;
                let destination = registry.buffer(reader.next()?)?;
                let offset = reader.u64()?;
                encoder.resolve_query_set(query_set, first..first + count, &destination.buffer, offset);
            }
            op::PUSH_DEBUG_GROUP => encoder.push_debug_group(string(strings, reader.next()?)?),
            op::POP_DEBUG_GROUP => encoder.pop_debug_group(),
            op::INSERT_DEBUG_MARKER => encoder.insert_debug_marker(string(strings, reader.next()?)?),
            other => return Err(format!("unexpected encoder command {other}")),
        }
    }
    Ok(())
}

fn buffer_info<'a>(
    registry: &'a Registry,
    info: Option<&TexelCopyBufferInfo>,
) -> Result<wgpu::TexelCopyBufferInfo<'a>, String> {
    let info = info.ok_or("missing buffer copy info")?;
    Ok(wgpu::TexelCopyBufferInfo {
        buffer: &registry.buffer(info.buffer)?.buffer,
        layout: wgpu::TexelCopyBufferLayout {
            offset: info.offset,
            bytes_per_row: info.bytes_per_row,
            rows_per_image: info.rows_per_image,
        },
    })
}

pub(super) fn texture_info<'a>(
    registry: &'a Registry,
    info: Option<&TexelCopyTextureInfo>,
) -> Result<wgpu::TexelCopyTextureInfo<'a>, String> {
    let info = info.ok_or("missing texture copy info")?;
    Ok(wgpu::TexelCopyTextureInfo {
        texture: &registry.texture(info.texture)?.texture,
        mip_level: info.mip_level,
        origin: info.origin.to_wgpu(),
        aspect: info.aspect.unwrap_or(wgpu::TextureAspect::All),
    })
}

fn render_pass(
    encoder: &mut wgpu::CommandEncoder,
    desc: &RenderPassDescriptor,
    reader: &mut Reader<'_>,
    registry: &Registry,
    strings: &[String],
) -> Result<(), String> {
    let mut colors = Vec::with_capacity(desc.color_attachments.len());
    for attachment in &desc.color_attachments {
        let Some(attachment) = attachment else {
            colors.push(None);
            continue;
        };
        let clear = attachment.clear_value.as_ref().map_or(wgpu::Color::TRANSPARENT, |c| wgpu::Color {
            r: c.r,
            g: c.g,
            b: c.b,
            a: c.a,
        });
        colors.push(Some(wgpu::RenderPassColorAttachment {
            view: registry.view(attachment.view)?,
            depth_slice: attachment.depth_slice,
            resolve_target: attachment.resolve_target.map(|id| registry.view(id)).transpose()?,
            ops: wgpu::Operations {
                load: load_op(Some(&attachment.load_op), clear)?,
                store: store_op(Some(&attachment.store_op))?,
            },
        }));
    }
    let depth_stencil = desc
        .depth_stencil_attachment
        .as_ref()
        .map(|attachment| -> Result<_, String> {
            let depth_ops = if attachment.depth_read_only || attachment.depth_load_op.is_none() {
                None
            } else {
                Some(wgpu::Operations {
                    load: load_op(attachment.depth_load_op.as_deref(), attachment.depth_clear_value.unwrap_or(1.0))?,
                    store: store_op(attachment.depth_store_op.as_deref())?,
                })
            };
            let stencil_ops = if attachment.stencil_read_only || attachment.stencil_load_op.is_none() {
                None
            } else {
                Some(wgpu::Operations {
                    load: load_op(attachment.stencil_load_op.as_deref(), attachment.stencil_clear_value)?,
                    store: store_op(attachment.stencil_store_op.as_deref())?,
                })
            };
            Ok(wgpu::RenderPassDepthStencilAttachment {
                view: registry.view(attachment.view)?,
                depth_ops,
                stencil_ops,
            })
        })
        .transpose()?;
    let timestamp_writes = desc
        .timestamp_writes
        .as_ref()
        .map(|writes| -> Result<_, String> {
            Ok(wgpu::RenderPassTimestampWrites {
                query_set: registry.query_set(writes.query_set)?,
                beginning_of_pass_write_index: writes.beginning_of_pass_write_index,
                end_of_pass_write_index: writes.end_of_pass_write_index,
            })
        })
        .transpose()?;
    let occlusion_query_set = desc.occlusion_query_set.map(|id| registry.query_set(id)).transpose()?;
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: desc.label.as_deref(),
        color_attachments: &colors,
        depth_stencil_attachment: depth_stencil,
        timestamp_writes,
        occlusion_query_set,
        multiview_mask: None,
    });
    loop {
        match reader.next()? {
            op::END_PASS => return Ok(()),
            op::SET_PIPELINE => pass.set_pipeline(registry.render_pipeline(reader.next()?)?),
            op::SET_BIND_GROUP => {
                let index = reader.next()?;
                let id = reader.next()?;
                let count = reader.next()? as usize;
                let mut offsets = Vec::with_capacity(count);
                for _ in 0..count {
                    offsets.push(reader.next()?);
                }
                let group = if id == op::NONE { None } else { Some(registry.bind_group(id)?) };
                pass.set_bind_group(index, group, &offsets);
            }
            op::SET_VERTEX_BUFFER => {
                let slot = reader.next()?;
                let id = reader.next()?;
                let offset = reader.u64()?;
                let size = reader.size()?;
                if id == op::NONE {
                    continue;
                }
                let buffer = registry.buffer(id)?;
                if let Some(slice) = buffer_slice(&buffer.buffer, buffer.size, offset, size)? {
                    pass.set_vertex_buffer(slot, slice);
                }
            }
            op::SET_INDEX_BUFFER => {
                let id = reader.next()?;
                let format = if reader.next()? == 0 {
                    wgpu::IndexFormat::Uint16
                } else {
                    wgpu::IndexFormat::Uint32
                };
                let offset = reader.u64()?;
                let size = reader.size()?;
                let buffer = registry.buffer(id)?;
                if let Some(slice) = buffer_slice(&buffer.buffer, buffer.size, offset, size)? {
                    pass.set_index_buffer(slice, format);
                }
            }
            op::DRAW => {
                let (vertices, instances, first_vertex, first_instance) =
                    (reader.next()?, reader.next()?, reader.next()?, reader.next()?);
                pass.draw(
                    first_vertex..first_vertex.saturating_add(vertices),
                    first_instance..first_instance.saturating_add(instances),
                );
            }
            op::DRAW_INDEXED => {
                let (indices, instances, first_index) = (reader.next()?, reader.next()?, reader.next()?);
                let base_vertex = reader.next()? as i32;
                let first_instance = reader.next()?;
                pass.draw_indexed(
                    first_index..first_index.saturating_add(indices),
                    base_vertex,
                    first_instance..first_instance.saturating_add(instances),
                );
            }
            op::DRAW_INDIRECT => {
                let buffer = registry.buffer(reader.next()?)?;
                pass.draw_indirect(&buffer.buffer, reader.u64()?);
            }
            op::DRAW_INDEXED_INDIRECT => {
                let buffer = registry.buffer(reader.next()?)?;
                pass.draw_indexed_indirect(&buffer.buffer, reader.u64()?);
            }
            op::SET_VIEWPORT => {
                let (x, y, w, h) = (reader.f32()?, reader.f32()?, reader.f32()?, reader.f32()?);
                let (min_depth, max_depth) = (reader.f32()?, reader.f32()?);
                pass.set_viewport(x, y, w, h, min_depth, max_depth);
            }
            op::SET_SCISSOR => {
                let (x, y, w, h) = (reader.next()?, reader.next()?, reader.next()?, reader.next()?);
                pass.set_scissor_rect(x, y, w, h);
            }
            op::SET_BLEND_CONSTANT => {
                let (r, g, b, a) = (reader.f32()?, reader.f32()?, reader.f32()?, reader.f32()?);
                pass.set_blend_constant(wgpu::Color {
                    r: r as f64,
                    g: g as f64,
                    b: b as f64,
                    a: a as f64,
                });
            }
            op::SET_STENCIL_REF => pass.set_stencil_reference(reader.next()?),
            op::BEGIN_OCCLUSION => pass.begin_occlusion_query(reader.next()?),
            op::END_OCCLUSION => pass.end_occlusion_query(),
            op::PUSH_DEBUG_GROUP => pass.push_debug_group(string(strings, reader.next()?)?),
            op::POP_DEBUG_GROUP => pass.pop_debug_group(),
            op::INSERT_DEBUG_MARKER => pass.insert_debug_marker(string(strings, reader.next()?)?),
            other => return Err(format!("unexpected render pass command {other}")),
        }
    }
}

fn compute_pass(
    encoder: &mut wgpu::CommandEncoder,
    desc: &ComputePassDescriptor,
    reader: &mut Reader<'_>,
    registry: &Registry,
    strings: &[String],
) -> Result<(), String> {
    let timestamp_writes = desc
        .timestamp_writes
        .as_ref()
        .map(|writes| -> Result<_, String> {
            Ok(wgpu::ComputePassTimestampWrites {
                query_set: registry.query_set(writes.query_set)?,
                beginning_of_pass_write_index: writes.beginning_of_pass_write_index,
                end_of_pass_write_index: writes.end_of_pass_write_index,
            })
        })
        .transpose()?;
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: desc.label.as_deref(),
        timestamp_writes,
    });
    loop {
        match reader.next()? {
            op::END_PASS => return Ok(()),
            op::SET_PIPELINE => pass.set_pipeline(registry.compute_pipeline(reader.next()?)?),
            op::SET_BIND_GROUP => {
                let index = reader.next()?;
                let id = reader.next()?;
                let count = reader.next()? as usize;
                let mut offsets = Vec::with_capacity(count);
                for _ in 0..count {
                    offsets.push(reader.next()?);
                }
                let group = if id == op::NONE { None } else { Some(registry.bind_group(id)?) };
                pass.set_bind_group(index, group, &offsets);
            }
            op::DISPATCH => {
                let (x, y, z) = (reader.next()?, reader.next()?, reader.next()?);
                pass.dispatch_workgroups(x, y, z);
            }
            op::DISPATCH_INDIRECT => {
                let buffer = registry.buffer(reader.next()?)?;
                pass.dispatch_workgroups_indirect(&buffer.buffer, reader.u64()?);
            }
            op::PUSH_DEBUG_GROUP => pass.push_debug_group(string(strings, reader.next()?)?),
            op::POP_DEBUG_GROUP => pass.pop_debug_group(),
            op::INSERT_DEBUG_MARKER => pass.insert_debug_marker(string(strings, reader.next()?)?),
            other => return Err(format!("unexpected compute pass command {other}")),
        }
    }
}
