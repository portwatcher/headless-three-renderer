//! Shader modules, bind group layouts and groups, pipeline layouts and pipelines.

use std::num::NonZeroU64;

use napi_derive::napi;
use serde_json::json;

use super::desc::{
    BindGroupDescriptor, BindGroupLayoutDescriptor, BindGroupLayoutEntry, ComputePipelineDescriptor,
    PipelineLayoutDescriptor, ProgrammableStage, RenderPipelineDescriptor, parse,
};
use super::errors::ErrorKind;
use super::registry::{Registry, Resource, label, napi_error, registry};
use super::resources::device;

#[napi]
pub fn webgpu_create_shader_module(device_id: u32, label_text: Option<String>, code: String) -> napi::Result<u32> {
    let device = device(device_id)?;
    let module = device.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: label_text.as_deref(),
        source: wgpu::ShaderSource::Wgsl(code.into()),
    });
    Ok(registry().insert_owned(device_id, 0, Resource::ShaderModule(module)))
}

/// `GPUShaderModule.getCompilationInfo()` messages as JSON.
#[napi]
pub fn webgpu_shader_compilation_info(module_id: u32) -> napi::Result<String> {
    let module = registry().shader_module(module_id).cloned().map_err(napi_error)?;
    let info = pollster::block_on(module.get_compilation_info());
    let messages: Vec<_> = info
        .messages
        .iter()
        .map(|message| {
            let location = message.location.unwrap_or(wgpu::SourceLocation {
                line_number: 0,
                line_position: 0,
                offset: 0,
                length: 0,
            });
            json!({
                "message": message.message,
                "type": match message.message_type {
                    wgpu::CompilationMessageType::Error => "error",
                    wgpu::CompilationMessageType::Warning => "warning",
                    wgpu::CompilationMessageType::Info => "info",
                },
                "lineNum": location.line_number,
                "linePos": location.line_position,
                "offset": location.offset,
                "length": location.length,
            })
        })
        .collect();
    Ok(json!(messages).to_string())
}

fn layout_entry(entry: &BindGroupLayoutEntry) -> Result<wgpu::BindGroupLayoutEntry, String> {
    let visibility = wgpu::ShaderStages::from_bits(entry.visibility)
        .ok_or_else(|| format!("invalid GPUShaderStage bits {:#x}", entry.visibility))?;
    let present = [
        entry.buffer.is_some(),
        entry.sampler.is_some(),
        entry.texture.is_some(),
        entry.storage_texture.is_some(),
        entry.external_texture.is_some(),
    ]
    .iter()
    .filter(|present| **present)
    .count();
    if present != 1 {
        return Err(format!(
            "bind group layout entry {} must have exactly one binding type",
            entry.binding
        ));
    }
    let ty = if let Some(buffer) = &entry.buffer {
        wgpu::BindingType::Buffer {
            ty: match buffer.kind.as_deref().unwrap_or("uniform") {
                "uniform" => wgpu::BufferBindingType::Uniform,
                "storage" => wgpu::BufferBindingType::Storage { read_only: false },
                "read-only-storage" => wgpu::BufferBindingType::Storage { read_only: true },
                other => return Err(format!("invalid GPUBufferBindingType {other}")),
            },
            has_dynamic_offset: buffer.has_dynamic_offset,
            min_binding_size: NonZeroU64::new(buffer.min_binding_size),
        }
    } else if let Some(sampler) = &entry.sampler {
        wgpu::BindingType::Sampler(match sampler.kind.as_deref().unwrap_or("filtering") {
            "filtering" => wgpu::SamplerBindingType::Filtering,
            "non-filtering" => wgpu::SamplerBindingType::NonFiltering,
            "comparison" => wgpu::SamplerBindingType::Comparison,
            other => return Err(format!("invalid GPUSamplerBindingType {other}")),
        })
    } else if let Some(texture) = &entry.texture {
        wgpu::BindingType::Texture {
            sample_type: match texture.sample_type.as_deref().unwrap_or("float") {
                "float" => wgpu::TextureSampleType::Float { filterable: true },
                "unfilterable-float" => wgpu::TextureSampleType::Float { filterable: false },
                "depth" => wgpu::TextureSampleType::Depth,
                "sint" => wgpu::TextureSampleType::Sint,
                "uint" => wgpu::TextureSampleType::Uint,
                other => return Err(format!("invalid GPUTextureSampleType {other}")),
            },
            view_dimension: texture.view_dimension.unwrap_or(wgpu::TextureViewDimension::D2),
            multisampled: texture.multisampled,
        }
    } else if let Some(storage) = &entry.storage_texture {
        wgpu::BindingType::StorageTexture {
            access: storage.access.unwrap_or(wgpu::StorageTextureAccess::WriteOnly),
            format: storage.format,
            view_dimension: storage.view_dimension.unwrap_or(wgpu::TextureViewDimension::D2),
        }
    } else {
        return Err("externalTexture bindings are not supported by this implementation".to_owned());
    };
    Ok(wgpu::BindGroupLayoutEntry {
        binding: entry.binding,
        visibility,
        ty,
        count: None,
    })
}

#[napi]
pub fn webgpu_create_bind_group_layout(device_id: u32, descriptor_json: String) -> napi::Result<u32> {
    let desc: BindGroupLayoutDescriptor =
        parse(&descriptor_json, "GPUBindGroupLayoutDescriptor").map_err(napi_error)?;
    let device = device(device_id)?;
    let mut entries = Vec::with_capacity(desc.entries.len());
    for entry in &desc.entries {
        match layout_entry(entry) {
            Ok(entry) => entries.push(entry),
            Err(message) => device.errors.validation(message),
        }
    }
    let layout = device.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: label(&desc.label),
        entries: &entries,
    });
    Ok(registry().insert_owned(device_id, 0, Resource::BindGroupLayout(layout)))
}

#[napi]
pub fn webgpu_create_pipeline_layout(device_id: u32, descriptor_json: String) -> napi::Result<u32> {
    let desc: PipelineLayoutDescriptor =
        parse(&descriptor_json, "GPUPipelineLayoutDescriptor").map_err(napi_error)?;
    let device = device(device_id)?;
    let mut registry = registry();
    let mut layouts = Vec::with_capacity(desc.bind_group_layouts.len());
    for id in &desc.bind_group_layouts {
        layouts.push(match id {
            Some(id) => Some(registry.bind_group_layout(*id).map_err(napi_error)?.clone()),
            None => None,
        });
    }
    let refs: Vec<Option<&wgpu::BindGroupLayout>> = layouts.iter().map(Option::as_ref).collect();
    let layout = device.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: label(&desc.label),
        bind_group_layouts: &refs,
        immediate_size: 0,
    });
    Ok(registry.insert_owned(device_id, 0, Resource::PipelineLayout(layout)))
}

#[napi]
pub fn webgpu_create_bind_group(device_id: u32, descriptor_json: String) -> napi::Result<u32> {
    let desc: BindGroupDescriptor = parse(&descriptor_json, "GPUBindGroupDescriptor").map_err(napi_error)?;
    let device = device(device_id)?;
    let mut registry = registry();
    let layout = registry.bind_group_layout(desc.layout).map_err(napi_error)?.clone();
    enum Owned {
        Buffer(wgpu::Buffer, u64, Option<NonZeroU64>),
        Sampler(wgpu::Sampler),
        View(wgpu::TextureView),
    }
    let mut owned = Vec::with_capacity(desc.entries.len());
    for entry in &desc.entries {
        let resource = if let Some(id) = entry.buffer {
            let buffer = registry.buffer(id).map_err(napi_error)?;
            let size = match entry.size {
                Some(size) => NonZeroU64::new(size),
                None => NonZeroU64::new(buffer.size.saturating_sub(entry.offset)),
            };
            if size.is_none() {
                device.errors.validation(format!("bind group entry {} binds an empty buffer range", entry.binding));
                continue;
            }
            Owned::Buffer(buffer.buffer.clone(), entry.offset, size)
        } else if let Some(id) = entry.sampler {
            Owned::Sampler(registry.sampler(id).map_err(napi_error)?.clone())
        } else if let Some(id) = entry.texture_view {
            Owned::View(registry.view(id).map_err(napi_error)?.clone())
        } else if let Some(id) = entry.texture {
            let texture = registry.texture(id).map_err(napi_error)?;
            Owned::View(texture.texture.create_view(&wgpu::TextureViewDescriptor::default()))
        } else {
            device.errors.validation(format!("bind group entry {} has no resource", entry.binding));
            continue;
        };
        owned.push((entry.binding, resource));
    }
    let entries: Vec<wgpu::BindGroupEntry<'_>> = owned
        .iter()
        .map(|(binding, resource)| wgpu::BindGroupEntry {
            binding: *binding,
            resource: match resource {
                Owned::Buffer(buffer, offset, size) => wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer,
                    offset: *offset,
                    size: *size,
                }),
                Owned::Sampler(sampler) => wgpu::BindingResource::Sampler(sampler),
                Owned::View(view) => wgpu::BindingResource::TextureView(view),
            },
        })
        .collect();
    let group = device.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: label(&desc.label),
        layout: &layout,
        entries: &entries,
    });
    Ok(registry.insert_owned(device_id, 0, Resource::BindGroup(group)))
}

fn constants(stage: &ProgrammableStage) -> Vec<(&str, f64)> {
    stage.constants.iter().map(|(key, value)| (key.as_str(), *value)).collect()
}

fn pipeline_layout(registry: &Registry, id: Option<u32>) -> napi::Result<Option<wgpu::PipelineLayout>> {
    id.map(|id| registry.pipeline_layout(id).cloned().map_err(napi_error))
        .transpose()
}

/// Runs `create` inside internal error scopes when `capture` is set and returns the
/// pipeline id, or the first captured error for `create*PipelineAsync` to reject with.
fn with_capture(
    errors: &super::errors::ErrorSink,
    capture: bool,
    create: impl FnOnce() -> napi::Result<u32>,
) -> napi::Result<String> {
    if capture {
        errors.push(ErrorKind::Validation);
        errors.push(ErrorKind::Internal);
    }
    let id = create();
    if capture {
        let internal = errors.pop().ok().flatten();
        let validation = errors.pop().ok().flatten();
        if let Some(error) = validation.or(internal) {
            if let Ok(id) = id {
                registry().remove(id);
            }
            return Ok(json!({ "error": { "kind": error.kind.name(), "message": error.message } }).to_string());
        }
    }
    Ok(json!({ "id": id? }).to_string())
}

#[napi]
pub fn webgpu_create_render_pipeline(device_id: u32, descriptor_json: String, capture: bool) -> napi::Result<String> {
    let desc: RenderPipelineDescriptor =
        parse(&descriptor_json, "GPURenderPipelineDescriptor").map_err(napi_error)?;
    let device = device(device_id)?;
    with_capture(&device.errors, capture, || {
        let mut registry = registry();
        let layout = pipeline_layout(&registry, desc.layout)?;
        let vertex_module = registry.shader_module(desc.vertex.stage.module).map_err(napi_error)?.clone();
        let fragment_module = desc
            .fragment
            .as_ref()
            .map(|fragment| registry.shader_module(fragment.stage.module).cloned().map_err(napi_error))
            .transpose()?;
        let attributes: Vec<Vec<wgpu::VertexAttribute>> = desc
            .vertex
            .buffers
            .iter()
            .map(|buffer| {
                buffer.as_ref().map_or_else(Vec::new, |buffer| {
                    buffer
                        .attributes
                        .iter()
                        .map(|attribute| wgpu::VertexAttribute {
                            format: attribute.format,
                            offset: attribute.offset,
                            shader_location: attribute.shader_location,
                        })
                        .collect()
                })
            })
            .collect();
        let buffers: Vec<wgpu::VertexBufferLayout<'_>> = desc
            .vertex
            .buffers
            .iter()
            .zip(&attributes)
            .map(|(buffer, attributes)| wgpu::VertexBufferLayout {
                array_stride: buffer.as_ref().map_or(0, |buffer| buffer.array_stride),
                step_mode: buffer
                    .as_ref()
                    .and_then(|buffer| buffer.step_mode)
                    .unwrap_or(wgpu::VertexStepMode::Vertex),
                attributes,
            })
            .collect();
        let vertex_constants = constants(&desc.vertex.stage);
        let fragment_constants = desc.fragment.as_ref().map(|fragment| constants(&fragment.stage));
        let targets: Vec<Option<wgpu::ColorTargetState>> = desc
            .fragment
            .as_ref()
            .map(|fragment| {
                fragment
                    .targets
                    .iter()
                    .map(|target| {
                        target.as_ref().map(|target| wgpu::ColorTargetState {
                            format: target.format,
                            blend: target.blend.as_ref().map(|blend| wgpu::BlendState {
                                color: blend.color.to_wgpu(),
                                alpha: blend.alpha.to_wgpu(),
                            }),
                            write_mask: wgpu::ColorWrites::from_bits_truncate(target.write_mask),
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        let cull_mode = match desc.primitive.cull_mode.as_deref() {
            None | Some("none") => None,
            Some("front") => Some(wgpu::Face::Front),
            Some("back") => Some(wgpu::Face::Back),
            Some(other) => return Err(napi_error(format!("TypeError: invalid GPUCullMode {other}"))),
        };
        let depth_stencil = desc.depth_stencil.as_ref().map(|state| wgpu::DepthStencilState {
            format: state.format,
            depth_write_enabled: state.depth_write_enabled,
            depth_compare: state.depth_compare,
            stencil: wgpu::StencilState {
                front: state.stencil_front.to_wgpu(),
                back: state.stencil_back.to_wgpu(),
                read_mask: state.stencil_read_mask,
                write_mask: state.stencil_write_mask,
            },
            bias: wgpu::DepthBiasState {
                constant: state.depth_bias,
                slope_scale: state.depth_bias_slope_scale,
                clamp: state.depth_bias_clamp,
            },
        });
        let pipeline = device.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: label(&desc.label),
            layout: layout.as_ref(),
            vertex: wgpu::VertexState {
                module: &vertex_module,
                entry_point: desc.vertex.stage.entry_point.as_deref(),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &vertex_constants,
                    zero_initialize_workgroup_memory: true,
                },
                buffers: &buffers,
            },
            primitive: wgpu::PrimitiveState {
                topology: desc.primitive.topology.unwrap_or(wgpu::PrimitiveTopology::TriangleList),
                strip_index_format: desc.primitive.strip_index_format,
                front_face: desc.primitive.front_face.unwrap_or(wgpu::FrontFace::Ccw),
                cull_mode,
                unclipped_depth: desc.primitive.unclipped_depth,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil,
            multisample: wgpu::MultisampleState {
                count: desc.multisample.count.unwrap_or(1),
                mask: desc.multisample.mask.unwrap_or(u64::MAX),
                alpha_to_coverage_enabled: desc.multisample.alpha_to_coverage_enabled,
            },
            fragment: desc.fragment.as_ref().zip(fragment_module.as_ref()).map(|(fragment, module)| {
                wgpu::FragmentState {
                    module,
                    entry_point: fragment.stage.entry_point.as_deref(),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: fragment_constants.as_deref().unwrap_or(&[]),
                        zero_initialize_workgroup_memory: true,
                    },
                    targets: &targets,
                }
            }),
            multiview_mask: None,
            cache: None,
        });
        Ok(registry.insert_owned(device_id, 0, Resource::RenderPipeline(pipeline)))
    })
}

#[napi]
pub fn webgpu_create_compute_pipeline(device_id: u32, descriptor_json: String, capture: bool) -> napi::Result<String> {
    let desc: ComputePipelineDescriptor =
        parse(&descriptor_json, "GPUComputePipelineDescriptor").map_err(napi_error)?;
    let device = device(device_id)?;
    with_capture(&device.errors, capture, || {
        let mut registry = registry();
        let layout = pipeline_layout(&registry, desc.layout)?;
        let module = registry.shader_module(desc.compute.module).map_err(napi_error)?.clone();
        let compute_constants = constants(&desc.compute);
        let pipeline = device.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: label(&desc.label),
            layout: layout.as_ref(),
            module: &module,
            entry_point: desc.compute.entry_point.as_deref(),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &compute_constants,
                zero_initialize_workgroup_memory: true,
            },
            cache: None,
        });
        Ok(registry.insert_owned(device_id, 0, Resource::ComputePipeline(pipeline)))
    })
}

/// `getBindGroupLayout(index)` of a render (`compute = false`) or compute pipeline.
#[napi]
pub fn webgpu_pipeline_bind_group_layout(pipeline_id: u32, compute: bool, index: u32) -> napi::Result<u32> {
    let mut registry = registry();
    let owner = registry.owner_device(pipeline_id);
    let layout = if compute {
        registry.compute_pipeline(pipeline_id).map_err(napi_error)?.get_bind_group_layout(index)
    } else {
        registry.render_pipeline(pipeline_id).map_err(napi_error)?.get_bind_group_layout(index)
    };
    Ok(registry.insert_with_owner(owner, 0, Resource::BindGroupLayout(layout)))
}
