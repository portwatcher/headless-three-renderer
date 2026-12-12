//! GPU prefiltering of the Three.js r187 PMREM (`PMREMGenerator`, MIT), with the compute
//! shaders in `shader/pmrem.wgsl`. The equirect source becomes a mipmapped source cube; each
//! PMREM mip level then holds GGX-filtered radiance for `lodToRoughness(lod)`: the sharp levels
//! by importance sampling, the three roughest by integrating a 16 px mip of the source.

use wgpu::util::DeviceExt;

use crate::ibl::{PmremSource, pmrem_max_lod};
use crate::pmrem::EnvWrap;

const PMREM_SHADER: &str = include_str!("../shader/pmrem.wgsl");
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const GGX_SAMPLES: f32 = 256.0;
const INTEGRATION_SIZE: f32 = 16.0;
const INTEGRATION_LEVELS: u32 = 3;
const WORKGROUP: u32 = 8;

/// `PMREMGenerator.lodToRoughness`.
fn lod_to_roughness(lod: u32, max_lod: u32) -> f32 {
    if max_lod == 0 {
        return 0.0;
    }
    1.0 - (1.0 - lod as f32 / max_lod as f32).sqrt()
}

fn address_mode(wrap: EnvWrap) -> wgpu::AddressMode {
    match wrap {
        EnvWrap::Clamp => wgpu::AddressMode::ClampToEdge,
        EnvWrap::Repeat => wgpu::AddressMode::Repeat,
        EnvWrap::Mirror => wgpu::AddressMode::MirrorRepeat,
    }
}

/// A linear, mipmap-linear, clamped sampler: how Three.js samples PMREM cubes.
pub(super) fn pmrem_sampler(device: &wgpu::Device) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("pmrem sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        ..Default::default()
    })
}

fn create_cube(device: &wgpu::Device, label: &'static str, size: u32, mips: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 6,
        },
        mip_level_count: mips,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
        view_formats: &[],
    })
}

fn level_view(texture: &wgpu::Texture, level: u32) -> wgpu::TextureView {
    texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        base_mip_level: level,
        mip_level_count: Some(1),
        base_array_layer: 0,
        array_layer_count: Some(6),
        ..Default::default()
    })
}

pub(super) fn cube_view(texture: &wgpu::Texture) -> wgpu::TextureView {
    texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::Cube),
        ..Default::default()
    })
}

struct Passes<'a> {
    device: &'a wgpu::Device,
    module: wgpu::ShaderModule,
    encoder: wgpu::CommandEncoder,
}

impl Passes<'_> {
    /// One dispatch over the six faces of a `size` x `size` level: params, output, then inputs.
    fn dispatch(
        &mut self,
        entry: &str,
        size: u32,
        params: [f32; 3],
        output: &wgpu::TextureView,
        inputs: &[(u32, wgpu::BindingResource<'_>)],
    ) {
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &self.module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            });
        let mut bytes = Vec::with_capacity(16);
        bytes.extend_from_slice(&size.to_le_bytes());
        for value in params {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("pmrem params"),
                contents: &bytes,
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let mut entries = vec![
            wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(output),
            },
        ];
        entries.extend(inputs.iter().map(|(binding, resource)| wgpu::BindGroupEntry {
            binding: *binding,
            resource: resource.clone(),
        }));
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pmrem bind group"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut pass = self.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(entry),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        let groups = size.div_ceil(WORKGROUP);
        pass.dispatch_workgroups(groups, groups, 6);
    }
}

/// Builds the PMREM cube of `source` on the GPU: `source.cube_size` faces and
/// `pmrem_max_lod(cube_size) + 1` mip levels of RGBA16F.
pub(super) fn generate_pmrem(device: &wgpu::Device, queue: &wgpu::Queue, source: &PmremSource) -> wgpu::Texture {
    let size = source.cube_size;
    let max_lod = pmrem_max_lod(size);
    let source_mips = size.trailing_zeros() + 1;
    let equirect = device.create_texture_with_data(
        queue,
        &wgpu::TextureDescriptor {
            label: Some("pmrem equirect source"),
            size: wgpu::Extent3d {
                width: source.width,
                height: source.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        &source.texels,
    );
    let filter = if source.linear {
        wgpu::FilterMode::Linear
    } else {
        wgpu::FilterMode::Nearest
    };
    let equirect_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("pmrem equirect sampler"),
        address_mode_u: address_mode(source.wrap_s),
        address_mode_v: address_mode(source.wrap_t),
        mag_filter: filter,
        min_filter: filter,
        ..Default::default()
    });
    let cube_sampler = pmrem_sampler(device);
    let source_cube = create_cube(device, "pmrem source cube", size, source_mips);
    let target = create_cube(device, "pmrem cube", size, max_lod + 1);
    let mut passes = Passes {
        device,
        module: device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pmrem"),
            source: wgpu::ShaderSource::Wgsl(PMREM_SHADER.into()),
        }),
        encoder: device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("pmrem") }),
    };

    let equirect_view = equirect.create_view(&wgpu::TextureViewDescriptor::default());
    passes.dispatch(
        "equirect_to_cube",
        size,
        [0.0; 3],
        &level_view(&source_cube, 0),
        &[
            (2, wgpu::BindingResource::TextureView(&equirect_view)),
            (5, wgpu::BindingResource::Sampler(&equirect_sampler)),
        ],
    );
    for level in 1..source_mips {
        let above = level_view(&source_cube, level - 1);
        passes.dispatch(
            "downsample",
            size >> level,
            [0.0; 3],
            &level_view(&source_cube, level),
            &[(3, wgpu::BindingResource::TextureView(&above))],
        );
    }

    let source_view = cube_view(&source_cube);
    let source_lod = (size as f32 / INTEGRATION_SIZE).log2();
    for lod in 0..=max_lod {
        let roughness = lod_to_roughness(lod, max_lod);
        let inputs = [
            (4, wgpu::BindingResource::TextureView(&source_view)),
            (5, wgpu::BindingResource::Sampler(&cube_sampler)),
        ];
        let output = level_view(&target, lod);
        if lod + INTEGRATION_LEVELS > max_lod {
            passes.dispatch("integrate", size >> lod, [roughness, 0.0, source_lod], &output, &inputs);
        } else {
            // For V = N, pdf(L) = D(H) / 4: match the source texel solid angle to
            // 1 / (GGX_SAMPLES * pdf), with a half-mip bias against sampling noise.
            let lod_bias = if roughness > 0.0 {
                (size as f32).log2() + 0.5 * (6.0 / (GGX_SAMPLES * roughness.powi(4))).log2() + 0.5
            } else {
                0.0
            };
            passes.dispatch("ggx", size >> lod, [roughness, lod_bias, 0.0], &output, &inputs);
        }
    }
    queue.submit([passes.encoder.finish()]);
    target
}

#[cfg(test)]
mod tests {
    use super::lod_to_roughness;

    #[test]
    fn lod_roughness_follows_three_r187() {
        assert_eq!(lod_to_roughness(0, 5), 0.0);
        assert_eq!(lod_to_roughness(5, 5), 1.0);
        assert!((lod_to_roughness(1, 5) - (1.0 - 0.8f32.sqrt())).abs() < 1e-6);
        assert_eq!(lod_to_roughness(0, 0), 0.0);
    }
}
