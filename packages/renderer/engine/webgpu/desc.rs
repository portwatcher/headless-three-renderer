//! WebGPU dictionaries as they arrive from the JavaScript layer (JSON, camelCase, GPU
//! objects already replaced by registry ids). Enum strings use the WebGPU names, which
//! `wgpu-types` deserializes directly when its `serde` feature is enabled.

use std::collections::HashMap;

use serde::Deserialize;

pub(super) type Id = u32;

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase", default)]
pub(super) struct Extent3d {
    pub width: u32,
    pub height: u32,
    pub depth_or_array_layers: u32,
}

impl Extent3d {
    pub fn to_wgpu(&self) -> wgpu::Extent3d {
        wgpu::Extent3d {
            width: self.width,
            height: self.height,
            depth_or_array_layers: self.depth_or_array_layers,
        }
    }
}

#[derive(Deserialize, Default, Clone, Copy)]
#[serde(default)]
pub(super) struct Origin3d {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

impl Origin3d {
    pub fn to_wgpu(self) -> wgpu::Origin3d {
        wgpu::Origin3d {
            x: self.x,
            y: self.y,
            z: self.z,
        }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct BufferDescriptor {
    pub label: Option<String>,
    pub size: u64,
    pub usage: u32,
    #[serde(default)]
    pub mapped_at_creation: bool,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct TextureDescriptor {
    pub label: Option<String>,
    pub size: Extent3d,
    #[serde(default = "one")]
    pub mip_level_count: u32,
    #[serde(default = "one")]
    pub sample_count: u32,
    #[serde(default = "texture_dimension_2d")]
    pub dimension: wgpu::TextureDimension,
    pub format: wgpu::TextureFormat,
    pub usage: u32,
    #[serde(default)]
    pub view_formats: Vec<wgpu::TextureFormat>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase", default)]
pub(super) struct TextureViewDescriptor {
    pub label: Option<String>,
    pub format: Option<wgpu::TextureFormat>,
    pub dimension: Option<wgpu::TextureViewDimension>,
    pub usage: Option<u32>,
    pub aspect: Option<wgpu::TextureAspect>,
    pub base_mip_level: u32,
    pub mip_level_count: Option<u32>,
    pub base_array_layer: u32,
    pub array_layer_count: Option<u32>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct SamplerDescriptor {
    pub label: Option<String>,
    #[serde(default)]
    pub address_mode_u: wgpu::AddressMode,
    #[serde(default)]
    pub address_mode_v: wgpu::AddressMode,
    #[serde(default)]
    pub address_mode_w: wgpu::AddressMode,
    #[serde(default)]
    pub mag_filter: wgpu::FilterMode,
    #[serde(default)]
    pub min_filter: wgpu::FilterMode,
    #[serde(default)]
    pub mipmap_filter: wgpu::MipmapFilterMode,
    #[serde(default)]
    pub lod_min_clamp: f32,
    #[serde(default = "lod_max")]
    pub lod_max_clamp: f32,
    pub compare: Option<wgpu::CompareFunction>,
    #[serde(default = "one_u16")]
    pub max_anisotropy: u16,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct QuerySetDescriptor {
    pub label: Option<String>,
    #[serde(rename = "type")]
    pub kind: String,
    pub count: u32,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase", default)]
pub(super) struct BufferLayout {
    #[serde(rename = "type")]
    pub kind: Option<String>,
    pub has_dynamic_offset: bool,
    pub min_binding_size: u64,
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct SamplerLayout {
    #[serde(rename = "type")]
    pub kind: Option<String>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase", default)]
pub(super) struct TextureLayout {
    pub sample_type: Option<String>,
    pub view_dimension: Option<wgpu::TextureViewDimension>,
    pub multisampled: bool,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct StorageTextureLayout {
    #[serde(default)]
    pub access: Option<wgpu::StorageTextureAccess>,
    pub format: wgpu::TextureFormat,
    #[serde(default)]
    pub view_dimension: Option<wgpu::TextureViewDimension>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct BindGroupLayoutEntry {
    pub binding: u32,
    pub visibility: u32,
    pub buffer: Option<BufferLayout>,
    pub sampler: Option<SamplerLayout>,
    pub texture: Option<TextureLayout>,
    pub storage_texture: Option<StorageTextureLayout>,
    pub external_texture: Option<serde_json::Value>,
}

#[derive(Deserialize)]
pub(super) struct BindGroupLayoutDescriptor {
    pub label: Option<String>,
    pub entries: Vec<BindGroupLayoutEntry>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct PipelineLayoutDescriptor {
    pub label: Option<String>,
    pub bind_group_layouts: Vec<Option<Id>>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct BindGroupEntry {
    pub binding: u32,
    pub buffer: Option<Id>,
    #[serde(default)]
    pub offset: u64,
    pub size: Option<u64>,
    pub sampler: Option<Id>,
    pub texture_view: Option<Id>,
    pub texture: Option<Id>,
}

#[derive(Deserialize)]
pub(super) struct BindGroupDescriptor {
    pub label: Option<String>,
    pub layout: Id,
    pub entries: Vec<BindGroupEntry>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct ProgrammableStage {
    pub module: Id,
    pub entry_point: Option<String>,
    #[serde(default)]
    pub constants: HashMap<String, f64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct VertexAttribute {
    pub format: wgpu::VertexFormat,
    pub offset: u64,
    pub shader_location: u32,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct VertexBufferLayout {
    pub array_stride: u64,
    #[serde(default)]
    pub step_mode: Option<wgpu::VertexStepMode>,
    pub attributes: Vec<VertexAttribute>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct VertexState {
    #[serde(flatten)]
    pub stage: ProgrammableStage,
    #[serde(default)]
    pub buffers: Vec<Option<VertexBufferLayout>>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase", default)]
pub(super) struct PrimitiveState {
    pub topology: Option<wgpu::PrimitiveTopology>,
    pub strip_index_format: Option<wgpu::IndexFormat>,
    pub front_face: Option<wgpu::FrontFace>,
    pub cull_mode: Option<String>,
    pub unclipped_depth: bool,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase", default)]
pub(super) struct StencilFaceState {
    pub compare: Option<wgpu::CompareFunction>,
    pub fail_op: Option<wgpu::StencilOperation>,
    pub depth_fail_op: Option<wgpu::StencilOperation>,
    pub pass_op: Option<wgpu::StencilOperation>,
}

impl StencilFaceState {
    pub fn to_wgpu(&self) -> wgpu::StencilFaceState {
        wgpu::StencilFaceState {
            compare: self.compare.unwrap_or(wgpu::CompareFunction::Always),
            fail_op: self.fail_op.unwrap_or(wgpu::StencilOperation::Keep),
            depth_fail_op: self.depth_fail_op.unwrap_or(wgpu::StencilOperation::Keep),
            pass_op: self.pass_op.unwrap_or(wgpu::StencilOperation::Keep),
        }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct DepthStencilState {
    pub format: wgpu::TextureFormat,
    pub depth_write_enabled: Option<bool>,
    pub depth_compare: Option<wgpu::CompareFunction>,
    #[serde(default)]
    pub stencil_front: StencilFaceState,
    #[serde(default)]
    pub stencil_back: StencilFaceState,
    #[serde(default = "all_bits")]
    pub stencil_read_mask: u32,
    #[serde(default = "all_bits")]
    pub stencil_write_mask: u32,
    #[serde(default)]
    pub depth_bias: i32,
    #[serde(default)]
    pub depth_bias_slope_scale: f32,
    #[serde(default)]
    pub depth_bias_clamp: f32,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase", default)]
pub(super) struct MultisampleState {
    pub count: Option<u32>,
    pub mask: Option<u64>,
    pub alpha_to_coverage_enabled: bool,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct BlendComponent {
    #[serde(default)]
    pub operation: Option<wgpu::BlendOperation>,
    #[serde(default)]
    pub src_factor: Option<wgpu::BlendFactor>,
    #[serde(default)]
    pub dst_factor: Option<wgpu::BlendFactor>,
}

impl BlendComponent {
    pub fn to_wgpu(&self) -> wgpu::BlendComponent {
        wgpu::BlendComponent {
            operation: self.operation.unwrap_or(wgpu::BlendOperation::Add),
            src_factor: self.src_factor.unwrap_or(wgpu::BlendFactor::One),
            dst_factor: self.dst_factor.unwrap_or(wgpu::BlendFactor::Zero),
        }
    }
}

#[derive(Deserialize)]
pub(super) struct BlendState {
    pub color: BlendComponent,
    pub alpha: BlendComponent,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct ColorTargetState {
    pub format: wgpu::TextureFormat,
    pub blend: Option<BlendState>,
    #[serde(default = "all_colors")]
    pub write_mask: u32,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct FragmentState {
    #[serde(flatten)]
    pub stage: ProgrammableStage,
    pub targets: Vec<Option<ColorTargetState>>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct RenderPipelineDescriptor {
    pub label: Option<String>,
    /// `None` is `layout: 'auto'`.
    pub layout: Option<Id>,
    pub vertex: VertexState,
    #[serde(default)]
    pub primitive: PrimitiveState,
    pub depth_stencil: Option<DepthStencilState>,
    #[serde(default)]
    pub multisample: MultisampleState,
    pub fragment: Option<FragmentState>,
}

#[derive(Deserialize)]
pub(super) struct ComputePipelineDescriptor {
    pub label: Option<String>,
    pub layout: Option<Id>,
    pub compute: ProgrammableStage,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Color {
    pub r: f64,
    pub g: f64,
    pub b: f64,
    pub a: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct ColorAttachment {
    pub view: Id,
    pub depth_slice: Option<u32>,
    pub resolve_target: Option<Id>,
    pub clear_value: Option<Color>,
    pub load_op: String,
    pub store_op: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct DepthStencilAttachment {
    pub view: Id,
    pub depth_clear_value: Option<f32>,
    pub depth_load_op: Option<String>,
    pub depth_store_op: Option<String>,
    #[serde(default)]
    pub depth_read_only: bool,
    #[serde(default)]
    pub stencil_clear_value: u32,
    pub stencil_load_op: Option<String>,
    pub stencil_store_op: Option<String>,
    #[serde(default)]
    pub stencil_read_only: bool,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct PassTimestampWrites {
    pub query_set: Id,
    pub beginning_of_pass_write_index: Option<u32>,
    pub end_of_pass_write_index: Option<u32>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct RenderPassDescriptor {
    pub label: Option<String>,
    pub color_attachments: Vec<Option<ColorAttachment>>,
    pub depth_stencil_attachment: Option<DepthStencilAttachment>,
    pub occlusion_query_set: Option<Id>,
    pub timestamp_writes: Option<PassTimestampWrites>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct ComputePassDescriptor {
    pub label: Option<String>,
    pub timestamp_writes: Option<PassTimestampWrites>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct TexelCopyBufferInfo {
    pub buffer: Id,
    #[serde(default)]
    pub offset: u64,
    pub bytes_per_row: Option<u32>,
    pub rows_per_image: Option<u32>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct TexelCopyTextureInfo {
    pub texture: Id,
    #[serde(default)]
    pub mip_level: u32,
    #[serde(default)]
    pub origin: Origin3d,
    #[serde(default)]
    pub aspect: Option<wgpu::TextureAspect>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct CopyCommand {
    pub source_buffer: Option<TexelCopyBufferInfo>,
    pub source_texture: Option<TexelCopyTextureInfo>,
    pub destination_buffer: Option<TexelCopyBufferInfo>,
    pub destination_texture: Option<TexelCopyTextureInfo>,
    pub copy_size: Extent3d,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct TexelCopyBufferLayout {
    #[serde(default)]
    pub offset: u64,
    pub bytes_per_row: Option<u32>,
    pub rows_per_image: Option<u32>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct WriteTextureCommand {
    pub destination: TexelCopyTextureInfo,
    pub data_layout: TexelCopyBufferLayout,
    pub size: Extent3d,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct DeviceDescriptor {
    pub label: Option<String>,
    #[serde(default)]
    pub required_features: Vec<String>,
    #[serde(default)]
    pub required_limits: HashMap<String, Option<f64>>,
}

fn one() -> u32 {
    1
}

fn one_u16() -> u16 {
    1
}

fn lod_max() -> f32 {
    32.0
}

fn all_bits() -> u32 {
    0xFFFF_FFFF
}

fn all_colors() -> u32 {
    0xF
}

fn texture_dimension_2d() -> wgpu::TextureDimension {
    wgpu::TextureDimension::D2
}

pub(super) fn parse<'a, T: Deserialize<'a>>(json: &'a str, what: &str) -> Result<T, String> {
    serde_json::from_str(json).map_err(|error| format!("TypeError: invalid {what}: {error}"))
}

pub(super) fn load_op<V>(op: Option<&str>, clear: V) -> Result<wgpu::LoadOp<V>, String> {
    match op {
        Some("clear") => Ok(wgpu::LoadOp::Clear(clear)),
        Some("load") => Ok(wgpu::LoadOp::Load),
        other => Err(format!("TypeError: invalid loadOp {other:?}")),
    }
}

pub(super) fn store_op(op: Option<&str>) -> Result<wgpu::StoreOp, String> {
    match op {
        Some("store") => Ok(wgpu::StoreOp::Store),
        Some("discard") => Ok(wgpu::StoreOp::Discard),
        other => Err(format!("TypeError: invalid storeOp {other:?}")),
    }
}
