//! Process-wide table of WebGPU objects handed to JavaScript as integer ids.
//!
//! Ids are never reused. JavaScript releases an id when its wrapper is garbage
//! collected (batched at the next submit) or explicitly destroyed. wgpu handles
//! are reference counted, so dropping the table entry only drops this reference.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};

use super::desc::Id;
use super::errors::ErrorSink;

pub(super) struct DeviceEntry {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub errors: Arc<ErrorSink>,
    pub limits: wgpu::Limits,
    pub backend: wgpu::Backend,
    /// Writable R8 / RG8 / R16+RG16 storage textures, for NV12, I420 and P010 output.
    pub media_support: [bool; 3],
    /// Created on the first frame pool of this device; cleared on device destroy.
    pub media: Mutex<Option<Arc<crate::renderer::MediaContext>>>,
    pub last_submission: Mutex<Option<wgpu::SubmissionIndex>>,
    /// Submissions at canvas frame boundaries, oldest first (frame pacing).
    pub frames: Mutex<VecDeque<wgpu::SubmissionIndex>>,
}

pub(super) struct BufferEntry {
    pub buffer: wgpu::Buffer,
    pub device: Arc<DeviceEntry>,
    pub size: u64,
}

pub(super) struct TextureEntry {
    pub texture: wgpu::Texture,
    pub device: Arc<DeviceEntry>,
    pub device_id: Id,
    pub format: wgpu::TextureFormat,
}

pub(super) struct QuerySetEntry {
    pub query_set: wgpu::QuerySet,
}

pub(super) struct AdapterEntry {
    pub adapter: wgpu::Adapter,
}

pub(super) enum Resource {
    Adapter(Arc<AdapterEntry>),
    Device(Arc<DeviceEntry>),
    Buffer(Arc<BufferEntry>),
    Texture(Arc<TextureEntry>),
    View(wgpu::TextureView),
    Sampler(wgpu::Sampler),
    BindGroupLayout(wgpu::BindGroupLayout),
    PipelineLayout(wgpu::PipelineLayout),
    BindGroup(wgpu::BindGroup),
    ShaderModule(wgpu::ShaderModule),
    RenderPipeline(wgpu::RenderPipeline),
    ComputePipeline(wgpu::ComputePipeline),
    QuerySet(QuerySetEntry),
    /// `None` once submitted or when the encoder was invalid.
    CommandBuffer(Option<wgpu::CommandBuffer>),
}

pub(super) struct RegistryEntry {
    pub owner_device: Option<Id>,
    pub external_bytes: i64,
    pub resource: Resource,
}

#[derive(Default)]
pub(super) struct Registry {
    next: u32,
    items: HashMap<Id, RegistryEntry>,
}

static REGISTRY: LazyLock<Mutex<Registry>> = LazyLock::new(Default::default);

pub(super) fn registry() -> MutexGuard<'static, Registry> {
    REGISTRY.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

macro_rules! getter {
    ($name:ident, $variant:ident, $ty:ty, $what:literal) => {
        pub fn $name(&self, id: Id) -> Result<&$ty, String> {
            match self.items.get(&id).map(|entry| &entry.resource) {
                Some(Resource::$variant(value)) => Ok(value),
                _ => Err(format!(concat!("invalid ", $what, " id {}"), id)),
            }
        }
    };
}

impl Registry {
    pub fn insert(&mut self, resource: Resource) -> Id {
        self.insert_with_owner(None, 0, resource)
    }

    pub fn insert_owned(&mut self, device_id: Id, external_bytes: i64, resource: Resource) -> Id {
        self.insert_with_owner(Some(device_id), external_bytes, resource)
    }

    pub fn insert_with_owner(
        &mut self,
        owner_device: Option<Id>,
        external_bytes: i64,
        resource: Resource,
    ) -> Id {
        self.next = self.next.wrapping_add(1).max(1);
        let id = self.next;
        self.items.insert(
            id,
            RegistryEntry {
                owner_device,
                external_bytes,
                resource,
            },
        );
        id
    }

    pub fn owner_device(&self, id: Id) -> Option<Id> {
        self.items.get(&id).and_then(|entry| entry.owner_device)
    }

    pub fn is_device(&self, id: Id) -> bool {
        matches!(
            self.items.get(&id).map(|entry| &entry.resource),
            Some(Resource::Device(_))
        )
    }

    pub fn remove(&mut self, id: Id) -> Option<Resource> {
        self.items.remove(&id).map(|entry| entry.resource)
    }

    pub fn remove_entry(&mut self, id: Id) -> Option<RegistryEntry> {
        self.items.remove(&id)
    }

    /// Removes `device_id` and every child resource owned by it from the table.
    /// Returns the removed device entry, its child resources, and the total
    /// external memory bytes accounted to the removed entries.
    pub fn remove_device(
        &mut self,
        device_id: Id,
    ) -> (Option<Arc<DeviceEntry>>, Vec<Resource>, i64) {
        let mut freed_bytes: i64 = 0;
        let device = match self.items.remove(&device_id) {
            Some(entry) => {
                freed_bytes = freed_bytes.saturating_add(entry.external_bytes);
                match entry.resource {
                    Resource::Device(device) => Some(device),
                    other => {
                        // Put back if the id did not belong to a device.
                        self.items.insert(
                            device_id,
                            RegistryEntry {
                                owner_device: entry.owner_device,
                                external_bytes: entry.external_bytes,
                                resource: other,
                            },
                        );
                        return (None, Vec::new(), 0);
                    }
                }
            }
            None => None,
        };
        let child_ids: Vec<Id> = self
            .items
            .iter()
            .filter_map(|(id, entry)| (entry.owner_device == Some(device_id)).then_some(*id))
            .collect();
        let mut children = Vec::with_capacity(child_ids.len());
        for id in child_ids {
            if let Some(entry) = self.items.remove(&id) {
                freed_bytes = freed_bytes.saturating_add(entry.external_bytes);
                children.push(entry.resource);
            }
        }
        (device, children, freed_bytes)
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    getter!(adapter, Adapter, Arc<AdapterEntry>, "GPUAdapter");
    getter!(device, Device, Arc<DeviceEntry>, "GPUDevice");
    getter!(buffer, Buffer, Arc<BufferEntry>, "GPUBuffer");
    getter!(texture, Texture, Arc<TextureEntry>, "GPUTexture");
    getter!(view, View, wgpu::TextureView, "GPUTextureView");
    getter!(sampler, Sampler, wgpu::Sampler, "GPUSampler");
    getter!(bind_group_layout, BindGroupLayout, wgpu::BindGroupLayout, "GPUBindGroupLayout");
    getter!(pipeline_layout, PipelineLayout, wgpu::PipelineLayout, "GPUPipelineLayout");
    getter!(bind_group, BindGroup, wgpu::BindGroup, "GPUBindGroup");
    getter!(shader_module, ShaderModule, wgpu::ShaderModule, "GPUShaderModule");
    getter!(render_pipeline, RenderPipeline, wgpu::RenderPipeline, "GPURenderPipeline");
    getter!(compute_pipeline, ComputePipeline, wgpu::ComputePipeline, "GPUComputePipeline");

    pub fn query_set(&self, id: Id) -> Result<&wgpu::QuerySet, String> {
        match self.items.get(&id).map(|entry| &entry.resource) {
            Some(Resource::QuerySet(entry)) => Ok(&entry.query_set),
            _ => Err(format!("invalid GPUQuerySet id {id}")),
        }
    }

    pub fn take_command_buffer(&mut self, id: Id) -> Result<Option<wgpu::CommandBuffer>, String> {
        match self.items.get(&id).map(|entry| &entry.resource) {
            Some(Resource::CommandBuffer(_)) => match self.items.remove(&id) {
                Some(RegistryEntry {
                    resource: Resource::CommandBuffer(buffer),
                    ..
                }) => Ok(buffer),
                _ => unreachable!(),
            },
            _ => Err(format!("invalid GPUCommandBuffer id {id}")),
        }
    }
}

pub(super) fn napi_error(message: impl Into<String>) -> napi::Error {
    napi::Error::from_reason(message.into())
}

pub(super) fn label(value: &Option<String>) -> Option<&str> {
    value.as_deref()
}
