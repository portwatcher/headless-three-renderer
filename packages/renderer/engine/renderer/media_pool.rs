use std::sync::{Arc, Mutex, mpsc};

use anyhow::{Result, anyhow, bail};

use super::media_conversion::MediaConverter;
pub use super::media_format::{GpuFramePoolOptions, MediaOutputFormat, OverflowPolicy};
use super::media_resources::{
    MediaFrameResources, PackedYuvLayout, create_resources, packed_layout, validate_options,
};
use super::native_output::{backend_name, native_handle, native_handle_type};
use super::{Camera, GpuRenderer, MediaWorker, RenderScene};

#[derive(Clone, Debug, Default)]
pub struct GpuFramePoolStats {
    pub capacity: u32,
    pub available: u32,
    pub in_flight: u32,
    pub peak_in_flight: u32,
    pub submitted: u64,
    pub completed: u64,
    pub dropped: u64,
    pub rejected: u64,
    pub reused: u64,
    pub allocations: u64,
    pub retired: u32,
    pub closed: bool,
}

struct PoolSlot {
    pub(super) resources: MediaFrameResources,
    leased: bool,
    uses: u64,
    retired: bool,
}

struct PoolInner {
    slots: Vec<PoolSlot>,
    stats: GpuFramePoolStats,
}

struct PoolState {
    options: GpuFramePoolOptions,
    inner: Mutex<PoolInner>,
    worker: Arc<MediaWorker>,
}

/// What a frame pool needs from a device: the scene renderer provides one, and so
/// does a WebGPU device (`crate::webgpu`), whose canvas frames are captured.
pub(crate) struct MediaContext {
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    pub(crate) backend: wgpu::Backend,
    pub(crate) worker: Arc<MediaWorker>,
    pub(crate) nv12_planes_supported: bool,
    pub(crate) p010_planes_supported: bool,
    pub(crate) i420_planes_supported: bool,
}

impl GpuRenderer {
    pub(crate) fn media_context(&self) -> Arc<MediaContext> {
        Arc::new(MediaContext {
            device: self.device.clone(),
            queue: self.queue.clone(),
            backend: self.backend,
            worker: Arc::clone(&self.media_worker),
            nv12_planes_supported: self.media_nv12_planes_supported,
            p010_planes_supported: self.media_p010_planes_supported,
            i420_planes_supported: self.media_i420_planes_supported,
        })
    }
}

pub struct GpuFramePool {
    context: Arc<MediaContext>,
    /// `None` for pools that capture textures instead of rendering scenes.
    renderer: Option<Arc<GpuRenderer>>,
    state: Arc<PoolState>,
    converter: MediaConverter,
}

pub struct MediaFrame {
    pub(super) context: Arc<MediaContext>,
    state: Arc<PoolState>,
    slot: Option<usize>,
    pub(super) resources: MediaFrameResources,
    backend: wgpu::Backend,
    format: MediaOutputFormat,
    sequence: u64,
    pub(super) external_use_pending: bool,
    pub(super) readback_state: bool,
}

pub struct FrameReservation {
    state: Arc<PoolState>,
    slot: Option<usize>,
    resources: MediaFrameResources,
    sequence: u64,
}

pub struct PlaneReadback {
    pub data: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub bytes_per_row: u32,
    pub format: &'static str,
}

impl GpuFramePool {
    pub fn new(renderer: Arc<GpuRenderer>, options: GpuFramePoolOptions) -> Result<Arc<Self>> {
        Self::create(renderer.media_context(), Some(renderer), options)
    }

    /// A pool on another device's media context that captures textures.
    pub(crate) fn for_context(context: Arc<MediaContext>, options: GpuFramePoolOptions) -> Result<Arc<Self>> {
        Self::create(context, None, options)
    }

    fn create(
        context: Arc<MediaContext>,
        renderer: Option<Arc<GpuRenderer>>,
        options: GpuFramePoolOptions,
    ) -> Result<Arc<Self>> {
        validate_options(&context, options)?;
        let converter = MediaConverter::new(&context.device, options.format)?;
        let mut slots = Vec::with_capacity(options.capacity as usize);
        for _ in 0..options.capacity {
            slots.push(PoolSlot {
                resources: create_resources(&context.device, options),
                leased: false,
                uses: 0,
                retired: false,
            });
        }
        let stats = GpuFramePoolStats {
            capacity: options.capacity,
            available: options.capacity,
            allocations: options.capacity as u64,
            ..Default::default()
        };
        let worker = Arc::clone(&context.worker);
        Ok(Arc::new(Self {
            context,
            renderer,
            state: Arc::new(PoolState {
                options,
                inner: Mutex::new(PoolInner { slots, stats }),
                worker,
            }),
            converter,
        }))
    }

    pub fn render(&self, scene: &RenderScene, camera: &Camera) -> Result<Option<MediaFrame>> {
        let Some(reservation) = self.reserve()? else {
            return Ok(None);
        };
        self.render_reserved(reservation, scene, camera).map(Some)
    }

    pub fn render_reserved(
        &self,
        reservation: FrameReservation,
        scene: &RenderScene,
        camera: &Camera,
    ) -> Result<MediaFrame> {
        let renderer = self.scene_renderer()?;
        let mut camera = camera.clone();
        camera.width = Some(self.state.options.width);
        camera.height = Some(self.state.options.height);
        self.frame_into(reservation, |resources| {
            let mut encode_conversion = |encoder: &mut wgpu::CommandEncoder| {
                self.converter
                    .encode(&self.context.device, encoder, resources, false)
            };
            renderer.render_gpu_frame_into(scene, &camera, &resources.rgba, &mut encode_conversion)
        })
    }

    /// Copies `source` (an RGBA8 texture of the pool's size on the pool's device) into
    /// a reserved slot and converts it, in one submission and without CPU readback.
    pub fn capture_reserved(&self, reservation: FrameReservation, source: &wgpu::Texture) -> Result<MediaFrame> {
        self.frame_into(reservation, |resources| self.submit_capture(resources, source, false))
    }

    fn scene_renderer(&self) -> Result<&Arc<GpuRenderer>> {
        self.renderer
            .as_ref()
            .ok_or_else(|| anyhow!("this frame pool captures WebGPU frames; it does not render scenes"))
    }

    fn submit_capture(
        &self,
        resources: &MediaFrameResources,
        source: &wgpu::Texture,
        packed: bool,
    ) -> Result<wgpu::SubmissionIndex> {
        let size = source.size();
        if size.width != resources.width || size.height != resources.height {
            bail!(
                "captured frame is {}x{}, the pool is {}x{}",
                size.width,
                size.height,
                resources.width,
                resources.height
            )
        }
        if source.format().remove_srgb_suffix() != wgpu::TextureFormat::Rgba8Unorm {
            bail!("captured frames must be rgba8unorm or rgba8unorm-srgb, not {:?}", source.format())
        }
        let mut encoder = self
            .context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("headless-three media capture"),
            });
        encoder.copy_texture_to_texture(
            source.as_image_copy(),
            resources.rgba.as_image_copy(),
            size,
        );
        self.converter
            .encode(&self.context.device, &mut encoder, resources, packed)?;
        Ok(self.context.queue.submit([encoder.finish()]))
    }

    fn frame_into(
        &self,
        mut reservation: FrameReservation,
        submit: impl FnOnce(&MediaFrameResources) -> Result<wgpu::SubmissionIndex>,
    ) -> Result<MediaFrame> {
        if self.state.options.format == MediaOutputFormat::Nv12Packed {
            bail!("nv12-packed pools return CPU buffers through renderNv12()")
        }
        if !Arc::ptr_eq(&reservation.state, &self.state) {
            bail!("GPU frame reservation belongs to another pool")
        }
        let slot_index = reservation.slot.take().expect("live frame reservation");
        let resources = reservation.resources.clone();
        let result = submit(&resources).and_then(|submission| self.wait_for_media_completion(submission));
        if let Err(error) = result {
            self.state.release(slot_index, false);
            return Err(error);
        }
        self.state.completed();
        Ok(MediaFrame {
            context: Arc::clone(&self.context),
            state: Arc::clone(&self.state),
            slot: Some(slot_index),
            resources,
            backend: self.context.backend,
            format: self.state.options.format,
            sequence: reservation.sequence,
            external_use_pending: false,
            readback_state: false,
        })
    }

    pub fn reserve(&self) -> Result<Option<FrameReservation>> {
        let mut inner = self.state.lock();
        if inner.stats.closed {
            bail!("GPU frame pool is closed")
        }
        let Some(index) = inner
            .slots
            .iter()
            .position(|slot| !slot.leased && !slot.retired)
        else {
            match self.state.options.overflow {
                OverflowPolicy::DropNewest => {
                    inner.stats.dropped += 1;
                    return Ok(None);
                }
                OverflowPolicy::Error => {
                    inner.stats.rejected += 1;
                    bail!("GPU frame pool is exhausted")
                }
            }
        };
        let sequence = inner.stats.submitted + 1;
        let (resources, reused) = {
            let slot = &mut inner.slots[index];
            slot.leased = true;
            slot.uses += 1;
            (slot.resources.clone(), slot.uses > 1)
        };
        if reused {
            inner.stats.reused += 1;
        }
        inner.stats.submitted += 1;
        inner.stats.available -= 1;
        inner.stats.in_flight += 1;
        inner.stats.peak_in_flight = inner.stats.peak_in_flight.max(inner.stats.in_flight);
        Ok(Some(FrameReservation {
            state: Arc::clone(&self.state),
            slot: Some(index),
            resources,
            sequence,
        }))
    }

    pub fn stats(&self) -> GpuFramePoolStats {
        self.state.lock().stats.clone()
    }

    pub fn close(&self) {
        self.state.lock().stats.closed = true;
    }

    pub fn options(&self) -> GpuFramePoolOptions {
        self.state.options
    }

    pub(crate) fn worker(&self) -> &MediaWorker {
        &self.state.worker
    }

    pub fn packed_layout(&self) -> Result<PackedYuvLayout> {
        if !matches!(
            self.state.options.format,
            MediaOutputFormat::I420 | MediaOutputFormat::Nv12Packed
        ) {
            bail!("packed video output requires an i420-planes or nv12-packed pool")
        }
        Ok(packed_layout(
            self.state.options.format,
            self.state.options.width,
            self.state.options.height,
        ))
    }

    pub fn render_packed_reserved(
        &self,
        reservation: FrameReservation,
        scene: &RenderScene,
        camera: &Camera,
        output: &mut [u8],
    ) -> Result<PackedYuvLayout> {
        let renderer = self.scene_renderer()?;
        let mut camera = camera.clone();
        camera.width = Some(self.state.options.width);
        camera.height = Some(self.state.options.height);
        self.packed_into(reservation, output, |resources| {
            let mut encode_conversion = |encoder: &mut wgpu::CommandEncoder| {
                self.converter
                    .encode(&self.context.device, encoder, resources, true)
            };
            renderer.render_gpu_frame_into(scene, &camera, &resources.rgba, &mut encode_conversion)
        })
    }

    /// Packed I420/NV12 of a captured texture: one GPU copy, conversion and packing,
    /// then a readback of only the packed bytes.
    pub fn capture_packed_reserved(
        &self,
        reservation: FrameReservation,
        source: &wgpu::Texture,
        output: &mut [u8],
    ) -> Result<PackedYuvLayout> {
        self.packed_into(reservation, output, |resources| self.submit_capture(resources, source, true))
    }

    fn packed_into(
        &self,
        mut reservation: FrameReservation,
        output: &mut [u8],
        submit: impl FnOnce(&MediaFrameResources) -> Result<wgpu::SubmissionIndex>,
    ) -> Result<PackedYuvLayout> {
        if !Arc::ptr_eq(&reservation.state, &self.state) {
            bail!("GPU frame reservation belongs to another pool")
        }
        let layout = self.packed_layout()?;
        if output.len() != layout.byte_length {
            bail!(
                "packed video target must contain exactly {} bytes, received {}",
                layout.byte_length,
                output.len()
            )
        }
        let slot_index = reservation.slot.take().expect("live frame reservation");
        let resources = reservation.resources.clone();

        let result = (|| {
            let submission = submit(&resources)?;
            let readback = resources
                .packed_readback
                .as_ref()
                .expect("packed video readback buffer");
            let (sender, receiver) = mpsc::channel();
            readback
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |result| {
                    let _ = sender.send(result);
                });
            self.wait_for_media_completion(submission)?;
            receiver
                .recv()
                .map_err(|_| anyhow!("packed video readback callback was not delivered"))?
                .map_err(|error| anyhow!("failed to map packed video readback: {error}"))?;
            let mapped = readback.slice(..).get_mapped_range();
            output.copy_from_slice(&mapped[..layout.byte_length]);
            drop(mapped);
            readback.unmap();
            Ok(())
        })();

        if let Err(error) = result {
            self.state.release(slot_index, false);
            return Err(error);
        }
        self.state.completed();
        self.state.release(slot_index, true);
        Ok(layout)
    }

    fn wait_for_media_completion(&self, submission: wgpu::SubmissionIndex) -> Result<()> {
        self.context
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .map(|_| ())
            .map_err(|error| anyhow!("failed while waiting for GPU media completion: {error}"))
    }
}

impl Drop for GpuFramePool {
    fn drop(&mut self) {
        self.close();
    }
}

impl PoolState {
    fn lock(&self) -> std::sync::MutexGuard<'_, PoolInner> {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn completed(&self) {
        self.lock().stats.completed += 1;
    }

    fn release(&self, index: usize, count_reuse: bool) {
        let mut inner = self.lock();
        if !inner.slots[index].leased {
            return;
        }
        inner.slots[index].leased = false;
        inner.stats.in_flight -= 1;
        inner.stats.available += 1;
        if count_reuse {
            // Reuse is counted on the next acquisition, not release.
        }
    }

    fn retire(&self, index: usize) {
        let mut inner = self.lock();
        if !inner.slots[index].leased {
            return;
        }
        inner.slots[index].leased = false;
        inner.slots[index].retired = true;
        inner.stats.in_flight -= 1;
        inner.stats.retired += 1;
    }
}

impl Drop for FrameReservation {
    fn drop(&mut self) {
        if let Some(index) = self.slot.take() {
            self.state.release(index, false);
        }
    }
}

impl MediaFrame {
    pub fn width(&self) -> u32 {
        self.resources.width
    }
    pub fn height(&self) -> u32 {
        self.resources.height
    }
    pub fn format(&self) -> &'static str {
        self.format.name()
    }
    pub fn backend(&self) -> &'static str {
        backend_name(self.backend)
    }
    pub fn handle_type(&self) -> Option<&'static str> {
        native_handle_type(self.backend)
    }
    pub fn sequence(&self) -> u64 {
        self.sequence
    }
    pub fn released(&self) -> bool {
        self.slot.is_none()
    }
    pub fn plane_count(&self) -> usize {
        self.format.plane_formats().len()
    }

    pub fn plane_format(&self, index: usize) -> Result<&'static str> {
        match (self.format, index) {
            (MediaOutputFormat::Rgba8, 0) => Ok("rgba8unorm"),
            (MediaOutputFormat::Nv12, 0) => Ok("r8unorm-y"),
            (MediaOutputFormat::Nv12, 1) => Ok("rg8unorm-uv"),
            (MediaOutputFormat::P010, 0) => Ok("r16unorm-y10-msb"),
            (MediaOutputFormat::P010, 1) => Ok("rg16unorm-uv10-msb"),
            (MediaOutputFormat::I420, 0) => Ok("r8unorm-y"),
            (MediaOutputFormat::I420, 1) => Ok("r8unorm-u"),
            (MediaOutputFormat::I420, 2) => Ok("r8unorm-v"),
            _ => bail!("media plane index {index} is out of range"),
        }
    }

    pub fn plane_dimensions(&self, index: usize) -> Result<(u32, u32)> {
        if index >= self.plane_count() {
            bail!("media plane index {index} is out of range")
        }
        Ok(if index == 0 || self.format == MediaOutputFormat::Rgba8 {
            (self.width(), self.height())
        } else {
            (self.width() / 2, self.height() / 2)
        })
    }

    pub fn plane_bytes_per_row(&self, index: usize) -> Result<u32> {
        let (width, _) = self.plane_dimensions(index)?;
        let bytes = match (self.format, index) {
            (MediaOutputFormat::Rgba8, 0) => 4,
            (MediaOutputFormat::Nv12, 0) => 1,
            (MediaOutputFormat::Nv12, 1) => 2,
            (MediaOutputFormat::P010, 0) => 2,
            (MediaOutputFormat::P010, 1) => 4,
            (MediaOutputFormat::I420, _) => 1,
            _ => unreachable!(),
        };
        Ok(width * bytes)
    }

    pub fn plane_handle(&mut self, index: usize) -> Result<u64> {
        self.ensure_live()?;
        let texture = self.plane_texture(index)?;
        let handle = native_handle(texture, self.backend).ok_or_else(|| {
            anyhow!(
                "native GPU texture handles are unsupported for {}",
                self.backend()
            )
        })?;
        self.external_use_pending = true;
        Ok(handle)
    }

    pub fn plane_texture(&self, index: usize) -> Result<&wgpu::Texture> {
        self.ensure_live()?;
        match (self.format, index) {
            (MediaOutputFormat::Rgba8, 0) => Ok(&self.resources.rgba),
            (MediaOutputFormat::I420, 0) => self
                .resources
                .y
                .as_ref()
                .ok_or_else(|| anyhow!("missing Y plane")),
            (MediaOutputFormat::I420, 1) => self
                .resources
                .u
                .as_ref()
                .ok_or_else(|| anyhow!("missing U plane")),
            (MediaOutputFormat::I420, 2) => self
                .resources
                .v
                .as_ref()
                .ok_or_else(|| anyhow!("missing V plane")),
            (_, 0) => self
                .resources
                .y
                .as_ref()
                .ok_or_else(|| anyhow!("missing Y plane")),
            (_, 1) => self
                .resources
                .uv
                .as_ref()
                .ok_or_else(|| anyhow!("missing UV plane")),
            _ => bail!("media plane index {index} is out of range"),
        }
    }

    pub fn expected_state(&self, index: usize) -> Result<&'static str> {
        self.plane_dimensions(index)?;
        if self.readback_state {
            return Ok(match self.backend {
                wgpu::Backend::Vulkan => "VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL",
                wgpu::Backend::Dx12 => "D3D12_RESOURCE_STATE_COPY_SOURCE",
                wgpu::Backend::Metal => {
                    "metal-resource-state-untracked; same-command-queue ordering required"
                }
                _ => "wgpu-backend-managed-copy-source",
            });
        }
        Ok(match (self.backend, self.format) {
            (wgpu::Backend::Vulkan, MediaOutputFormat::Rgba8) => {
                "VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL"
            }
            (wgpu::Backend::Vulkan, _) => "VK_IMAGE_LAYOUT_GENERAL",
            (wgpu::Backend::Dx12, MediaOutputFormat::Rgba8) => "D3D12_RESOURCE_STATE_COPY_DEST",
            (wgpu::Backend::Dx12, _) => "D3D12_RESOURCE_STATE_UNORDERED_ACCESS",
            (wgpu::Backend::Metal, _) => {
                "metal-resource-state-untracked; same-command-queue ordering required"
            }
            _ => "wgpu-backend-managed",
        })
    }

    pub fn complete_external_use(&mut self) -> Result<()> {
        self.ensure_live()?;
        self.external_use_pending = false;
        Ok(())
    }

    pub(crate) fn worker(&self) -> &MediaWorker {
        &self.state.worker
    }

    pub fn release(&mut self) -> Result<()> {
        if self.external_use_pending {
            bail!(
                "external GPU use is pending; finish external work, restore every plane to requiredStateOnRelease, then call completeExternalUse()"
            )
        }
        if let Some(index) = self.slot.take() {
            self.state.release(index, true);
        }
        Ok(())
    }

    fn ensure_live(&self) -> Result<()> {
        if self.released() {
            bail!("GPU media frame lease has been released")
        }
        Ok(())
    }
}

impl Drop for MediaFrame {
    fn drop(&mut self) {
        if let Some(index) = self.slot.take() {
            if self.external_use_pending {
                self.state.retire(index);
            } else {
                self.state.release(index, true);
            }
        }
    }
}
