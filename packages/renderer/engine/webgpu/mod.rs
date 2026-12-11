//! A WebGPU JavaScript API (`navigator.gpu`) on wgpu, exposed to the TypeScript
//! layer in `api/webgpu/` as flat functions over integer object ids.
//!
//! This path is independent of the scene renderer: it runs three.js'
//! `WebGPURenderer` unchanged. See `docs/webgpu.md`.

mod adapter;
mod canvas;
mod commands;
mod desc;
mod errors;
mod frame_pool;
mod image;
mod pipelines;
mod queue;
mod registry;
mod resources;

pub(crate) use frame_pool::capture_texture;
