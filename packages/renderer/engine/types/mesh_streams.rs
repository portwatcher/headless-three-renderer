use anyhow::{Result, anyhow};
use napi::bindgen_prelude::Buffer;
use napi_derive::napi;

use super::SceneMesh;

/// Private transport for the renderer's owned geometry snapshots. Vertex
/// data stays f64 across N-API to preserve the existing validation and math.
#[napi(object)]
pub struct NativeMeshGeometryStreams {
    pub positions: Buffer,
    pub indices: Option<Buffer>,
    pub normals: Option<Buffer>,
    pub colors: Option<Buffer>,
    pub uvs: Option<Buffer>,
    pub uvs2: Option<Buffer>,
}

pub(crate) struct MeshStreams<'a> {
    pub positions: &'a [f64],
    pub indices: Option<&'a [u32]>,
    pub normals: Option<&'a [f64]>,
    pub colors: Option<&'a [f64]>,
    pub uvs: Option<&'a [f64]>,
    pub uvs2: Option<&'a [f64]>,
}

impl SceneMesh {
    pub(crate) fn geometry_streams(&self) -> Result<MeshStreams<'_>> {
        if let Some(streams) = &self.geometry_streams {
            return Ok(MeshStreams {
                positions: cast(&streams.positions, "positions")?,
                indices: optional_cast(streams.indices.as_ref(), "indices")?,
                normals: optional_cast(streams.normals.as_ref(), "normals")?,
                colors: optional_cast(streams.colors.as_ref(), "colors")?,
                uvs: optional_cast(streams.uvs.as_ref(), "uvs")?,
                uvs2: optional_cast(streams.uvs2.as_ref(), "uvs2")?,
            });
        }
        Ok(MeshStreams {
            positions: &self.positions,
            indices: self.indices.as_deref(),
            normals: self.normals.as_deref(),
            colors: self.colors.as_deref(),
            uvs: self.uvs.as_deref(),
            uvs2: self.uvs2.as_deref(),
        })
    }
}

fn optional_cast<'a, T: bytemuck::AnyBitPattern>(
    buffer: Option<&'a Buffer>,
    field: &str,
) -> Result<Option<&'a [T]>> {
    buffer.map(|bytes| cast(bytes, field)).transpose()
}

fn cast<'a, T: bytemuck::AnyBitPattern>(bytes: &'a Buffer, field: &str) -> Result<&'a [T]> {
    bytemuck::try_cast_slice(bytes.as_ref())
        .map_err(|error| anyhow!("invalid packed geometry stream {field}: {error:?}"))
}
