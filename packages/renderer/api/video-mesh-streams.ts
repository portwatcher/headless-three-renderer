import type { NativeRenderScene } from './types'

// Extraction arrays are snapshots. Geometry versions replace static arrays;
// skinning and morphing produce new arrays. Cache only by snapshot identity.
const vertexStreams = new WeakMap<number[], Buffer>()
const indexStreams = new WeakMap<number[], Buffer>()

function vertexBytes(values: number[] | undefined): Buffer | undefined {
  if (values === undefined) return undefined
  let bytes = vertexStreams.get(values)
  if (bytes === undefined) {
    bytes = Buffer.from(Float64Array.from(values).buffer)
    vertexStreams.set(values, bytes)
  }
  return bytes
}

function indexBytes(values: number[] | undefined): Buffer | undefined {
  if (values === undefined) return undefined
  let bytes = indexStreams.get(values)
  if (bytes === undefined) {
    bytes = Buffer.from(Uint32Array.from(values).buffer)
    indexStreams.set(values, bytes)
  }
  return bytes
}

export function packVideoMeshStreams(scene: NativeRenderScene): void {
  scene.meshes = scene.meshes?.map((mesh) => {
    if (mesh.positions.length === 0) return mesh
    const { positions, indices, normals, colors, uvs, uvs2, ...material } = mesh
    const packed = {
      ...material,
      positions: [],
      geometryStreams: {
        positions: vertexBytes(positions),
        indices: indexBytes(indices),
        normals: vertexBytes(normals),
        colors: vertexBytes(colors),
        uvs: vertexBytes(uvs),
        uvs2: vertexBytes(uvs2),
      },
    }
    return packed
  })
}
