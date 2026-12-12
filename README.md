# headless-three

Headless Three.js ecosystem for rendering Three.js scenes outside the browser.

## Packages

| Package | Description |
|---|---|
| [`@headless-three/renderer`](./packages/renderer) | Headless `wgpu` renderer for Three.js scenes in Node.js, and a WebGPU API (`@headless-three/renderer/webgpu`) for three.js' own `WebGPURenderer` |
| [`@headless-three/webgpu-conformance`](./packages/webgpu-conformance) | Private: three.js r187 and r180 `WebGPURenderer` acceptance scenes compared with Dawn |

## `@headless-three/renderer`

This package is for Node.js environments where WebGL is not available. Build or load a normal Three.js scene graph, pass the `THREE.Scene` or `THREE.Object3D` root and `THREE.Camera` to the package, and the native addon renders it with `wgpu`.

### Install

```bash
npm install @headless-three/renderer three
```

### Quick Start

```js
import fs from 'node:fs'
import * as THREE from 'three'
import { render } from '@headless-three/renderer'

const scene = new THREE.Scene()
scene.background = new THREE.Color(0.04, 0.045, 0.05)

const geometry = new THREE.BoxGeometry(1, 1, 1)
const material = new THREE.MeshBasicMaterial({ color: 0xe84d3d })
scene.add(new THREE.Mesh(geometry, material))

const camera = new THREE.PerspectiveCamera(45, 1, 0.01, 100)
camera.position.set(2.5, 1.8, 3.2)
camera.lookAt(0, 0, 0)

const imageBuffer = render(scene, camera, {
  width: 512,
  height: 512,
})

fs.writeFileSync('render.png', imageBuffer)
```

With local glTF/GLB assets, render the loaded root directly:

```js
import fs from 'node:fs'
import * as THREE from 'three'
import { loadGltfFromFile, render } from '@headless-three/renderer'

const gltf = await loadGltfFromFile('./model.glb')

const camera = new THREE.PerspectiveCamera(45, 1, 0.01, 100)
camera.position.set(2, 1.5, 4)
camera.lookAt(0, 0, 0)

const imageBuffer = render(gltf.scene, camera, {
  width: 1024,
  height: 1024,
})

fs.writeFileSync('render.png', imageBuffer)
```

For local Node.js glTF/GLB loading with external buffers or texture files, see the [Node loader setup guide](./docs/node-loader-setup.md). The repository also includes runnable [glTF](./examples/render-gltf.mjs) and [VRM/VRMA](./examples/render-vrm.mjs) examples.

### API

The module exports a convenience `render(scene, camera, options)` function and a reusable `Renderer` class:

```js
import { Renderer } from '@headless-three/renderer'

const renderer = new Renderer()
const imageBuffer = renderer.render(scene, camera, { width: 512, height: 512 })
```

`Renderer.renderAsync(scene, camera, options)` is a Promise-returning compatibility wrapper around the same scene-output contract.

For real-time media, `Renderer.createGpuFramePool()` provides bounded pooled
GPU RGBA/NV12/P010 output and a packed CPU I420 fallback for
`RTCVideoSource.onFrame()`-style consumers. See the [GPU media output
contract](./docs/gpu-native-output.md) for scheduling, lifetime, and
encoder-native capability boundaries.

`Renderer.sortObjects`, `Renderer.opaque`, `Renderer.transparent`, `Renderer.setOpaqueSort(fn)`, `Renderer.setTransparentSort(fn)`, and the matching `render()` options (`sortObjects`, `opaque`, `transparent`, `opaqueSort`, `transparentSort`) control native draw-list sorting and bucket inclusion.

It also exports Node loader helpers:

- `loadGltfFromFile(filePath, options)`: loads local `.gltf` or `.glb` files from relative paths, absolute paths, or `file://` URLs with encoded texture handlers and local `file://` buffer support already installed.
- `loadVrmFromFile(filePath, options)`: loads local VRM files with `@pixiv/three-vrm`'s `VRMLoaderPlugin` registered. The Pixiv package remains an optional dependency in your project.
- `loadVrmAnimationFromFile(filePath, options)`: loads local VRMA files with `@pixiv/three-vrm-animation`'s `VRMAnimationLoaderPlugin` registered. The animation package remains optional.
- `applyVrmAnimation(vrm, vrmAnimation, options)`: creates and applies a VRMA animation clip for still-frame rendering.
- `createNodeGltfLoader(rootDir, options)`: creates a configured `GLTFLoader` bundle for advanced flows, including plugin registration through `options.configureLoader`.
- `createEncodedImageTextureLoader(rootDir, manager)` / `EncodedImageTextureLoader`: a `LoadingManager` image handler for local PNG/JPEG/WebP files, PNG/JPEG/WebP data URIs, and PNG/JPEG/WebP Blob URLs.
- `installLocalFileFetch()`: a small `file://` fetch bridge for Three.js `FileLoader` when loading local external glTF buffers.
- `resolveLocalAssetPath(url, rootDir)`: shared path resolution for local loader helpers.

### WebGPU path: three.js `WebGPURenderer` in Node.js

`@headless-three/renderer/webgpu` gives Node.js the WebGPU JavaScript API (`navigator.gpu`) on the same native `wgpu`, so that three.js' own `WebGPURenderer` runs unchanged: node materials, TSL, compute, render targets and post-processing, with the pictures of browser WebGPU. It is an additional path; the scene renderer above is unchanged.

```js
import { HeadlessCanvas, installWebGPUGlobals } from '@headless-three/renderer/webgpu'

installWebGPUGlobals() // navigator.gpu and the page globals three reads, only where absent
const THREE = await import('three/webgpu')

const canvas = new HeadlessCanvas(1280, 720)
const renderer = new THREE.WebGPURenderer({ canvas })
await renderer.init()
renderer.render(scene, camera)

const png = await canvas.toPNG()
const pool = canvas.createFramePool({ format: 'nv12-packed', capacity: 1 })
const nv12 = await pool.captureNv12(canvas) // GPU conversion, packed NV12 readback only
```

See the [WebGPU path guide](./docs/webgpu.md) for the API, image sources, frame pools, three.js version notes, parity with Dawn and Chrome, and cost.

### Supported Three.js Surface

See the versioned [compatibility matrix](./docs/compatibility.md) for the public support contract, known gaps, and platform package status. Scale-test budgets and platform notes are documented in [docs/scale-budgets.md](./docs/scale-budgets.md).

The current release supports:

- Scene roots as `THREE.Scene` or `THREE.Object3D`, plus perspective, orthographic, array, and cube cameras.
- PNG output by default, raw RGBA output with `format: 'rgba'`, viewport and scissor rectangles, render targets, cube targets, readback helpers, selected color attachments, and depth texture readback.
- Scene backgrounds from colors, CSS color strings, 2D textures, equirectangular textures, cube textures, and supported PMREM/CubeUV inputs.
- Output color-space controls, tone mapping controls, clear-color state, clipping planes, post-processing effects, and auxiliary render modes for mask, object-id, normal, and depth output.
- `THREE.Mesh`, `SkinnedMesh`, `InstancedMesh`, `InstancedBufferGeometry`, `BatchedMesh`, sprites, points, lines, dashed lines, LOD, morph targets, geometry groups, vertex colors, frustum culling, layers, render ordering, and custom sort callbacks.
- Common built-in materials including `MeshBasicMaterial`, `MeshLambertMaterial`, `MeshPhongMaterial`, `MeshStandardMaterial`, `MeshPhysicalMaterial`, `MeshNormalMaterial`, `MeshMatcapMaterial`, `MeshToonMaterial`, `MeshDepthMaterial`, `MeshDistanceMaterial`, `ShadowMaterial`, sprite, point, line, and dashed-line materials.
- PBR metallic/roughness lighting, physical material extensions, alpha testing, alpha hash, alpha-to-coverage, wireframe output, fog, blending, stencil state, local and global clipping, and material render-state validation.
- Raw texture data and encoded PNG/JPEG/WebP texture buffers, including common channel formats, color-space handling, UV transforms, selected UV channels, wrap modes, filters, generated mipmaps, explicit raw mipmaps on supported slots, anisotropy, canvas-like texture readback, and WebP helper probing.
- Ambient, directional, point, spot, hemisphere, rect-area, and light-probe lighting in Three.js r155+ physical light units, plus directional, spot, point, and cascaded directional shadows within the documented native shadow-layer budget.
- Image-based lighting from scene environments, reflection probes, and supported material `envMap` inputs, including equirectangular, six-face cube, CubeUV, and packed PMREM/CubeUV sources, through a GPU port of the Three.js r187 `PMREMGenerator` for standard and physical materials (and the irradiance for Lambert and Phong).
- Lighting, sRGB output, and sRGB texture filtering follow Three.js r187 `WebGLRenderer` (the DFG lookup table, multi-scattering for direct light, the cube PMREM with GGX mip levels, environment light for Lambert and Phong, Vogel-disk PCF shadows); a parity suite compares 42 scenes with Chrome WebGL output within 2-3 levels. Three.js 0.150 and later load and render; with r180 the look is that of r187.
- VRM and VRMA still-frame flows through the optional Pixiv loaders, CPU skinning, skeletal animation, and morph targets. Pixiv MToon surfaces retain authored shade colors, rim/matcap lighting, and extruded outlines; see the compatibility matrix for remaining limitations.
- WebGLRenderer/CommonRenderer compatibility state for many high-level renderer properties and no-op lifecycle methods that existing Three.js integrations probe.
- Custom WGSL fragment bodies through `material.userData.headlessThreeRenderer.fragmentWgsl`.

ShaderMaterial, RawShaderMaterial, NodeMaterial, browser WebGL context access, real WebXR session binding, compressed texture decoding, live video texture readback, WebGPU compute, and direct low-level WebGL buffer or texture binding are outside the scene-oriented API unless the compatibility matrix documents a covered adapter path. NodeMaterial, TSL and WebGPU compute are available through the WebGPU path (`@headless-three/renderer/webgpu`).

Invalid option containers, malformed Three.js-like objects, unsupported constants, incompatible texture formats, and unsupported renderer escape hatches fail with explicit errors instead of falling through to a browser-only path.

### Native Packages

The main package depends on optional native packages for the current platform:

- `@headless-three/renderer-darwin-arm64`
- `@headless-three/renderer-darwin-x64`
- `@headless-three/renderer-linux-arm64-gnu`
- `@headless-three/renderer-linux-x64-gnu`
- `@headless-three/renderer-win32-x64-msvc`

Install the main package, not the platform package directly.

## Documentation

- [`@headless-three/renderer` README](./packages/renderer/README.md)
- [Three.js compatibility matrix](./docs/compatibility.md)
- [Khronos glTF Sample Asset Coverage](./docs/gltf-sample-assets.md)
- [Node loader setup](./docs/node-loader-setup.md)
- [Scale budgets](./docs/scale-budgets.md)
- [Release notes](./docs/release-notes.md)
- [Release checklist](./docs/release-checklist.md)
- [GPU media output](./docs/gpu-native-output.md)
- [WebGPU path: three.js WebGPURenderer in Node.js](./docs/webgpu.md)

## Examples

- [Render a local glTF/GLB asset](./examples/render-gltf.mjs)
- [Render a VRM avatar, optionally with VRMA animation](./examples/render-vrm.mjs)
- [Render through a bounded GPU media pool](./examples/render-gpu-media.mjs)

## Development

```bash
pnpm install
pnpm -r build
pnpm -r test
```

Releases are tag-driven: push `v<semver>` to trigger the publish workflow.
