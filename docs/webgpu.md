# WebGPU path: three.js `WebGPURenderer` in Node.js

`@headless-three/renderer/webgpu` is a second, independent way to use this
package. Instead of walking the scene graph with the package's own renderer, it
gives Node.js the WebGPU JavaScript API (`navigator.gpu`) on the package's native
`wgpu`, so that three.js' own `WebGPURenderer` (`three/webgpu`) runs unchanged.
Node materials, TSL, compute, render targets, post-processing and everything
else that three draws through WebGPU then work by construction, and the pictures
are those of browser WebGPU.

The scene renderer (`render()`, `Renderer`, `createGpuFramePool()`) is unchanged
and remains the supported production path; the two paths share the native
addon, its media conversion and nothing else.

## Quick start

```js
import fs from 'node:fs'
import { HeadlessCanvas, installWebGPUGlobals } from '@headless-three/renderer/webgpu'

installWebGPUGlobals() // before three/webgpu is imported
const THREE = await import('three/webgpu')

const canvas = new HeadlessCanvas(640, 480)
const renderer = new THREE.WebGPURenderer({ canvas })
await renderer.init()

const scene = new THREE.Scene()
const camera = new THREE.PerspectiveCamera(45, 640 / 480, 0.1, 100)
camera.position.set(2, 2, 3)
camera.lookAt(0, 0, 0)
scene.add(new THREE.Mesh(new THREE.BoxGeometry(), new THREE.MeshStandardNodeMaterial({ color: 0xe84d3d })))
scene.add(new THREE.DirectionalLight(0xffffff, 3))

renderer.render(scene, camera)
fs.writeFileSync('frame.png', await canvas.toPNG())
```

`installWebGPUGlobals()` must run before `three/webgpu` is first imported: three
reads `self.GPUShaderStage` when its WGSL builder module loads, and
`WebGPURenderer.init()` starts three's animation loop through
`self.requestAnimationFrame`.

## What the entry exports

| Export | Purpose |
| --- | --- |
| `installWebGPUGlobals(options?)` | Defines, only where absent: `navigator.gpu`, `GPUBufferUsage`, `GPUTextureUsage`, `GPUShaderStage`, `GPUMapMode`, `GPUColorWrite`, every `GPU*` class, `self`, `ImageBitmap`, `createImageBitmap`, a `VideoFrame` placeholder (three tests `instanceof VideoFrame` on every image texture), `ProgressEvent` (three's `FileLoader`), and `requestAnimationFrame`/`cancelAnimationFrame` as unref'd 16 ms timers (`options.animationFrame: false` leaves them out). Returns `{ gpu, installed }`. |
| `getGPU()` | The process-wide `GPU` object, without touching globals. |
| `HeadlessCanvas` | A canvas-like object: `width`/`height`, a CSS-like `style`, event target, `getContext('webgpu')`. Frames: `readPixels()` / `readPixelsSync()` (RGBA8, top row first), `toPNG()` / `toPNGSync()`, `createFramePool()`. |
| `GPUCanvasContext` | `configure()`, `unconfigure()`, `getConfiguration()`, `getCurrentTexture()`; formats `rgba8unorm` (preferred), `bgra8unorm`, `rgba16float`. |
| `createFramePool(device, options)` / `canvas.createFramePool(options)` | A GPU media frame pool on the WebGPU device (see below). |
| `createImageBitmap()`, `ImageBitmap`, `decodeImageBitmap()` | Decoded image sources for `copyExternalImageToTexture`. |
| `prepareTextureImages(root)` | Decodes the encoded image bytes that this package's Node loaders store in `texture.image`. |
| `GPU`, `GPUAdapter`, `GPUDevice`, … | The WebGPU classes, for `instanceof` checks and typing. |

TypeScript declarations ship with the entry (`dist/webgpu/index.d.ts`).

## WebGPU semantics

- Promises: `requestAdapter()`, `requestDevice()`, `GPUBuffer.mapAsync()`,
  `createRenderPipelineAsync()`/`createComputePipelineAsync()` (rejecting with
  `GPUPipelineError`), `popErrorScope()`, `queue.onSubmittedWorkDone()`,
  `device.lost`. Waiting happens off the JavaScript thread; the event loop is never
  blocked by a map or a submission.
- Errors: every wgpu error passes the device's error-scope stack
  (`pushErrorScope`/`popErrorScope`, filters `validation`, `out-of-memory`,
  `internal`); unscoped errors are dispatched as `uncapturederror` events
  (`GPUUncapturedErrorEvent`) and, when nobody listens, printed once each up to 100
  times like a browser console. `popErrorScope()` on an empty stack rejects with
  `OperationError`.
- Buffer mapping follows the specification's state machine (`unmapped`,
  `pending`, `mapped`), with `OperationError` and `AbortError` where it requires
  them. `getMappedRange()` returns JavaScript-owned ArrayBuffers; `unmap()` writes
  them back and detaches them.
- WGSL goes to naga unchanged. Shader compilation errors are validation errors and
  `GPUShaderModule.getCompilationInfo()` returns naga's messages.
- Features and limits are those the device has. The adapter reports the WebGPU
  features that the adapter supports and that this implementation supports end to
  end; a device gets the WebGPU default limits unless better ones are requested.
  `subgroups` is never offered: naga does not accept `enable subgroups;` yet, and
  three only writes that directive when the feature is present.

## Frames: readback and the GPU media frame pool

`canvas.readPixels()` reads the latest frame (the current texture within the task
that rendered it, otherwise the last presented one). With the context's
`alphaMode: 'opaque'` the alpha channel reads as 255; with `'premultiplied'` (three's
default, `alpha: true`) it is returned as rendered.

The canvas keeps a swap chain of three textures. A new texture is handed out at
the first `getCurrentTexture()` of a task; when the CPU is more than two frames
ahead of the GPU, that call waits for the oldest frame.

For video, `canvas.createFramePool({ format, capacity, overflow })` creates a pool
of the canvas size on the canvas' device. It uses the same conversion as
`Renderer.createGpuFramePool()` (see [GPU media output](./gpu-native-output.md)):

```js
const pool = canvas.createFramePool({ format: 'nv12-packed', capacity: 1, overflow: 'drop-newest' })
const target = Buffer.allocUnsafeSlow(canvas.width * canvas.height * 1.5)
renderer.render(scene, camera)
const frame = await pool.captureNv12(canvas, target) // tight NV12, BT.601 limited range
```

`capture(canvas)` returns a `GpuMediaFrameLease` (`rgba8unorm`, `nv12-planes`,
`p010-planes`, `i420-planes`), `captureI420()` and `captureNv12()` return packed CPU
frames. The canvas frame is copied into the pool's slot and converted in one
submission on the GPU; only the packed formats read anything back, and only the
packed bytes. The canvas format must be `rgba8unorm` (the preferred format) or
`rgba8unorm-srgb`, and the pool size must equal the canvas size in device pixels.

## Images in Node.js

three uploads image textures with `queue.copyExternalImageToTexture()` and sizes
them from `image.width`/`image.height`. This entry accepts as `source`:

- an `ImageBitmap` from this entry (`createImageBitmap()` or `decodeImageBitmap()`),
- an ImageData-like `{ data, width, height }` with tightly packed RGBA8 data,
- a `HeadlessCanvas` (its latest frame) or its `GPUCanvasContext`,
- encoded PNG, JPEG or WebP bytes (ArrayBuffer, typed array or Buffer).

`flipY`, `premultipliedAlpha` and destination formats `r8unorm`, `rg8unorm`,
`rgba8unorm(-srgb)`, `bgra8unorm(-srgb)`, `rgb10a2unorm`, `r16float`, `rg16float`,
`rgba16float`, `r32float`, `rg32float` and `rgba32float` are handled; colour values
keep their sRGB encoding, as a browser copy in the `srgb` colour space does.

With `installWebGPUGlobals()`, three's `GLTFLoader` finds `createImageBitmap` and
loads glTF and VRM images as `ImageBitmap`s by itself (Node's `fetch()` must be able
to read the asset URLs; `file://` needs a small fetch wrapper, see
`packages/webgpu-conformance/lib/fixtures.mjs`). Scenes loaded with this package's
`loadGltfFromFile()`/`loadVrmFromFile()` keep encoded bytes in `texture.image`, which
three would size as 1×1: call `prepareTextureImages(gltf.scene)` before the first
render. `createImageBitmap()` cannot resize (`resizeWidth`/`resizeHeight` throw).

## three.js versions

three r187 (the current release) and r180 run unchanged; the conformance scenes run
with both. For VRM, `@pixiv/three-vrm` 3.4.4's node materials do not load with r187
(they import `transformedNormalView`, which r187 removed): use 3.6.1 or later there.
three r187's `WebGPURenderer` builds descriptors as classes and reads
`GPUTexture.textureBindingViewDimension` and the `swizzle` of texture views; this
entry supports both (only the identity swizzle `'rgba'`, as the device has no
`texture-component-swizzle` feature).

- three starts a node frame (which updates skinning bone matrices) only in its
  own `requestAnimationFrame` loop. Rendering new poses back to back with no tick in
  between draws a skinned mesh in a stale pose, in browsers as well. When rendering
  outside the animation loop, start a frame before each new pose:
  `renderer._nodes.nodeFrame.update()`. A server that renders on a timer gets the
  ticks from the installed `requestAnimationFrame`.
- three renders the scene into a half-float target and converts to the output
  colour space in a final pass; blending happens in linear light.

## Not supported

- `GPUDevice.importExternalTexture()` and `externalTexture` bindings (no video in Node.js).
- `subgroups` (naga), `texture-formats-tier1/2`, and the WGSL language features list
  (`navigator.gpu.wgslLanguageFeatures` is empty).
- GLSL: `WebGPURenderer` does not compile GLSL, so `ShaderMaterial`,
  `RawShaderMaterial` and `onBeforeCompile` stay unsupported here as in browser WebGPU.
- A window surface: frames are offscreen textures only.
- The implementation is lenient in a few places where browsers validate: render
  bundles are spliced into the pass that executes them (pass state is not reset
  afterwards), and the device enables wgpu's adapter-specific texture format
  features for the media pool (some storage formats validate that browsers reject).

## Conformance

`packages/webgpu-conformance` (private) pins three 0.187.0 with @pixiv/three-vrm 3.6.1,
and three 0.180.0 with @pixiv/three-vrm 3.4.4 as aliases, and runs six acceptance scenes
with three's `WebGPURenderer` unchanged, once per release: lit
`MeshStandardNodeMaterial` meshes with textures and a shadow; a skinned glTF and a
morph-target glTF over four frames; a custom TSL material; a render target plus a
full-screen post-process quad; a compute node with readback; a VRM with
`MToonNodeMaterial` at pixel ratios 1 and 2. References come from the same scenes on
Dawn (npm `webgpu`), one set per release. On Apple Metal the outputs of this
implementation, Dawn and Chrome 158 WebGPU agree within 1 level against Dawn and within
2 levels against Chrome on every frame, at pixel ratios 1 and 2, for r187 and for r180
(the Chrome differences are its JPEG decoder on one texture). With r187, three's bloom,
`SkyMesh`, `WaterMesh` and storage-texture compute also equal Dawn; `Line2` differs at one
edge pixel of 76,800; the `TiledLighting` addon no longer exists (removed in r185).
On Linux with Mesa llvmpipe the same scenes stay within a mean difference of
0.6 and a p99 of 7 levels of the Metal references, with isolated edge pixels
rasterized differently (measured with r180). The surface three r180 uses for these
scenes, recorded on Dawn, is 48 methods, 13 attributes, 233 descriptor fields, 5
texture formats and 5 vertex formats; r187 adds error scopes, `device.destroy()`,
`onuncapturederror`, `textureBindingViewDimension`, view `swizzle`, ranged buffer
mapping, `rg16float` and `uint16` indices, and no longer calls `setViewport`.

The scene test compares with committed references and does not load Dawn. Dawn is
needed only to render new references: npm `webgpu` 0.6.2 ships binaries that need
macOS 26.0 or later, Linux x64/arm64 with glibc 2.34 or later, or Windows x64/arm64.

## Cost

One VRM character (MToon materials, 8 textures decoded once and limited to a
1024-pixel edge), 1280×720, 30 fps paced, packed NV12 out, Apple M3 Pro, measured with
three r180 and the r180 shading of the scene renderer (not repeated with r187):

| | Scene renderer, classic `MToonMaterial` | WebGPU path, node MToon material |
| --- | ---: | ---: |
| CPU per frame, all threads | 24.3 ms (61 % of one core) | 3.2 ms (9.6 %) |
| JavaScript thread per frame, median / p95 | 13.8 / 57.5 ms | 2.0 / 4.0 ms |
| Frame latency, median / p95 | 28.7 / 92.7 ms | 4.0 / 8.1 ms |
| GPU render passes (three's timestamp queries) | – | 0.39 ms |
| First frame after load | 192 ms | 282 ms |
| Peak memory footprint (`/usr/bin/time -l`) | 3.0 GB | 0.82 GB |

The scene renderer skins and morphs on the CPU and re-extracts the scene every
frame; three's `WebGPURenderer` does both on the GPU and updates only uniforms. The
first frame of the WebGPU path includes compiling its pipelines. Without a GPU
(Mesa llvmpipe) the WebGPU path drew a VRM at 1280x720 at 15 to 22 fps with about
five cores busy; see [Scale budgets](./scale-budgets.md#webgpu-path-cost).

## Design

Native objects are integer ids in a registry (`engine/webgpu/`); their JavaScript
wrappers release them when collected, and `device.destroy()`, `buffer.destroy()`,
`texture.destroy()`, and `pool.close()` release native `wgpu` handles and pool
resources immediately so multi-session servers do not retain GPU memory across
sessions. WebGPU devices default to `wgpu::MemoryHints::MemoryUsage` to keep
per-device allocator slabs compact; set `HEADLESS_THREE_MEMORY_HINTS=performance`
to request larger slabs. Creation descriptors cross as JSON with GPU
objects replaced by ids, and `wgpu-types`' serde names are the WebGPU enum strings.
`GPUCommandEncoder`, its passes and `GPURenderBundleEncoder` record 32-bit words in
JavaScript; `finish()` is the encoder's only native call and replays the stream into
a wgpu command buffer. Error scopes are a per-device stack fed by wgpu's
uncaptured-error handler; events reach JavaScript through a weak thread-safe
function. The approach follows the published designs of Deno's `ext/webgpu` and
ThreeRT's `navigator.gpu` (both MIT); no code was copied.
