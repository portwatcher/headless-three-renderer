// WebGPU JavaScript API on the native wgpu (`@headless-three/renderer/webgpu`):
// semantics that three.js' WebGPURenderer relies on, without three.js.
import assert from 'node:assert/strict'
import { execFile } from 'node:child_process'
import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { after, before, test } from 'node:test'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'

const execFileAsync = promisify(execFile)
const require = createRequire(import.meta.url)
const webgpu = require('../dist/webgpu/index.js')
const native = require('../native.js')

let device
let adapter
const uncaptured = []

before(async () => {
  webgpu.installWebGPUGlobals()
  adapter = await navigator.gpu.requestAdapter()
  assert.ok(adapter, 'an adapter is available')
  device = await adapter.requestDevice()
  device.addEventListener('uncapturederror', (event) => uncaptured.push(event.error))
})

after(() => {
  device?.destroy()
})

const triangleShader = `
@group(0) @binding(0) var<uniform> tint: vec4f;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  var p = array<vec2f, 3>(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
  return vec4f(p[i], 0, 1);
}
@fragment fn fs() -> @location(0) vec4f { return tint; }`

function fullscreenPipeline(format = 'rgba8unorm') {
  const module = device.createShaderModule({ code: triangleShader })
  return device.createRenderPipeline({
    layout: 'auto',
    vertex: { module, entryPoint: 'vs' },
    fragment: { module, entryPoint: 'fs', targets: [{ format }] },
  })
}

function tintGroup(pipeline, rgba) {
  const buffer = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
  device.queue.writeBuffer(buffer, 0, new Float32Array(rgba))
  return device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer } }] })
}

test('installs only absent globals and reports features and limits truthfully', () => {
  const again = webgpu.installWebGPUGlobals()
  assert.deepEqual(again.installed, [])
  assert.equal(typeof GPUBufferUsage.MAP_READ, 'number')
  assert.equal(GPUShaderStage.COMPUTE, 4)
  assert.ok(device.features.has('core-features-and-limits'))
  // naga does not accept `enable subgroups;`, so the feature must not be offered.
  assert.equal(adapter.features.has('subgroups'), false)
  assert.equal(device.limits.maxBindGroups, 4, 'device limits are the WebGPU defaults unless requested')
  assert.ok(adapter.limits.maxBindGroups >= 4)
  assert.equal(navigator.gpu.getPreferredCanvasFormat(), 'rgba8unorm')
})

test('renders to a headless canvas and reads RGBA and PNG back', async () => {
  const canvas = new webgpu.HeadlessCanvas(16, 8)
  const context = canvas.getContext('webgpu')
  context.configure({ device, format: 'rgba8unorm' })
  const pipeline = fullscreenPipeline()
  const encoder = device.createCommandEncoder()
  const pass = encoder.beginRenderPass({
    colorAttachments: [{ view: context.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
  })
  pass.setPipeline(pipeline)
  pass.setBindGroup(0, tintGroup(pipeline, [1, 0.5, 0.25, 1]))
  pass.draw(3)
  pass.end()
  device.queue.submit([encoder.finish()])
  const frame = await canvas.readPixels()
  assert.equal(frame.width, 16)
  assert.equal(frame.height, 8)
  assert.deepEqual([...frame.data.slice(0, 4)], [255, 128, 64, 255])
  const png = await canvas.toPNG()
  assert.deepEqual([...png.subarray(1, 4)], [...Buffer.from('PNG')])
})

test('maps buffers with WebGPU state semantics', async () => {
  const source = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_SRC, mappedAtCreation: true })
  assert.equal(source.mapState, 'mapped')
  const range = source.getMappedRange()
  new Uint32Array(range).set([1, 2, 3, 4])
  source.unmap()
  assert.equal(range.byteLength, 0, 'unmap() detaches the mapped ArrayBuffer')
  const destination = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ })
  const encoder = device.createCommandEncoder()
  encoder.copyBufferToBuffer(source, 0, destination, 0, 16)
  device.queue.submit([encoder.finish()])
  const pending = destination.mapAsync(GPUMapMode.READ)
  assert.equal(destination.mapState, 'pending')
  await assert.rejects(destination.mapAsync(GPUMapMode.READ), { name: 'OperationError' })
  await pending
  assert.equal(destination.mapState, 'mapped')
  assert.deepEqual([...new Uint32Array(destination.getMappedRange())], [1, 2, 3, 4])
  assert.throws(() => destination.getMappedRange(0, 8), { name: 'OperationError' }, 'overlapping ranges are rejected')
  destination.unmap()
  assert.equal(destination.mapState, 'unmapped')
  const aborted = destination.mapAsync(GPUMapMode.READ)
  destination.unmap()
  await assert.rejects(aborted, { name: 'AbortError' })
  assert.throws(() => device.createBuffer({ size: 6, usage: GPUBufferUsage.COPY_DST, mappedAtCreation: true }), RangeError)
})

test('routes errors through error scopes and uncapturederror', async () => {
  device.pushErrorScope('out-of-memory')
  device.pushErrorScope('validation')
  device.createTexture({ size: [4, 4], format: 'rgba8unorm', usage: 0 })
  const validation = await device.popErrorScope()
  assert.ok(validation instanceof webgpu.GPUValidationError)
  assert.match(validation.message, /usage/i)
  assert.equal(await device.popErrorScope(), null)
  await assert.rejects(device.popErrorScope(), { name: 'OperationError' })

  const before = uncaptured.length
  device.createSampler({ maxAnisotropy: 0 })
  device.createShaderModule({ code: 'this is not wgsl' })
  await new Promise((resolve) => setTimeout(resolve, 20))
  assert.ok(uncaptured.length > before, 'unscoped errors reach uncapturederror')
  assert.ok(uncaptured.at(-1) instanceof webgpu.GPUError)
})

test('accepts the three r187 texture fields: textureBindingViewDimension and identity swizzles', async () => {
  const texture = device.createTexture({
    size: [4, 4],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING,
    textureBindingViewDimension: '2d',
  })
  assert.equal(texture.textureBindingViewDimension, '2d')
  device.pushErrorScope('validation')
  texture.createView({ swizzle: 'rgba', usage: 0 })
  assert.equal(await device.popErrorScope(), null, 'the identity swizzle needs no feature')
  device.pushErrorScope('validation')
  texture.createView({ swizzle: 'bgra' })
  const error = await device.popErrorScope()
  assert.match(error?.message ?? '', /texture-component-swizzle/)
  texture.destroy()
})

test('rejects bad async pipelines with GPUPipelineError and reports compilation messages', async () => {
  const module = device.createShaderModule({ code: '@fragment fn fs() -> @location(0) vec4f { return missing; }' })
  const info = await module.getCompilationInfo()
  assert.ok(info.messages.some((message) => message.type === 'error'))
  await assert.rejects(
    device.createRenderPipelineAsync({ layout: 'auto', vertex: { module, entryPoint: 'vs' } }),
    (error) => error instanceof webgpu.GPUPipelineError && error.reason === 'validation',
  )
  const ok = await device.createComputePipelineAsync({
    layout: 'auto',
    compute: { module: device.createShaderModule({ code: '@compute @workgroup_size(1) fn main() {}' }), entryPoint: 'main' },
  })
  assert.ok(ok instanceof webgpu.GPUComputePipeline)
})

test('runs compute passes and reads storage buffers back', async () => {
  const module = device.createShaderModule({
    code: `@group(0) @binding(0) var<storage, read_write> data: array<u32>;
      @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) { data[id.x] = id.x * id.x; }`,
  })
  const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module } })
  const storage = device.createBuffer({ size: 256 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC })
  const readback = device.createBuffer({ size: 256 * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ })
  const encoder = device.createCommandEncoder()
  const pass = encoder.beginComputePass()
  pass.setPipeline(pipeline)
  pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: storage } }] }))
  pass.dispatchWorkgroups(4)
  pass.end()
  encoder.copyBufferToBuffer(storage, readback)
  device.queue.submit([encoder.finish()])
  await device.queue.onSubmittedWorkDone()
  await readback.mapAsync(GPUMapMode.READ)
  const values = new Uint32Array(readback.getMappedRange())
  assert.equal(values[17], 289)
  assert.equal(values[255], 255 * 255)
  readback.unmap()
})

test('executes render bundles and reports encoder misuse as validation errors', async () => {
  const canvas = new webgpu.HeadlessCanvas(4, 4)
  const context = canvas.getContext('webgpu')
  context.configure({ device, format: 'rgba8unorm' })
  const pipeline = fullscreenPipeline()
  const bundleEncoder = device.createRenderBundleEncoder({ colorFormats: ['rgba8unorm'] })
  bundleEncoder.setPipeline(pipeline)
  bundleEncoder.setBindGroup(0, tintGroup(pipeline, [0, 1, 0, 1]))
  bundleEncoder.draw(3)
  const bundle = bundleEncoder.finish()
  const encoder = device.createCommandEncoder()
  const pass = encoder.beginRenderPass({ colorAttachments: [{ view: context.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store' }] })
  pass.executeBundles([bundle])
  pass.end()
  device.queue.submit([encoder.finish()])
  assert.deepEqual([...context.readPixelsSync().data.slice(0, 4)], [0, 255, 0, 255])

  device.pushErrorScope('validation')
  const misuse = device.createCommandEncoder()
  misuse.beginComputePass()
  device.queue.submit([misuse.finish()])
  const error = await device.popErrorScope()
  assert.ok(error instanceof webgpu.GPUValidationError, 'finish() with an open pass is a validation error')
})

test('copies external images: flipY, premultiplication and float formats', async () => {
  const pixels = new Uint8Array([255, 0, 0, 128, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 0])
  const bitmap = await createImageBitmap({ data: pixels, width: 2, height: 2 })
  assert.ok(bitmap instanceof ImageBitmap)
  for (const format of ['rgba8unorm', 'rgba16float']) {
    const texture = device.createTexture({
      size: [2, 2],
      format,
      usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT,
    })
    device.queue.copyExternalImageToTexture({ source: bitmap, flipY: true }, { texture, premultipliedAlpha: true }, [2, 2])
    const bytesPerPixel = format === 'rgba8unorm' ? 4 : 8
    const readback = device.createBuffer({ size: 256 * 2, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ })
    const encoder = device.createCommandEncoder()
    encoder.copyTextureToBuffer({ texture }, { buffer: readback, bytesPerRow: 256 }, [2, 2])
    device.queue.submit([encoder.finish()])
    await readback.mapAsync(GPUMapMode.READ)
    const row0 = new Uint8Array(readback.getMappedRange(0, 256)).slice(0, 2 * bytesPerPixel)
    readback.unmap()
    if (format === 'rgba8unorm') {
      // flipY puts the source's bottom row (blue, transparent white) first; white is premultiplied to 0.
      assert.deepEqual([...row0], [0, 0, 255, 255, 0, 0, 0, 0])
    } else {
      const halves = new Uint16Array(row0.buffer, row0.byteOffset, 8)
      assert.equal(halves[2], 0x3c00, 'blue 1.0 as half float')
      assert.equal(halves[7], 0, 'transparent alpha')
    }
  }
  const png = readFileSync(new URL('./fixtures/gltf-sample-assets/BoxTextured/glTF/CesiumLogoFlat.png', import.meta.url))
  const decoded = await createImageBitmap(new Blob([png]))
  assert.ok(decoded.width > 0 && decoded.height > 0)
  assert.throws(() => device.queue.copyExternalImageToTexture({ source: {} }, { texture: null }, [1, 1]), TypeError)
})

test('captures canvas frames into NV12 and I420 media pools without readback', async () => {
  const canvas = new webgpu.HeadlessCanvas(16, 16)
  const context = canvas.getContext('webgpu')
  context.configure({ device, format: 'rgba8unorm' })
  const pipeline = fullscreenPipeline()
  const encoder = device.createCommandEncoder()
  const pass = encoder.beginRenderPass({ colorAttachments: [{ view: context.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store' }] })
  pass.setPipeline(pipeline)
  pass.setBindGroup(0, tintGroup(pipeline, [1, 1, 1, 1]))
  pass.draw(3)
  pass.end()
  device.queue.submit([encoder.finish()])

  const packed = canvas.createFramePool({ format: 'nv12-packed', capacity: 1 })
  const frame = await packed.captureNv12(canvas)
  assert.equal(frame.format, 'NV12')
  assert.equal(frame.data.length, 16 * 16 * 1.5)
  assert.equal(frame.data[0], 235, 'white is limited-range luma 235')
  assert.equal(frame.data[16 * 16], 128, 'neutral chroma')

  const planes = canvas.createFramePool({ format: 'nv12-planes', capacity: 1, overflow: 'drop-newest' })
  const lease = await planes.capture(canvas)
  assert.deepEqual(lease.planes.map((plane) => plane.format), ['r8unorm-y', 'rg8unorm-uv'])
  assert.equal(await planes.capture(canvas), null, 'a full pool drops the newest frame')
  lease.release()
  const i420 = await canvas.createFramePool({ format: 'i420-planes', capacity: 1 }).captureI420(canvas)
  assert.equal(i420.format, 'I420')
  await assert.rejects(canvas.createFramePool({ format: 'nv12-packed', capacity: 1, width: 8, height: 8 }).captureNv12(canvas), /16x16/)
})

test('resolves device.lost on destroy()', async () => {
  const other = await (await navigator.gpu.requestAdapter()).requestDevice()
  other.destroy()
  const info = await other.lost
  assert.equal(info.reason, 'destroyed')
})

test('prepares textures loaded by the Node loaders for WebGPURenderer', async () => {
  const { loadGltfFromFile } = require('../dist/index.js')
  const gltf = await loadGltfFromFile(new URL('./fixtures/gltf-sample-assets/BoxTextured/glTF/BoxTextured.gltf', import.meta.url).href)
  let texture
  gltf.scene.traverse((object) => { texture ??= object.material?.map })
  assert.ok(Buffer.isBuffer(texture.image), 'the loader keeps encoded bytes for the scene renderer')
  assert.equal(webgpu.prepareTextureImages(gltf.scene), 1)
  assert.ok(texture.image instanceof webgpu.ImageBitmap)
  assert.ok(texture.image.width > 1 && texture.image.height > 1)
  assert.equal(webgpu.prepareTextureImages(gltf.scene), 0, 'already decoded textures are left alone')
})

test('destroy() immediately releases buffers, textures, devices and child resources', async () => {
  const baseline = native.webgpuLiveObjectCount()
  const otherAdapter = await navigator.gpu.requestAdapter()
  const other = await otherAdapter.requestDevice()
  assert.equal(native.webgpuLiveObjectCount(), baseline + 1, 'consumed adapter is released when requestDevice() succeeds')

  const buf = other.createBuffer({ size: 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
  const tex = other.createTexture({ size: [16, 16], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT })
  const view = tex.createView()
  const sampler = other.createSampler()
  const bgl = other.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: {} },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: {} },
    ],
  })
  const beforeBindGroup = native.webgpuLiveObjectCount()
  const bg = other.createBindGroup({
    layout: bgl,
    entries: [
      { binding: 0, resource: tex },
      { binding: 1, resource: sampler },
    ],
  })
  assert.equal(
    native.webgpuLiveObjectCount(),
    beforeBindGroup + 1,
    'binding a GPUTexture directly does not leak a temporary GPUTextureView',
  )
  const module = other.createShaderModule({ code: triangleShader })
  const pipeline = other.createRenderPipeline({
    layout: 'auto',
    vertex: { module, entryPoint: 'vs' },
    fragment: { module, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
  })
  const querySet = other.createQuerySet({ type: 'occlusion', count: 1 })

  // Explicit buffer/texture/querySet destroy removes them immediately.
  const beforeExplicitDestroy = native.webgpuLiveObjectCount()
  const tempBuf = other.createBuffer({ size: 64, usage: GPUBufferUsage.COPY_DST })
  const tempTex = other.createTexture({ size: [4, 4], format: 'rgba8unorm', usage: GPUTextureUsage.COPY_DST })
  assert.equal(native.webgpuLiveObjectCount(), beforeExplicitDestroy + 2)
  tempBuf.destroy()
  tempTex.destroy()
  assert.equal(native.webgpuLiveObjectCount(), beforeExplicitDestroy)

  // Command buffers are removed from the registry on submit().
  const beforeSubmits = native.webgpuLiveObjectCount()
  for (let i = 0; i < 64; i++) {
    const enc = other.createCommandEncoder()
    other.queue.submit([enc.finish()])
  }
  assert.equal(native.webgpuLiveObjectCount(), beforeSubmits, 'submitted command buffers do not accumulate')

  // Create a frame pool on the device, capture a frame, close the pool, and destroy the device.
  const canvas = new webgpu.HeadlessCanvas(16, 16)
  const ctx = canvas.getContext('webgpu')
  ctx.configure({ device: other, format: 'rgba8unorm' })
  const enc = other.createCommandEncoder()
  const pass = enc.beginRenderPass({
    colorAttachments: [{ view: ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store' }],
  })
  pass.setPipeline(pipeline)
  pass.setBindGroup(0, other.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: buf } }],
  }))
  pass.draw(3)
  pass.end()
  other.queue.submit([enc.finish()])
  const pool = canvas.createFramePool({ format: 'nv12-packed', capacity: 1 })
  const nv12 = await pool.captureNv12(canvas)
  assert.equal(nv12.format, 'NV12')
  pool.close()
  await assert.rejects(() => pool.captureNv12(canvas), /pool is closed/)
  ctx.unconfigure()

  other.destroy()
  assert.equal(native.webgpuLiveObjectCount(), baseline, 'device.destroy() removes the device and all child resources')

  // Destroying child resources after device.destroy() must remain idempotent and never throw.
  buf.destroy()
  tex.destroy()
  querySet.destroy()
  other.destroy()
  assert.ok(view && bg)
  assert.equal((await other.lost).reason, 'destroyed')
})

test('repeated WebGPU session cycles keep native object count flat and GC collects abandoned devices', async () => {
  const pkgRoot = fileURLToPath(new URL('..', import.meta.url))
  const script = `
    const webgpu = require('./dist/webgpu/index.js')
    const native = require('./native.js')
    webgpu.installWebGPUGlobals()
    async function main() {
      const start = native.webgpuLiveObjectCount()
      for (let i = 0; i < 6; i++) {
        const adapter = await navigator.gpu.requestAdapter()
        const dev = await adapter.requestDevice()
        const canvas = new webgpu.HeadlessCanvas(32, 32)
        const ctx = canvas.getContext('webgpu')
        ctx.configure({ device: dev, format: 'rgba8unorm' })
        const enc = dev.createCommandEncoder()
        const pass = enc.beginRenderPass({
          colorAttachments: [{ view: ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store' }],
        })
        pass.end()
        dev.queue.submit([enc.finish()])
        const pool = canvas.createFramePool({ format: 'nv12-packed', capacity: 1 })
        await pool.captureNv12(canvas)
        pool.close()
        ctx.unconfigure()
        dev.destroy()
        if (native.webgpuLiveObjectCount() !== start) {
          throw new Error('leak after cycle ' + i + ': ' + native.webgpuLiveObjectCount())
        }
      }
      // Abandoned unconsumed adapter + un-destroyed device must still be reclaimed on GC.
      async function allocateAbandoned() {
        await navigator.gpu.requestAdapter()
        const adapter = await navigator.gpu.requestAdapter()
        const abandoned = await adapter.requestDevice()
        abandoned.createBuffer({ size: 128, usage: GPUBufferUsage.COPY_DST })
      }
      await allocateAbandoned()
      for (let i = 0; i < 6; i++) {
        global.gc()
        await new Promise((r) => setTimeout(r, 10))
      }
      const end = native.webgpuLiveObjectCount()
      if (end !== 0) {
        throw new Error('expected 0 live objects after GC, got ' + end)
      }
    }
    main().catch((err) => { console.error(err); process.exit(1) })
  `
  await execFileAsync(process.execPath, ['--expose-gc', '-e', script], { cwd: pkgRoot })
})
