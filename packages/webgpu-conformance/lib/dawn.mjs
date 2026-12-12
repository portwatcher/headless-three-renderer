// The oracle: three's WebGPURenderer on Dawn (npm `webgpu`, a dev dependency), with
// a JavaScript headless canvas. dawn.node has no DOM image sources, so
// copyExternalImageToTexture is lowered to writeTexture here, as in our native path.
import { decodeImage } from '@headless-three/renderer/native.js'
import { SurfaceRecorder } from './recorder.mjs'

export const name = 'dawn'
export let recorder = null

class OracleImageBitmap {
  constructor(width, height, data) {
    this.width = width
    this.height = height
    this.data = data
  }
  close() {}
}

function flipRows(data, width, height) {
  const row = width * 4
  const out = new Uint8Array(data.length)
  for (let y = 0; y < height; y++) out.set(data.subarray(y * row, (y + 1) * row), (height - 1 - y) * row)
  return out
}

async function oracleCreateImageBitmap(source, options = {}) {
  let bytes
  if (source && typeof source.arrayBuffer === 'function') bytes = Buffer.from(await source.arrayBuffer())
  else if (ArrayBuffer.isView(source)) bytes = Buffer.from(source.buffer, source.byteOffset, source.byteLength)
  else bytes = Buffer.from(source)
  const decoded = decodeImage(bytes)
  let data = new Uint8Array(decoded.data.buffer, decoded.data.byteOffset, decoded.data.byteLength)
  if (options.imageOrientation === 'flipY') data = flipRows(data, decoded.width, decoded.height)
  return new OracleImageBitmap(decoded.width, decoded.height, data)
}

class OracleContext {
  constructor(canvas) {
    this.canvas = canvas
    this.config = null
    this.texture = null
  }
  configure(config) {
    this.config = { ...config }
    this.texture = null
  }
  unconfigure() {
    this.config = null
  }
  getConfiguration() {
    return this.config
  }
  getCurrentTexture() {
    const { device, format, usage } = this.config
    const { width, height } = this.canvas
    if (!this.texture || this.texture.width !== width || this.texture.height !== height) {
      this.texture = device.createTexture({ size: { width, height }, format, usage: usage | GPUTextureUsage.COPY_SRC })
    }
    return this.texture
  }
}

class OracleCanvas {
  constructor(width, height) {
    this.width = width
    this.height = height
    this.style = {}
    this.context = new OracleContext(this)
  }
  getContext(kind) {
    return kind === 'webgpu' ? this.context : null
  }
  addEventListener() {}
  removeEventListener() {}
  setAttribute() {}
}

// Dawn's prebuilt binaries (npm `webgpu` 0.6.2) need macOS 26.0+, or glibc 2.34+
// and GCC 12's libstdc++ on Linux x64/arm64, or Windows x64/arm64.
async function loadDawn() {
  try {
    return await import('webgpu')
  } catch (error) {
    throw new Error(
      `The Dawn oracle (npm \`webgpu\`) cannot load on ${process.platform}-${process.arch}: ${error.message}. ` +
        'Its prebuilt binaries need macOS 26.0 or later, Linux with glibc 2.34 or later, or Windows. ' +
        'Render the references on such a host.',
      { cause: error },
    )
  }
}

export async function install({ record = false } = {}) {
  const { create, globals } = await loadDawn()
  Object.assign(globalThis, globals)
  recorder = record ? new SurfaceRecorder() : null
  const gpu = create([])
  const wrap = (value) => (recorder ? recorder.wrap(value) : value)
  const hooks = {
    'GPUQueue.copyExternalImageToTexture': (queue, [source, destination, size]) => {
      const image = source.source
      let data = image.data
      if (source.flipY) data = flipRows(data, image.width, image.height)
      if (destination.premultipliedAlpha) {
        data = new Uint8Array(data)
        for (let i = 0; i < data.length; i += 4) {
          const a = data[i + 3] / 255
          data[i] = Math.round(data[i] * a)
          data[i + 1] = Math.round(data[i + 1] * a)
          data[i + 2] = Math.round(data[i + 2] * a)
        }
      }
      queue.writeTexture(
        { texture: destination.texture, mipLevel: destination.mipLevel ?? 0, origin: destination.origin },
        data,
        { bytesPerRow: image.width * 4, rowsPerImage: image.height },
        { width: size.width ?? size[0], height: size.height ?? size[1], depthOrArrayLayers: 1 },
      )
      return null
    },
  }
  if (recorder) Object.assign(recorder.hooks, hooks)
  const navigatorGpu = {
    async requestAdapter(options) {
      if (recorder) {
        recorder.bump(recorder.calls, 'GPU.requestAdapter')
        recorder.walk('GPU.requestAdapter#0', options)
      }
      const adapter = await gpu.requestAdapter(options)
      if (!recorder) patchAdapter(adapter, hooks)
      return wrap(adapter)
    },
    getPreferredCanvasFormat() {
      recorder?.bump(recorder.calls, 'GPU.getPreferredCanvasFormat')
      return 'rgba8unorm'
    },
    get wgslLanguageFeatures() {
      return gpu.wgslLanguageFeatures
    },
  }
  Object.defineProperty(globalThis, 'navigator', { value: { gpu: navigatorGpu, userAgent: 'Node.js oracle' }, configurable: true, writable: true })
  globalThis.self = globalThis
  globalThis.createImageBitmap = oracleCreateImageBitmap
  globalThis.ImageBitmap = OracleImageBitmap
  globalThis.VideoFrame ??= class VideoFrame {}
  globalThis.ProgressEvent ??= class ProgressEvent extends Event {
    constructor(type, init = {}) {
      super(type)
      Object.assign(this, { lengthComputable: false, loaded: 0, total: 0, ...init })
    }
  }
  globalThis.requestAnimationFrame ??= (callback) => setTimeout(() => callback(performance.now()), 16).unref()
  globalThis.cancelAnimationFrame ??= (handle) => clearTimeout(handle)
}

// Without the recorder, lower copyExternalImageToTexture on the device's queue.
function patchAdapter(adapter, hooks) {
  const requestDevice = adapter.requestDevice.bind(adapter)
  adapter.requestDevice = async (descriptor) => {
    const device = await requestDevice(descriptor)
    const queue = device.queue
    queue.copyExternalImageToTexture = (...args) => hooks['GPUQueue.copyExternalImageToTexture'](queue, args)
    return device
  }
}

export function createCanvas(width, height) {
  return new OracleCanvas(width, height)
}

export async function readFrame(canvas) {
  const { device, format } = canvas.context.config
  const texture = canvas.context.texture
  const { width, height } = texture
  const bytesPerRow = Math.ceil((width * 4) / 256) * 256
  const buffer = device.createBuffer({ size: bytesPerRow * height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ })
  const encoder = device.createCommandEncoder()
  encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow }, { width, height })
  device.queue.submit([encoder.finish()])
  await buffer.mapAsync(GPUMapMode.READ)
  const mapped = new Uint8Array(buffer.getMappedRange())
  const data = new Uint8Array(width * height * 4)
  for (let y = 0; y < height; y++) data.set(mapped.subarray(y * bytesPerRow, y * bytesPerRow + width * 4), y * width * 4)
  buffer.unmap()
  buffer.destroy()
  if (format === 'bgra8unorm') for (let i = 0; i < data.length; i += 4) [data[i], data[i + 2]] = [data[i + 2], data[i]]
  // alphaMode 'opaque': the canvas is composited as opaque.
  if (canvas.context.config.alphaMode !== 'premultiplied') for (let i = 3; i < data.length; i += 4) data[i] = 255
  return { width, height, data }
}
