// A canvas-like object for Node.js whose getContext('webgpu') returns a headless
// GPUCanvasContext. Frames are device textures; they can be read back as RGBA/PNG
// or handed to the GPU media frame pool.

import { ID } from './base'
import { GPUTextureUsage, call, domException } from './errors'
import { CANVAS_PIXELS } from './images'
import type { ExternalPixels } from './images'
import { N } from './native'
import type { GPUDevice } from './device'
import type { GPUTexture } from './resources'
import type { GpuFramePoolOptions } from '../gpu-output'
import { createFramePool } from './frame-pool'
import type { WebGPUFramePool } from './frame-pool'

const CANVAS_FORMATS = new Set(['bgra8unorm', 'rgba8unorm', 'rgba16float'])
const RING_SIZE = 3

export interface GPUCanvasConfiguration {
  device: GPUDevice
  format: string
  usage?: number
  viewFormats?: Iterable<string>
  colorSpace?: 'srgb' | 'display-p3'
  toneMapping?: { mode?: 'standard' | 'extended' }
  alphaMode?: 'opaque' | 'premultiplied'
}

export interface HeadlessFrame {
  width: number
  height: number
  data: Uint8Array
}

export class GPUCanvasContext {
  readonly canvas: HeadlessCanvas
  /** @internal */
  private config: Required<Omit<GPUCanvasConfiguration, 'viewFormats' | 'toneMapping'>> & {
    viewFormats: string[]
    toneMapping: { mode: 'standard' | 'extended' }
  } | null = null
  /** @internal */
  private ring: GPUTexture[] = []
  /** @internal */
  private ringIndex = 0
  /** @internal */
  private current: GPUTexture | null = null
  /** @internal */
  private last: GPUTexture | null = null

  /** @internal */
  constructor(canvas: HeadlessCanvas) {
    this.canvas = canvas
  }

  configure(configuration: GPUCanvasConfiguration): void {
    if (!configuration?.device) throw new TypeError('GPUCanvasContext.configure() requires a device')
    if (!CANVAS_FORMATS.has(configuration.format)) {
      throw new TypeError(`GPUCanvasContext.configure(): unsupported canvas format ${configuration.format}`)
    }
    this.config = {
      device: configuration.device,
      format: configuration.format,
      usage: configuration.usage ?? GPUTextureUsage.RENDER_ATTACHMENT,
      viewFormats: configuration.viewFormats ? [...configuration.viewFormats] : [],
      colorSpace: configuration.colorSpace ?? 'srgb',
      toneMapping: { mode: configuration.toneMapping?.mode ?? 'standard' },
      alphaMode: configuration.alphaMode ?? 'opaque',
    }
    this.dropTextures()
  }

  unconfigure(): void {
    this.config = null
    this.dropTextures()
  }

  getConfiguration(): GPUCanvasConfiguration | null {
    return this.config ? { ...this.config, viewFormats: [...this.config.viewFormats] } : null
  }

  getCurrentTexture(): GPUTexture {
    const config = this.config
    if (!config) throw domException('GPUCanvasContext is not configured', 'InvalidStateError')
    const { width, height } = this.canvas
    if (this.current && this.current.width === width && this.current.height === height) return this.current
    // A swap chain of three: wait for the GPU when the CPU is more than two frames ahead.
    call(() => N.webgpuDeviceThrottle(config.device[ID], RING_SIZE - 1))
    let texture = this.ring[this.ringIndex]
    if (!texture || texture.width !== width || texture.height !== height) {
      texture?.destroy()
      texture = config.device.createTexture({
        label: 'GPUCanvasContext frame',
        size: { width: Math.max(1, width), height: Math.max(1, height) },
        format: config.format,
        usage: config.usage | GPUTextureUsage.COPY_SRC | GPUTextureUsage.RENDER_ATTACHMENT,
        viewFormats: config.viewFormats,
      })
      this.ring[this.ringIndex] = texture
    }
    this.ringIndex = (this.ringIndex + 1) % RING_SIZE
    this.current = texture
    this.last = texture
    // The frame is "presented" at the end of the current task, as in a browser.
    setImmediate(() => {
      if (this.current === texture) this.current = null
    }).unref?.()
    return texture
  }

  /** @internal The most recent frame (current or presented), if any. */
  frameTexture(): GPUTexture {
    const texture = this.current ?? this.last
    if (!texture) throw domException('The canvas has no frame yet', 'InvalidStateError')
    return texture
  }

  /** Reads the latest frame back as RGBA8 (alpha forced to 255 for alphaMode 'opaque'). */
  async readPixels(): Promise<HeadlessFrame> {
    const texture = this.frameTexture()
    const data = await call(() => N.webgpuTextureReadRgba(texture[ID], this.config?.alphaMode !== 'premultiplied'))
    return { width: texture.width, height: texture.height, data: new Uint8Array(data.buffer, data.byteOffset, data.byteLength) }
  }

  /** Blocking variant of readPixels(). */
  readPixelsSync(): HeadlessFrame {
    const texture = this.frameTexture()
    const data = call(() => N.webgpuTextureReadRgbaSync(texture[ID], this.config?.alphaMode !== 'premultiplied'))
    return { width: texture.width, height: texture.height, data: new Uint8Array(data.buffer, data.byteOffset, data.byteLength) }
  }

  /** @internal */
  get device(): GPUDevice | null {
    return this.config?.device ?? null
  }

  private dropTextures(): void {
    for (const texture of this.ring) texture?.destroy()
    this.ring = []
    this.ringIndex = 0
    this.current = null
    this.last = null
  }
}

/** The part of CSSStyleDeclaration that page code sets on a canvas. */
export class HeadlessStyle {
  [property: string]: unknown

  setProperty(name: string, value: string | null): void {
    if (value === null || value === '') this.removeProperty(name)
    else this[name] = String(value)
  }

  getPropertyValue(name: string): string {
    const value = this[name]
    return typeof value === 'string' ? value : ''
  }

  removeProperty(name: string): string {
    const previous = this.getPropertyValue(name)
    delete this[name]
    return previous
  }
}

export class HeadlessCanvas extends EventTarget {
  /** @internal */
  private widthValue: number
  /** @internal */
  private heightValue: number
  /** @internal */
  private context: GPUCanvasContext | null = null
  style: HeadlessStyle = new HeadlessStyle()
  readonly dataset: Record<string, string> = {}

  constructor(width = 300, height = 150) {
    super()
    this.widthValue = Math.max(0, Math.floor(width))
    this.heightValue = Math.max(0, Math.floor(height))
  }

  get width(): number {
    return this.widthValue
  }

  set width(value: number) {
    this.widthValue = Math.max(0, Math.floor(Number(value) || 0))
  }

  get height(): number {
    return this.heightValue
  }

  set height(value: number) {
    this.heightValue = Math.max(0, Math.floor(Number(value) || 0))
  }

  get clientWidth(): number {
    return this.widthValue
  }

  get clientHeight(): number {
    return this.heightValue
  }

  getContext(type: string): GPUCanvasContext | null {
    if (type !== 'webgpu') return null
    this.context ??= new GPUCanvasContext(this)
    return this.context
  }

  getBoundingClientRect(): { x: number; y: number; top: number; left: number; right: number; bottom: number; width: number; height: number } {
    return { x: 0, y: 0, top: 0, left: 0, right: this.widthValue, bottom: this.heightValue, width: this.widthValue, height: this.heightValue }
  }

  setAttribute(): void {}
  removeAttribute(): void {}
  getAttribute(): null {
    return null
  }
  getRootNode(): this {
    return this
  }
  setPointerCapture(): void {}
  hasPointerCapture(): boolean {
    return false
  }
  releasePointerCapture(): void {}
  focus(): void {}

  /** Reads the latest WebGPU frame as RGBA8. */
  readPixels(): Promise<HeadlessFrame> {
    return this.requireContext().readPixels()
  }

  /** Blocking variant of readPixels(). */
  readPixelsSync(): HeadlessFrame {
    return this.requireContext().readPixelsSync()
  }

  /** Encodes the latest WebGPU frame as PNG. */
  async toPNG(): Promise<Buffer> {
    const frame = await this.readPixels()
    return N.encodePng(Buffer.from(frame.data.buffer, frame.data.byteOffset, frame.data.byteLength), frame.width, frame.height)
  }

  /** Blocking variant of toPNG(). */
  toPNGSync(): Buffer {
    const frame = this.readPixelsSync()
    return N.encodePng(Buffer.from(frame.data.buffer, frame.data.byteOffset, frame.data.byteLength), frame.width, frame.height)
  }

  /**
   * A GPU media frame pool on the configured device, sized to this canvas. Use
   * `pool.capture(canvas)` / `captureNv12(canvas)` after each rendered frame.
   */
  createFramePool(options: Omit<GpuFramePoolOptions, 'width' | 'height'> & { width?: number; height?: number } = {}): WebGPUFramePool {
    const device = this.requireContext().device
    if (!device) throw domException('the canvas context is not configured', 'InvalidStateError')
    return createFramePool(device, { width: this.widthValue, height: this.heightValue, ...options })
  }

  /** @internal */
  [CANVAS_PIXELS](): ExternalPixels {
    const frame = this.readPixelsSync()
    return { data: frame.data, width: frame.width, height: frame.height, premultiplied: this.context?.getConfiguration()?.alphaMode === 'premultiplied' }
  }

  /** @internal */
  requireContext(): GPUCanvasContext {
    if (!this.context) throw domException('getContext("webgpu") was not called on this canvas', 'InvalidStateError')
    return this.context
  }
}
