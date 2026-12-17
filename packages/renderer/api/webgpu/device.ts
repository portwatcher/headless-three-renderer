// GPUDevice and GPUQueue.

import { GPUObjectBase, ID, bytesOf, extent3d, flushReleased, idOf, origin2d, origin3d, trackObject, untrackObject } from './base'
import type { Extent3D } from './base'
import { GPUCommandBuffer, GPUCommandEncoder, textureInfo } from './encoder'
import {
  GPUDeviceLostInfo,
  GPUPipelineError,
  GPUUncapturedErrorEvent,
  call,
  domException,
  makeError,
} from './errors'
import type { GPUError, GPUErrorKind } from './errors'
import { externalImagePixels } from './images'
import { N } from './native'
import {
  GPUBindGroup,
  GPUBindGroupLayout,
  GPUBuffer,
  GPUComputePipeline,
  GPUPipelineLayout,
  GPUQuerySet,
  GPURenderPipeline,
  GPUSampler,
  GPUShaderModule,
  GPUTexture,
} from './resources'
import { GPURenderBundleEncoder } from './stream'

export class GPUSupportedFeatures extends Set<string> {}

export class GPUSupportedLimits {
  readonly [name: string]: number
  /** @internal */
  constructor(limits: Record<string, number>) {
    for (const [name, value] of Object.entries(limits)) {
      Object.defineProperty(this, name, { value, enumerable: true })
    }
  }
}

export class GPUAdapterInfo {
  readonly vendor: string
  readonly architecture: string
  readonly device: string
  readonly description: string
  readonly subgroupMinSize = 4
  readonly subgroupMaxSize = 128
  readonly isFallbackAdapter: boolean
  /** @internal */
  constructor(info: { vendor: string; architecture: string; device: string; description: string }, isFallbackAdapter: boolean) {
    this.vendor = info.vendor
    this.architecture = info.architecture
    this.device = info.device
    this.description = info.description
    this.isFallbackAdapter = isFallbackAdapter
  }
}

const MAX_LOGGED_ERRORS = 100

function stripGpuObjects(desc: any): any {
  // Shallow program-stage copy with the module replaced by its id.
  return desc && { module: idOf(desc.module, 'GPUShaderModule'), entryPoint: desc.entryPoint, constants: desc.constants }
}

export class GPUDevice extends EventTarget {
  label: string
  readonly features: GPUSupportedFeatures
  readonly limits: GPUSupportedLimits
  readonly adapterInfo: GPUAdapterInfo
  readonly queue: GPUQueue
  readonly lost: Promise<GPUDeviceLostInfo>
  /** @internal */
  readonly [ID]: number
  /** @internal */
  private resolveLost!: (info: GPUDeviceLostInfo) => void
  /** @internal */
  private lostState = false
  /** @internal */
  private destroyed = false
  /** @internal */
  private handler: ((event: Event) => void) | null = null
  /** @internal */
  private logged = 0

  /** @internal */
  constructor(id: number, features: string[], limits: Record<string, number>, adapterInfo: GPUAdapterInfo, label?: string) {
    super()
    this[ID] = id
    this.label = label ?? ''
    this.features = new GPUSupportedFeatures(features)
    this.limits = new GPUSupportedLimits(limits)
    this.adapterInfo = adapterInfo
    this.queue = new GPUQueue(this)
    this.lost = new Promise((resolve) => {
      this.resolveLost = resolve
    })
    trackObject(this, id)
  }

  /** @internal */
  get isLost(): boolean {
    return this.lostState
  }

  /** @internal Native device events (uncaptured errors and loss). */
  handleNativeEvent(payload: string): void {
    const event = JSON.parse(payload)
    if (event.type === 'lost') {
      this.markLost(event.reason === 'destroyed' ? 'destroyed' : 'unknown', event.message ?? '')
      return
    }
    const error = makeError(event.kind as GPUErrorKind, event.message)
    this.dispatchUncaptured(error)
  }

  /** @internal */
  reportValidationError(message: string): void {
    if (this.destroyed) return
    call(() => N.webgpuDeviceReportError(this[ID], 'validation', message))
  }

  private dispatchUncaptured(error: GPUError): void {
    const event = new GPUUncapturedErrorEvent('uncapturederror', { error })
    const listened = this.handler !== null || this.hasListeners
    this.dispatchEvent(event)
    if (!listened && this.logged < MAX_LOGGED_ERRORS) {
      this.logged++
      console.error(`[WebGPU] ${error.constructor.name}: ${error.message}`)
    }
  }

  /** @internal */
  private listenerCount = 0

  private get hasListeners(): boolean {
    return this.listenerCount > 0
  }

  addEventListener(type: string, listener: any, options?: any): void {
    if (type === 'uncapturederror' && listener) this.listenerCount++
    super.addEventListener(type, listener, options)
  }

  removeEventListener(type: string, listener: any, options?: any): void {
    if (type === 'uncapturederror' && listener && this.listenerCount > 0) this.listenerCount--
    super.removeEventListener(type, listener, options)
  }

  get onuncapturederror(): ((event: Event) => void) | null {
    return this.handler
  }

  set onuncapturederror(handler: ((event: Event) => void) | null) {
    if (this.handler) super.removeEventListener('uncapturederror', this.handler)
    this.handler = typeof handler === 'function' ? handler : null
    if (this.handler) super.addEventListener('uncapturederror', this.handler)
  }

  /** @internal */
  markLost(reason: 'unknown' | 'destroyed', message: string): void {
    if (this.lostState) return
    this.lostState = true
    this.resolveLost(new GPUDeviceLostInfo(reason, message))
  }

  destroy(): void {
    if (this.destroyed) return
    this.destroyed = true
    untrackObject(this)
    call(() => N.webgpuDeviceDestroy(this[ID]))
    this.markLost('destroyed', 'device.destroy() was called')
  }

  createBuffer(descriptor: { size: number; usage: number; mappedAtCreation?: boolean; label?: string }): GPUBuffer {
    if (descriptor.mappedAtCreation && descriptor.size % 4 !== 0) {
      throw new RangeError('createBuffer(): size must be a multiple of 4 when mappedAtCreation is true')
    }
    const id = call(() => N.webgpuCreateBuffer(this[ID], JSON.stringify(descriptor)))
    return new GPUBuffer(id, this, descriptor)
  }

  createTexture(descriptor: any): GPUTexture {
    const size = extent3d(descriptor.size)
    const desc = {
      label: descriptor.label,
      size,
      mipLevelCount: descriptor.mipLevelCount ?? 1,
      sampleCount: descriptor.sampleCount ?? 1,
      dimension: descriptor.dimension ?? '2d',
      format: descriptor.format,
      usage: descriptor.usage,
      viewFormats: descriptor.viewFormats ? [...descriptor.viewFormats] : [],
    }
    const id = call(() => N.webgpuCreateTexture(this[ID], JSON.stringify(desc)))
    return new GPUTexture(id, this, { ...desc, ...size, textureBindingViewDimension: descriptor.textureBindingViewDimension })
  }

  createSampler(descriptor: Record<string, unknown> = {}): GPUSampler {
    const id = call(() => N.webgpuCreateSampler(this[ID], JSON.stringify(descriptor)))
    return new GPUSampler(id, descriptor.label as string | undefined)
  }

  importExternalTexture(): never {
    throw new TypeError('importExternalTexture() is not supported: Node.js has no video sources')
  }

  createBindGroupLayout(descriptor: { entries: Iterable<unknown>; label?: string }): GPUBindGroupLayout {
    const desc = { label: descriptor.label, entries: [...descriptor.entries] }
    const id = call(() => N.webgpuCreateBindGroupLayout(this[ID], JSON.stringify(desc)))
    return new GPUBindGroupLayout(id, descriptor.label)
  }

  createPipelineLayout(descriptor: { bindGroupLayouts: Iterable<GPUBindGroupLayout | null>; label?: string }): GPUPipelineLayout {
    const desc = {
      label: descriptor.label,
      bindGroupLayouts: [...descriptor.bindGroupLayouts].map((layout) => (layout ? idOf(layout, 'GPUBindGroupLayout') : null)),
    }
    const id = call(() => N.webgpuCreatePipelineLayout(this[ID], JSON.stringify(desc)))
    return new GPUPipelineLayout(id, descriptor.label)
  }

  createBindGroup(descriptor: { layout: GPUBindGroupLayout; entries: Iterable<any>; label?: string }): GPUBindGroup {
    const entries = [...descriptor.entries].map((entry) => {
      const resource = entry.resource
      if (resource instanceof GPUSampler) return { binding: entry.binding, sampler: resource[ID] }
      if (resource instanceof GPUTexture) return { binding: entry.binding, texture: resource[ID] }
      if (resource instanceof GPUBuffer) return { binding: entry.binding, buffer: resource[ID] }
      if (resource && typeof resource === 'object' && 'buffer' in resource) {
        return { binding: entry.binding, buffer: idOf(resource.buffer, 'GPUBuffer'), offset: resource.offset ?? 0, size: resource.size }
      }
      return { binding: entry.binding, textureView: idOf(resource, 'GPUTextureView or GPUSampler') }
    })
    const desc = { label: descriptor.label, layout: idOf(descriptor.layout, 'GPUBindGroupLayout'), entries }
    const id = call(() => N.webgpuCreateBindGroup(this[ID], JSON.stringify(desc)))
    return new GPUBindGroup(id, descriptor.label)
  }

  createShaderModule(descriptor: { code: string; label?: string }): GPUShaderModule {
    const id = call(() => N.webgpuCreateShaderModule(this[ID], descriptor.label, String(descriptor.code)))
    return new GPUShaderModule(id, descriptor.label)
  }

  private renderPipelineJson(descriptor: any): string {
    const vertex = descriptor.vertex
    const fragment = descriptor.fragment
    return JSON.stringify({
      label: descriptor.label,
      layout: descriptor.layout === 'auto' ? null : idOf(descriptor.layout, 'GPUPipelineLayout'),
      vertex: { ...stripGpuObjects(vertex), buffers: vertex.buffers ? [...vertex.buffers] : [] },
      primitive: descriptor.primitive,
      depthStencil: descriptor.depthStencil,
      multisample: descriptor.multisample,
      fragment: fragment ? { ...stripGpuObjects(fragment), targets: [...fragment.targets] } : undefined,
    })
  }

  private computePipelineJson(descriptor: any): string {
    return JSON.stringify({
      label: descriptor.label,
      layout: descriptor.layout === 'auto' ? null : idOf(descriptor.layout, 'GPUPipelineLayout'),
      compute: stripGpuObjects(descriptor.compute),
    })
  }

  createRenderPipeline(descriptor: any): GPURenderPipeline {
    const result = JSON.parse(call(() => N.webgpuCreateRenderPipeline(this[ID], this.renderPipelineJson(descriptor), false)))
    return new GPURenderPipeline(result.id, descriptor.label)
  }

  createComputePipeline(descriptor: any): GPUComputePipeline {
    const result = JSON.parse(call(() => N.webgpuCreateComputePipeline(this[ID], this.computePipelineJson(descriptor), false)))
    return new GPUComputePipeline(result.id, descriptor.label)
  }

  createRenderPipelineAsync(descriptor: any): Promise<GPURenderPipeline> {
    try {
      const result = JSON.parse(call(() => N.webgpuCreateRenderPipeline(this[ID], this.renderPipelineJson(descriptor), true)))
      if (result.error) return Promise.reject(new GPUPipelineError(result.error.message, { reason: result.error.kind === 'internal' ? 'internal' : 'validation' }))
      return Promise.resolve(new GPURenderPipeline(result.id, descriptor.label))
    } catch (error) {
      return Promise.reject(error)
    }
  }

  createComputePipelineAsync(descriptor: any): Promise<GPUComputePipeline> {
    try {
      const result = JSON.parse(call(() => N.webgpuCreateComputePipeline(this[ID], this.computePipelineJson(descriptor), true)))
      if (result.error) return Promise.reject(new GPUPipelineError(result.error.message, { reason: result.error.kind === 'internal' ? 'internal' : 'validation' }))
      return Promise.resolve(new GPUComputePipeline(result.id, descriptor.label))
    } catch (error) {
      return Promise.reject(error)
    }
  }

  createCommandEncoder(descriptor: { label?: string } = {}): GPUCommandEncoder {
    return new GPUCommandEncoder(this, descriptor.label)
  }

  createRenderBundleEncoder(descriptor: { label?: string } = {}): GPURenderBundleEncoder {
    return new GPURenderBundleEncoder(descriptor.label)
  }

  createQuerySet(descriptor: { type: 'occlusion' | 'timestamp'; count: number; label?: string }): GPUQuerySet {
    const id = call(() => N.webgpuCreateQuerySet(this[ID], JSON.stringify(descriptor)))
    return new GPUQuerySet(id, descriptor)
  }

  pushErrorScope(filter: 'validation' | 'out-of-memory' | 'internal'): void {
    call(() => N.webgpuPushErrorScope(this[ID], filter))
  }

  popErrorScope(): Promise<GPUError | null> {
    let raw: string | null
    try {
      raw = N.webgpuPopErrorScope(this[ID])
    } catch (error) {
      const message = String((error as Error).message).replace(/^OperationError: ?/, '')
      return Promise.reject(domException(message, 'OperationError'))
    }
    if (raw === null) return Promise.resolve(null)
    const parsed = JSON.parse(raw)
    return Promise.resolve(makeError(parsed.kind, parsed.message))
  }
}

export class GPUQueue {
  label = ''
  /** @internal */
  private readonly device: GPUDevice

  /** @internal */
  constructor(device: GPUDevice) {
    this.device = device
  }

  submit(commandBuffers: Iterable<GPUObjectBase>): void {
    const buffers = [...commandBuffers]
    const ids: number[] = []
    const seen = new Set<number>()
    let duplicate = false
    for (const buffer of buffers) {
      const id = idOf(buffer, 'GPUCommandBuffer')
      if ((buffer instanceof GPUCommandBuffer && buffer.submitted) || seen.has(id)) {
        duplicate = true
      }
      seen.add(id)
      ids.push(id)
    }
    if (duplicate) {
      this.device.reportValidationError('GPUQueue.submit(): command buffer is invalid or was already submitted')
      flushReleased()
      return
    }
    for (const buffer of buffers) {
      if (buffer instanceof GPUCommandBuffer) {
        buffer.submitted = true
        untrackObject(buffer)
      }
    }
    call(() => N.webgpuQueueSubmit(this.device[ID], ids))
    flushReleased()
  }

  writeBuffer(buffer: GPUBuffer, bufferOffset: number, data: ArrayBufferView | ArrayBuffer, dataOffset = 0, size?: number): void {
    const bytes = bytesOf(data, dataOffset, size)
    call(() => N.webgpuQueueWriteBuffer(idOf(buffer, 'GPUBuffer'), bufferOffset, bytes))
  }

  writeTexture(destination: any, data: ArrayBufferView | ArrayBuffer, dataLayout: any, size: Extent3D): void {
    const bytes = bytesOf(data)
    const command = {
      destination: textureInfo(destination),
      dataLayout: { offset: dataLayout.offset ?? 0, bytesPerRow: dataLayout.bytesPerRow, rowsPerImage: dataLayout.rowsPerImage },
      size: extent3d(size),
    }
    call(() => N.webgpuQueueWriteTexture(JSON.stringify(command), bytes))
  }

  copyExternalImageToTexture(source: any, destination: any, copySize: Extent3D): void {
    const pixels = externalImagePixels(source.source)
    const size = extent3d(copySize)
    if (size.depthOrArrayLayers !== 1) throw domException('copyExternalImageToTexture copies one layer', 'OperationError')
    const from = origin2d(source.origin)
    const to = origin3d(destination.origin)
    call(() =>
      N.webgpuQueueCopyExternalImage(
        {
          data: pixels.data,
          width: pixels.width,
          height: pixels.height,
          originX: from.x,
          originY: from.y,
          flipY: !!source.flipY,
          premultiplied: pixels.premultiplied,
        },
        {
          texture: idOf(destination.texture, 'GPUTexture'),
          mipLevel: destination.mipLevel ?? 0,
          originX: to.x,
          originY: to.y,
          originZ: to.z,
          premultipliedAlpha: !!destination.premultipliedAlpha,
          width: size.width,
          height: size.height,
        },
      ),
    )
  }

  onSubmittedWorkDone(): Promise<undefined> {
    return call(() => N.webgpuQueueWorkDone(this.device[ID])).then(() => undefined)
  }
}
