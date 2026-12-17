// GPUBuffer (with the WebGPU mapping state machine), GPUTexture and the other
// resource objects.

import { GPUObjectBase, ID, untrackObject } from './base'
import { GPUCompilationInfo, GPUCompilationMessage, GPUMapMode, call, domException } from './errors'
import { N } from './native'

export interface DeviceRef {
  readonly [ID]: number
  /** @internal */
  reportValidationError(message: string): void
  /** @internal */
  readonly isLost: boolean
}

interface MappedRange {
  offset: number
  size: number
  buffer: ArrayBuffer
}

function detach(buffer: ArrayBuffer): void {
  const transfer = (buffer as unknown as { transfer?: () => ArrayBuffer }).transfer
  if (typeof transfer === 'function') {
    transfer.call(buffer)
  } else {
    structuredClone(buffer, { transfer: [buffer] })
  }
}

function toArrayBuffer(data: Buffer): ArrayBuffer {
  if (data.byteOffset === 0 && data.buffer.byteLength === data.byteLength && data.buffer instanceof ArrayBuffer) {
    return data.buffer
  }
  const copy = new ArrayBuffer(data.byteLength)
  new Uint8Array(copy).set(data)
  return copy
}

export class GPUBuffer extends GPUObjectBase {
  readonly size: number
  readonly usage: number
  /** @internal */
  private readonly device: DeviceRef
  /** @internal */
  private state: 'unmapped' | 'pending' | 'mapped' = 'unmapped'
  /** @internal */
  private mapMode = 0
  /** @internal */
  private mapOffset = 0
  /** @internal */
  private mapSize = 0
  /** @internal */
  private mappedAtCreation = false
  /** @internal */
  private ranges: MappedRange[] = []
  /** @internal */
  private pending: { reject: (error: Error) => void } | null = null
  /** @internal */
  private destroyed = false

  /** @internal */
  constructor(id: number, device: DeviceRef, descriptor: { size: number; usage: number; mappedAtCreation?: boolean; label?: string }) {
    super(id, descriptor.label)
    this.device = device
    this.size = descriptor.size
    this.usage = descriptor.usage
    if (descriptor.mappedAtCreation) {
      this.state = 'mapped'
      this.mapMode = GPUMapMode.WRITE
      this.mapOffset = 0
      this.mapSize = descriptor.size
      this.mappedAtCreation = true
    }
  }

  get mapState(): 'unmapped' | 'pending' | 'mapped' {
    return this.state
  }

  mapAsync(mode: number, offset = 0, size?: number): Promise<undefined> {
    if (this.state !== 'unmapped') {
      this.device.reportValidationError('GPUBuffer.mapAsync(): the buffer is already mapped or has a pending map')
      return Promise.reject(domException('The buffer is already mapped or has a pending map', 'OperationError'))
    }
    if (this.device.isLost) {
      return Promise.reject(domException('The device is lost', 'OperationError'))
    }
    const rangeSize = size ?? Math.max(0, this.size - offset)
    const required = mode === GPUMapMode.READ ? GPUMapMode.READ : GPUMapMode.WRITE
    if (this.destroyed || (mode !== GPUMapMode.READ && mode !== GPUMapMode.WRITE) || (this.usage & required) === 0) {
      this.device.reportValidationError('GPUBuffer.mapAsync(): invalid mode, usage or destroyed buffer')
      return Promise.reject(domException('mapAsync() failed validation', 'OperationError'))
    }
    this.state = 'pending'
    return new Promise<undefined>((resolve, reject) => {
      const token = { reject }
      this.pending = token
      call(() => N.webgpuBufferMapAsync(this[ID], mode, offset, rangeSize)).then((status) => {
        if (this.pending !== token) return
        this.pending = null
        if (status !== 0) {
          this.state = 'unmapped'
          reject(domException('mapAsync() failed', 'OperationError'))
          return
        }
        this.state = 'mapped'
        this.mapMode = mode
        this.mapOffset = offset
        this.mapSize = rangeSize
        this.mappedAtCreation = false
        resolve(undefined)
      }, (error) => {
        if (this.pending !== token) return
        this.pending = null
        this.state = 'unmapped'
        reject(error)
      })
    })
  }

  getMappedRange(offset = 0, size?: number): ArrayBuffer {
    if (this.state !== 'mapped') throw domException('The buffer is not mapped', 'OperationError')
    const rangeSize = size ?? Math.max(0, this.mapOffset + this.mapSize - offset)
    if (
      offset % 8 !== 0 ||
      rangeSize % 4 !== 0 ||
      offset < this.mapOffset ||
      offset + rangeSize > this.mapOffset + this.mapSize ||
      this.ranges.some((range) => offset < range.offset + range.size && range.offset < offset + rangeSize)
    ) {
      throw domException(`getMappedRange(${offset}, ${rangeSize}) is invalid`, 'OperationError')
    }
    let buffer: ArrayBuffer
    if (this.mappedAtCreation || rangeSize === 0) {
      buffer = new ArrayBuffer(rangeSize)
    } else {
      buffer = toArrayBuffer(call(() => N.webgpuBufferReadMapped(this[ID], offset, rangeSize)))
    }
    this.ranges.push({ offset, size: rangeSize, buffer })
    return buffer
  }

  unmap(): void {
    if (this.state === 'pending') {
      const pending = this.pending
      this.pending = null
      this.state = 'unmapped'
      call(() => N.webgpuBufferUnmap(this[ID]))
      pending?.reject(domException('The buffer was unmapped before mapAsync() resolved', 'AbortError'))
      return
    }
    if (this.state !== 'mapped') return
    const write = this.mapMode === GPUMapMode.WRITE
    for (const range of this.ranges) {
      if (write && !this.destroyed && range.size > 0 && range.buffer.byteLength === range.size) {
        call(() => N.webgpuBufferWriteMapped(this[ID], range.offset, new Uint8Array(range.buffer)))
      }
      if (range.buffer.byteLength > 0) detach(range.buffer)
    }
    this.ranges = []
    this.state = 'unmapped'
    this.mappedAtCreation = false
    if (!this.destroyed) call(() => N.webgpuBufferUnmap(this[ID]))
  }

  destroy(): void {
    if (this.destroyed) return
    if (this.state !== 'unmapped') {
      for (const range of this.ranges) if (range.buffer.byteLength > 0) detach(range.buffer)
      this.ranges = []
      if (this.state === 'pending') {
        const pending = this.pending
        this.pending = null
        pending?.reject(domException('The buffer was destroyed before mapAsync() resolved', 'AbortError'))
      }
      this.state = 'unmapped'
    }
    this.destroyed = true
    untrackObject(this)
    call(() => N.webgpuBufferDestroy(this[ID]))
  }
}

export interface TextureDescriptorInfo {
  width: number
  height: number
  depthOrArrayLayers: number
  mipLevelCount: number
  sampleCount: number
  dimension: '1d' | '2d' | '3d'
  format: string
  usage: number
  textureBindingViewDimension?: string
  label?: string
}

export class GPUTextureView extends GPUObjectBase {}

export class GPUTexture extends GPUObjectBase {
  readonly width: number
  readonly height: number
  readonly depthOrArrayLayers: number
  readonly mipLevelCount: number
  readonly sampleCount: number
  readonly dimension: '1d' | '2d' | '3d'
  readonly format: string
  readonly usage: number
  /** The view dimension given at creation (a compatibility-mode field; three r187 reads it). */
  readonly textureBindingViewDimension: string | undefined
  /** @internal */
  readonly device: DeviceRef
  /** @internal */
  destroyed = false

  /** @internal */
  constructor(id: number, device: DeviceRef, info: TextureDescriptorInfo) {
    super(id, info.label)
    this.device = device
    this.width = info.width
    this.height = info.height
    this.depthOrArrayLayers = info.depthOrArrayLayers
    this.mipLevelCount = info.mipLevelCount
    this.sampleCount = info.sampleCount
    this.dimension = info.dimension
    this.format = info.format
    this.usage = info.usage
    this.textureBindingViewDimension = info.textureBindingViewDimension
  }

  createView(descriptor: Record<string, unknown> = {}): GPUTextureView {
    // Component swizzles need the texture-component-swizzle feature, which this device does not
    // offer; the identity swizzle 'rgba' (three r187 passes it) is always valid. The view is
    // still created without the swizzle.
    const swizzle = descriptor?.swizzle
    if (swizzle !== undefined && swizzle !== 'rgba') {
      this.device.reportValidationError(`GPUTexture.createView(): swizzle "${String(swizzle)}" needs the texture-component-swizzle feature`)
    }
    const id = call(() => N.webgpuCreateView(this[ID], descriptor && Object.keys(descriptor).length ? JSON.stringify(descriptor) : ''))
    return new GPUTextureView(id, descriptor?.label as string | undefined)
  }

  destroy(): void {
    if (this.destroyed) return
    this.destroyed = true
    untrackObject(this)
    call(() => N.webgpuTextureDestroy(this[ID]))
  }
}

export class GPUSampler extends GPUObjectBase {}
export class GPUBindGroupLayout extends GPUObjectBase {}
export class GPUBindGroup extends GPUObjectBase {}
export class GPUPipelineLayout extends GPUObjectBase {}

export class GPUShaderModule extends GPUObjectBase {
  getCompilationInfo(): Promise<GPUCompilationInfo> {
    try {
      const messages = JSON.parse(call(() => N.webgpuShaderCompilationInfo(this[ID])))
      return Promise.resolve(new GPUCompilationInfo(messages.map((m: never) => new GPUCompilationMessage(m))))
    } catch (error) {
      return Promise.reject(error)
    }
  }
}

export class GPURenderPipeline extends GPUObjectBase {
  getBindGroupLayout(index: number): GPUBindGroupLayout {
    return new GPUBindGroupLayout(call(() => N.webgpuPipelineBindGroupLayout(this[ID], false, index)))
  }
}

export class GPUComputePipeline extends GPUObjectBase {
  getBindGroupLayout(index: number): GPUBindGroupLayout {
    return new GPUBindGroupLayout(call(() => N.webgpuPipelineBindGroupLayout(this[ID], true, index)))
  }
}

export class GPUQuerySet extends GPUObjectBase {
  readonly type: 'occlusion' | 'timestamp'
  readonly count: number
  /** @internal */
  private destroyed = false

  /** @internal */
  constructor(id: number, descriptor: { type: 'occlusion' | 'timestamp'; count: number; label?: string }) {
    super(id, descriptor.label)
    this.type = descriptor.type
    this.count = descriptor.count
  }

  destroy(): void {
    if (this.destroyed) return
    this.destroyed = true
    untrackObject(this)
    call(() => N.webgpuQuerySetDestroy(this[ID]))
  }
}
