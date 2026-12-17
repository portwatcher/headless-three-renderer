// GPUCommandEncoder and GPUCommandBuffer. Everything is recorded into a word stream;
// finish() is the only native call.

import { GPUObjectBase, ID, color, extent3d, idOf, optionalId, origin3d } from './base'
import type { Extent3D, Origin3D } from './base'
import { call } from './errors'
import { N } from './native'
import { GPUComputePassEncoder, GPURenderPassEncoder, OP, Stream } from './stream'
import type { EncoderHost } from './stream'

export interface DeviceLike {
  readonly [ID]: number
  /** @internal */
  reportValidationError(message: string): void
}

export class GPUCommandBuffer extends GPUObjectBase {
  /** @internal */
  submitted = false
}

interface TexelCopyBufferInfo {
  buffer: GPUObjectBase
  offset?: number
  bytesPerRow?: number
  rowsPerImage?: number
}

interface TexelCopyTextureInfo {
  texture: GPUObjectBase
  mipLevel?: number
  origin?: Origin3D
  aspect?: 'all' | 'stencil-only' | 'depth-only'
}

function bufferInfo(info: TexelCopyBufferInfo, refs: Stream): Record<string, unknown> {
  refs.ref(info.buffer)
  return {
    buffer: idOf(info.buffer, 'GPUBuffer'),
    offset: info.offset ?? 0,
    bytesPerRow: info.bytesPerRow,
    rowsPerImage: info.rowsPerImage,
  }
}

export function textureInfo(info: TexelCopyTextureInfo, refs?: Stream): Record<string, unknown> {
  refs?.ref(info.texture)
  return {
    texture: idOf(info.texture, 'GPUTexture'),
    mipLevel: info.mipLevel ?? 0,
    origin: origin3d(info.origin),
    aspect: info.aspect ?? 'all',
  }
}

export class GPUCommandEncoder implements EncoderHost {
  label: string
  /** @internal */
  readonly device: DeviceLike
  /** @internal */
  stream: Stream
  /** @internal */
  private state: 'open' | 'locked' | 'ended' = 'open'
  /** @internal */
  private error: string | null = null

  /** @internal */
  constructor(device: DeviceLike, label?: string) {
    this.device = device
    this.label = label ?? ''
    this.stream = new Stream()
  }

  /** @internal */
  invalidate(message: string): void {
    this.error ??= message
  }

  /** @internal */
  endPass(): void {
    if (this.state === 'locked') this.state = 'open'
  }

  private open(what: string): Stream | null {
    if (this.state === 'open') return this.stream
    this.invalidate(this.state === 'locked' ? `${what} while a pass is open` : `${what} after finish()`)
    return null
  }

  beginRenderPass(descriptor: any): GPURenderPassEncoder {
    const s = this.open('beginRenderPass()')
    const pass = new GPURenderPassEncoder(this, descriptor?.label)
    if (!s) {
      ;(pass as unknown as { host: null }).host = null
      return pass
    }
    const colorAttachments = [...(descriptor.colorAttachments ?? [])].map((attachment: any) => {
      if (attachment === null || attachment === undefined) return null
      s.ref(attachment.view)
      if (attachment.resolveTarget) s.ref(attachment.resolveTarget)
      return {
        view: idOf(attachment.view, 'GPUTextureView'),
        depthSlice: attachment.depthSlice,
        resolveTarget: optionalId(attachment.resolveTarget, 'GPUTextureView'),
        clearValue: attachment.clearValue === undefined ? undefined : color(attachment.clearValue),
        loadOp: attachment.loadOp,
        storeOp: attachment.storeOp,
      }
    })
    const ds = descriptor.depthStencilAttachment
    let depthStencilAttachment
    if (ds) {
      s.ref(ds.view)
      depthStencilAttachment = {
        view: idOf(ds.view, 'GPUTextureView'),
        depthClearValue: ds.depthClearValue,
        depthLoadOp: ds.depthLoadOp,
        depthStoreOp: ds.depthStoreOp,
        depthReadOnly: !!ds.depthReadOnly,
        stencilClearValue: ds.stencilClearValue ?? 0,
        stencilLoadOp: ds.stencilLoadOp,
        stencilStoreOp: ds.stencilStoreOp,
        stencilReadOnly: !!ds.stencilReadOnly,
      }
    }
    if (descriptor.occlusionQuerySet) s.ref(descriptor.occlusionQuerySet)
    const timestampWrites = descriptor.timestampWrites
      ? (s.ref(descriptor.timestampWrites.querySet), {
          querySet: idOf(descriptor.timestampWrites.querySet, 'GPUQuerySet'),
          beginningOfPassWriteIndex: descriptor.timestampWrites.beginningOfPassWriteIndex,
          endOfPassWriteIndex: descriptor.timestampWrites.endOfPassWriteIndex,
        })
      : undefined
    const desc = {
      label: descriptor.label,
      colorAttachments,
      depthStencilAttachment,
      occlusionQuerySet: optionalId(descriptor.occlusionQuerySet, 'GPUQuerySet'),
      timestampWrites,
    }
    s.word(OP.BEGIN_RENDER_PASS)
    s.word(s.string(JSON.stringify(desc)))
    this.state = 'locked'
    return pass
  }

  beginComputePass(descriptor: any = {}): GPUComputePassEncoder {
    const s = this.open('beginComputePass()')
    const pass = new GPUComputePassEncoder(this, descriptor?.label)
    if (!s) {
      ;(pass as unknown as { host: null }).host = null
      return pass
    }
    const writes = descriptor.timestampWrites
    if (writes) s.ref(writes.querySet)
    const desc = {
      label: descriptor.label,
      timestampWrites: writes
        ? {
            querySet: idOf(writes.querySet, 'GPUQuerySet'),
            beginningOfPassWriteIndex: writes.beginningOfPassWriteIndex,
            endOfPassWriteIndex: writes.endOfPassWriteIndex,
          }
        : undefined,
    }
    s.word(OP.BEGIN_COMPUTE_PASS)
    s.word(s.string(JSON.stringify(desc)))
    this.state = 'locked'
    return pass
  }

  copyBufferToBuffer(
    source: GPUObjectBase,
    sourceOffsetOrDestination: number | GPUObjectBase,
    destinationOrSize?: GPUObjectBase | number,
    destinationOffset?: number,
    size?: number,
  ): void {
    const s = this.open('copyBufferToBuffer()')
    if (!s) return
    let sourceOffset = 0
    let destination: GPUObjectBase
    let dstOffset = 0
    let count: number | undefined
    if (typeof sourceOffsetOrDestination === 'number') {
      sourceOffset = sourceOffsetOrDestination
      destination = destinationOrSize as GPUObjectBase
      dstOffset = destinationOffset ?? 0
      count = size
    } else {
      destination = sourceOffsetOrDestination
      count = destinationOrSize as number | undefined
    }
    s.word(OP.COPY_B2B)
    s.word(idOf(source, 'GPUBuffer'))
    s.u64(sourceOffset)
    s.word(idOf(destination, 'GPUBuffer'))
    s.u64(dstOffset)
    s.size(count)
    s.ref(source)
    s.ref(destination)
  }

  copyBufferToTexture(source: TexelCopyBufferInfo, destination: TexelCopyTextureInfo, copySize: Extent3D): void {
    const s = this.open('copyBufferToTexture()')
    if (!s) return
    this.copy(s, OP.COPY_B2T, {
      sourceBuffer: bufferInfo(source, s),
      destinationTexture: textureInfo(destination, s),
      copySize: extent3d(copySize),
    })
  }

  copyTextureToBuffer(source: TexelCopyTextureInfo, destination: TexelCopyBufferInfo, copySize: Extent3D): void {
    const s = this.open('copyTextureToBuffer()')
    if (!s) return
    this.copy(s, OP.COPY_T2B, {
      sourceTexture: textureInfo(source, s),
      destinationBuffer: bufferInfo(destination, s),
      copySize: extent3d(copySize),
    })
  }

  copyTextureToTexture(source: TexelCopyTextureInfo, destination: TexelCopyTextureInfo, copySize: Extent3D): void {
    const s = this.open('copyTextureToTexture()')
    if (!s) return
    this.copy(s, OP.COPY_T2T, {
      sourceTexture: textureInfo(source, s),
      destinationTexture: textureInfo(destination, s),
      copySize: extent3d(copySize),
    })
  }

  clearBuffer(buffer: GPUObjectBase, offset = 0, size?: number): void {
    const s = this.open('clearBuffer()')
    if (!s) return
    s.word(OP.CLEAR_BUFFER)
    s.word(idOf(buffer, 'GPUBuffer'))
    s.u64(offset)
    s.size(size)
    s.ref(buffer)
  }

  resolveQuerySet(
    querySet: GPUObjectBase,
    firstQuery: number,
    queryCount: number,
    destination: GPUObjectBase,
    destinationOffset: number,
  ): void {
    const s = this.open('resolveQuerySet()')
    if (!s) return
    s.word(OP.RESOLVE_QUERY_SET)
    s.word(idOf(querySet, 'GPUQuerySet'))
    s.word(firstQuery)
    s.word(queryCount)
    s.word(idOf(destination, 'GPUBuffer'))
    s.u64(destinationOffset)
    s.ref(querySet)
    s.ref(destination)
  }

  pushDebugGroup(groupLabel: string): void {
    const s = this.open('pushDebugGroup()')
    if (!s) return
    s.word(OP.PUSH_DEBUG_GROUP)
    s.word(s.string(groupLabel))
  }

  popDebugGroup(): void {
    this.open('popDebugGroup()')?.word(OP.POP_DEBUG_GROUP)
  }

  insertDebugMarker(markerLabel: string): void {
    const s = this.open('insertDebugMarker()')
    if (!s) return
    s.word(OP.INSERT_DEBUG_MARKER)
    s.word(s.string(markerLabel))
  }

  finish(descriptor: { label?: string } = {}): GPUCommandBuffer {
    const deviceId = this.device[ID]
    if (this.state === 'locked') this.invalidate('finish() while a pass is open')
    if (this.state === 'ended') this.invalidate('finish() called twice')
    this.state = 'ended'
    const stream = this.stream
    let id: number
    if (this.error !== null) {
      this.device.reportValidationError(`GPUCommandEncoder "${this.label}": ${this.error}`)
      id = N.webgpuCreateInvalidCommandBuffer()
    } else {
      id = call(() => N.webgpuEncoderFinish(deviceId, descriptor.label ?? this.label, stream.view(), stream.strings))
    }
    stream.recycle()
    return new GPUCommandBuffer(id, descriptor.label)
  }

  private copy(s: Stream, op: number, desc: Record<string, unknown>): void {
    s.word(op)
    s.word(s.string(JSON.stringify(desc)))
  }
}
