// GPU media frame pools for WebGPU canvases: the canvas frame is copied on the GPU
// into a pooled slot and converted (NV12/P010/I420 planes or packed NV12/I420),
// in one submission, with the same lease semantics as Renderer.createGpuFramePool().

import { GpuMediaFrameLease } from '../gpu-output'
import type { CpuI420Frame, CpuNv12Frame, GpuFramePoolOptions, GpuFramePoolStats } from '../gpu-output'
import { ID } from './base'
import { HeadlessCanvas, GPUCanvasContext } from './canvas'
import type { GPUDevice } from './device'
import { call } from './errors'
import { GPUTexture } from './resources'

interface NativeReservation {
  cancel(): void
}

interface NativeCapturePool {
  reserve(): NativeReservation | null
  captureAsync(reservation: NativeReservation, textureId: number): Promise<any>
  capturePackedAsync(reservation: NativeReservation, textureId: number, target?: Buffer): Promise<any>
  stats(): GpuFramePoolStats
  close(): void
}

// eslint-disable-next-line @typescript-eslint/no-require-imports
const native = require('../../native.js') as {
  webgpuCreateFramePool(deviceId: number, options: GpuFramePoolOptions): NativeCapturePool
}

export type FrameSource = HeadlessCanvas | GPUCanvasContext | GPUTexture

function sourceTexture(source: FrameSource): GPUTexture {
  if (source instanceof GPUTexture) return source
  const context = source instanceof HeadlessCanvas ? source.requireContext() : source
  if (!(context instanceof GPUCanvasContext)) {
    throw new TypeError('Expected a HeadlessCanvas, its GPUCanvasContext or a GPUTexture')
  }
  return context.frameTexture()
}

export class WebGPUFramePool {
  readonly options: Required<GpuFramePoolOptions>
  /** @internal */
  private readonly nativePool: NativeCapturePool
  /** @internal */
  private readonly targetsInFlight = new Set<Buffer>()

  /** @internal */
  constructor(nativePool: NativeCapturePool, options: Required<GpuFramePoolOptions>) {
    this.nativePool = nativePool
    this.options = options
  }

  /** Copies the latest frame of `source` into a pooled GPU slot (no CPU readback). */
  async capture(source: FrameSource): Promise<GpuMediaFrameLease | null> {
    if (this.options.format === 'nv12-packed') {
      throw new Error('nv12-packed pools return CPU buffers through captureNv12()')
    }
    const texture = sourceTexture(source)
    const reservation = call(() => this.nativePool.reserve())
    if (!reservation) return null
    try {
      return new GpuMediaFrameLease(await call(() => this.nativePool.captureAsync(reservation, texture[ID])))
    } catch (error) {
      reservation.cancel()
      throw error
    }
  }

  /** Packed CPU I420 (BT.601 limited) for wrtc-style consumers; requires 'i420-planes'. */
  captureI420(source: FrameSource, target?: Buffer): Promise<CpuI420Frame | null> {
    return this.capturePacked(source, target, 'i420-planes') as Promise<CpuI420Frame | null>
  }

  /** Packed CPU NV12 (BT.601 limited) for rawvideo encoders; requires 'nv12-packed'. */
  captureNv12(source: FrameSource, target?: Buffer): Promise<CpuNv12Frame | null> {
    return this.capturePacked(source, target, 'nv12-packed') as Promise<CpuNv12Frame | null>
  }

  stats(): GpuFramePoolStats {
    return this.nativePool.stats()
  }

  close(): void {
    this.nativePool.close()
  }

  private async capturePacked(source: FrameSource, target: Buffer | undefined, format: string): Promise<unknown> {
    if (this.options.format !== format) throw new Error(`this capture requires a "${format}" pool`)
    if (target && (
      !Buffer.isBuffer(target) ||
      target.byteOffset !== 0 ||
      target.buffer.byteLength !== target.byteLength ||
      target.byteLength !== this.options.width * this.options.height * 1.5
    )) {
      throw new Error('target must be an exact standalone Buffer with byteOffset 0 and no larger backing store')
    }
    if (target && this.targetsInFlight.has(target)) throw new Error('target is already in use')
    const texture = sourceTexture(source)
    const reservation = call(() => this.nativePool.reserve())
    if (!reservation) return null
    if (target) this.targetsInFlight.add(target)
    try {
      return await call(() => this.nativePool.capturePackedAsync(reservation, texture[ID], target))
    } catch (error) {
      reservation.cancel()
      throw error
    } finally {
      if (target) this.targetsInFlight.delete(target)
    }
  }
}

/**
 * Creates a bounded GPU media frame pool on a WebGPU device. Its width and height
 * must equal the canvas size in device pixels; the canvas format must be
 * rgba8unorm (the headless default).
 */
export function createFramePool(device: GPUDevice, options: GpuFramePoolOptions): WebGPUFramePool {
  const resolved: Required<GpuFramePoolOptions> = {
    width: options.width,
    height: options.height,
    capacity: options.capacity ?? 3,
    format: options.format ?? 'rgba8unorm',
    overflow: options.overflow ?? 'error',
  }
  const pool = call(() => native.webgpuCreateFramePool(device[ID], resolved))
  return new WebGPUFramePool(pool, resolved)
}
