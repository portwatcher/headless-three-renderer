// installWebGPUGlobals(): the page globals that three.js' WebGPURenderer reads,
// installed only where Node.js does not already define them.

import { GPU, GPUAdapter } from './adapter'
import { GPUAdapterInfo, GPUDevice, GPUQueue, GPUSupportedFeatures, GPUSupportedLimits } from './device'
import { GPUCanvasContext } from './canvas'
import { GPUCommandBuffer, GPUCommandEncoder } from './encoder'
import {
  GPUBufferUsage,
  GPUColorWrite,
  GPUCompilationInfo,
  GPUCompilationMessage,
  GPUDeviceLostInfo,
  GPUError,
  GPUInternalError,
  GPUMapMode,
  GPUOutOfMemoryError,
  GPUPipelineError,
  GPUShaderStage,
  GPUTextureUsage,
  GPUUncapturedErrorEvent,
  GPUValidationError,
} from './errors'
import { ImageBitmap, createImageBitmap } from './images'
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
  GPUTextureView,
} from './resources'
import { GPUComputePassEncoder, GPURenderBundle, GPURenderBundleEncoder, GPURenderPassEncoder } from './stream'

let sharedGpu: GPU | null = null

/** The process-wide `GPU` object (what `navigator.gpu` returns once installed). */
export function getGPU(): GPU {
  sharedGpu ??= new GPU()
  return sharedGpu
}

class VideoFrame {
  constructor() {
    throw new TypeError('VideoFrame is not available in Node.js')
  }
}

class ProgressEvent extends Event {
  readonly lengthComputable: boolean
  readonly loaded: number
  readonly total: number
  constructor(type: string, init: { lengthComputable?: boolean; loaded?: number; total?: number } = {}) {
    super(type)
    this.lengthComputable = !!init.lengthComputable
    this.loaded = init.loaded ?? 0
    this.total = init.total ?? 0
  }
}

export interface InstallWebGPUGlobalsOptions {
  /** Install `requestAnimationFrame`/`cancelAnimationFrame` (unref'd 16 ms timers). Default true. */
  animationFrame?: boolean
}

export interface InstalledWebGPUGlobals {
  gpu: GPU
  /** Names of the globals this call defined (the others already existed). */
  installed: string[]
}

/**
 * Installs `navigator.gpu`, the WebGPU constant namespaces and classes, and the few
 * page globals three's WebGPURenderer and loaders read (`self`, `ImageBitmap`,
 * `createImageBitmap`, `VideoFrame`, `ProgressEvent`, `requestAnimationFrame`).
 * Existing globals are never replaced. Call it before importing `three/webgpu`.
 */
export function installWebGPUGlobals(options: InstallWebGPUGlobalsOptions = {}): InstalledWebGPUGlobals {
  const g = globalThis as Record<string, unknown>
  const installed: string[] = []
  const define = (name: string, value: unknown) => {
    if (g[name] !== undefined) return
    Object.defineProperty(globalThis, name, { value, writable: true, configurable: true, enumerable: false })
    installed.push(name)
  }
  const gpu = getGPU()
  if (g.navigator === undefined) define('navigator', { userAgent: `Node.js/${process.versions.node}` })
  const navigator = g.navigator as Record<string, unknown>
  if (navigator.gpu === undefined) {
    Object.defineProperty(navigator, 'gpu', { value: gpu, configurable: true, enumerable: true, writable: true })
    installed.push('navigator.gpu')
  }
  const values: Record<string, unknown> = {
    GPUBufferUsage,
    GPUTextureUsage,
    GPUShaderStage,
    GPUMapMode,
    GPUColorWrite,
    GPU,
    GPUAdapter,
    GPUAdapterInfo,
    GPUSupportedFeatures,
    GPUSupportedLimits,
    GPUDevice,
    GPUQueue,
    GPUBuffer,
    GPUTexture,
    GPUTextureView,
    GPUSampler,
    GPUBindGroupLayout,
    GPUBindGroup,
    GPUPipelineLayout,
    GPUShaderModule,
    GPURenderPipeline,
    GPUComputePipeline,
    GPUCommandEncoder,
    GPUCommandBuffer,
    GPURenderPassEncoder,
    GPUComputePassEncoder,
    GPURenderBundleEncoder,
    GPURenderBundle,
    GPUQuerySet,
    GPUCanvasContext,
    GPUError,
    GPUValidationError,
    GPUOutOfMemoryError,
    GPUInternalError,
    GPUPipelineError,
    GPUUncapturedErrorEvent,
    GPUDeviceLostInfo,
    GPUCompilationInfo,
    GPUCompilationMessage,
    ImageBitmap,
    createImageBitmap,
    VideoFrame,
    ProgressEvent,
  }
  for (const [name, value] of Object.entries(values)) define(name, value)
  // three's Animation reads requestAnimationFrame from `self` during init().
  define('self', globalThis)
  if (options.animationFrame !== false) {
    define('requestAnimationFrame', (callback: (time: number) => void) => {
      const timer = setTimeout(() => callback(performance.now()), 16)
      timer.unref?.()
      return timer as unknown as number
    })
    define('cancelAnimationFrame', (handle: number) => clearTimeout(handle as unknown as NodeJS.Timeout))
  }
  return { gpu, installed }
}
