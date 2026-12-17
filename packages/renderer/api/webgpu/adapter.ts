// GPU (navigator.gpu) and GPUAdapter.

import { ID, trackObject, untrackObject } from './base'
import { GPUAdapterInfo, GPUDevice, GPUSupportedFeatures, GPUSupportedLimits } from './device'
import { domException, rethrow } from './errors'
import { N } from './native'

function bindWeakDeviceEvents(ref: { deref: () => GPUDevice | null }, device: GPUDevice): void {
  // Weak: native callbacks must not keep the device alive.
  const weak = new WeakRef(device)
  ref.deref = () => weak.deref() ?? null
}

export class GPUAdapter {
  readonly features: GPUSupportedFeatures
  readonly limits: GPUSupportedLimits
  readonly info: GPUAdapterInfo
  readonly isFallbackAdapter: boolean
  /** @internal */
  readonly [ID]: number
  /** @internal */
  private consumed = false

  /** @internal */
  constructor(raw: { id: number; features: string[]; limits: Record<string, number>; info: any; isFallbackAdapter: boolean }) {
    this[ID] = raw.id
    this.features = new GPUSupportedFeatures(raw.features)
    this.limits = new GPUSupportedLimits(raw.limits)
    this.isFallbackAdapter = raw.isFallbackAdapter
    this.info = new GPUAdapterInfo(raw.info, raw.isFallbackAdapter)
    trackObject(this, raw.id)
  }

  /** Deprecated alias kept for older pages. */
  requestAdapterInfo(): Promise<GPUAdapterInfo> {
    return Promise.resolve(this.info)
  }

  async requestDevice(descriptor: { label?: string; requiredFeatures?: Iterable<string>; requiredLimits?: Record<string, number | undefined>; defaultQueue?: { label?: string } } = {}): Promise<GPUDevice> {
    if (this.consumed) {
      throw domException('This adapter has already been used to create a device', 'OperationError')
    }
    const requiredFeatures = descriptor.requiredFeatures ? [...descriptor.requiredFeatures] : []
    for (const feature of requiredFeatures) {
      if (!this.features.has(feature)) throw new TypeError(`requestDevice(): the adapter does not support feature ${feature}`)
    }
    const requiredLimits: Record<string, number> = {}
    for (const [name, value] of Object.entries(descriptor.requiredLimits ?? {})) {
      if (value === undefined) continue
      if (!(name in this.limits)) throw domException(`requestDevice(): unknown limit ${name}`, 'OperationError')
      requiredLimits[name] = value
    }
    const ref = { deref: (): GPUDevice | null => null }
    let raw: { id: number; features: string[]; limits: Record<string, number> }
    try {
      raw = JSON.parse(
        N.webgpuRequestDevice(
          this[ID],
          JSON.stringify({ label: descriptor.label, requiredFeatures, requiredLimits }),
          (payload: string) => ref.deref()?.handleNativeEvent(payload),
        ),
      )
    } catch (error) {
      rethrow(error)
    }
    this.consumed = true
    untrackObject(this)
    N.webgpuRelease([this[ID]])
    const device = new GPUDevice(raw.id, raw.features, raw.limits, this.info, descriptor.label)
    if (descriptor.defaultQueue?.label) device.queue.label = descriptor.defaultQueue.label
    bindWeakDeviceEvents(ref, device)
    return device
  }
}

export interface GPURequestAdapterOptions {
  powerPreference?: 'low-power' | 'high-performance'
  forceFallbackAdapter?: boolean
  featureLevel?: 'core' | 'compatibility'
}

export class GPU {
  readonly wgslLanguageFeatures: ReadonlySet<string> = new Set<string>()

  async requestAdapter(options: GPURequestAdapterOptions = {}): Promise<GPUAdapter | null> {
    let raw: string | null
    try {
      raw = N.webgpuRequestAdapter(JSON.stringify({
        powerPreference: options.powerPreference,
        forceFallbackAdapter: !!options.forceFallbackAdapter,
      }))
    } catch (error) {
      rethrow(error)
    }
    return raw === null ? null : new GPUAdapter(JSON.parse(raw))
  }

  /** rgba8unorm: the headless canvas format that the GPU media pool reads without conversion. */
  getPreferredCanvasFormat(): 'rgba8unorm' {
    return 'rgba8unorm'
  }
}
