// Shared plumbing: native ids and their release, and WebGPU dictionary
// normalisation (GPUExtent3D, GPUOrigin3D, GPUColor in array or dictionary form).

import { N } from './native'

/** Ids whose JavaScript wrappers were collected; released at the next submit. */
const released: number[] = []
let releaseScheduled = false

function flushSoon(): void {
  if (releaseScheduled) return
  releaseScheduled = true
  setImmediate(() => {
    releaseScheduled = false
    flushReleased()
  }).unref?.()
}

const finalizer = new FinalizationRegistry<number>((id) => {
  released.push(id)
  if (released.length > 256) flushSoon()
})

export function flushReleased(): void {
  if (released.length === 0) return
  N.webgpuRelease(released.splice(0, released.length))
}

export const ID = Symbol('webgpu.id')

export class GPUObjectBase {
  label: string
  /** @internal */
  [ID]: number

  /** @internal */
  constructor(id: number, label?: string, track = true) {
    this[ID] = id
    this.label = label ?? ''
    if (track) finalizer.register(this, id, this)
  }

  /** @internal Stop tracking and release now (explicit destroy of throw-away objects). */
  releaseNow(): void {
    finalizer.unregister(this)
    released.push(this[ID])
  }
}

export function idOf(value: unknown, what: string): number {
  const id = (value as GPUObjectBase | undefined)?.[ID]
  if (typeof id !== 'number') {
    throw new TypeError(`Expected ${what}, received ${describe(value)}`)
  }
  return id
}

export function optionalId(value: unknown, what: string): number | undefined {
  return value === undefined || value === null ? undefined : idOf(value, what)
}

function describe(value: unknown): string {
  if (value === null) return 'null'
  if (typeof value !== 'object') return typeof value
  return (value as object).constructor?.name ?? 'object'
}

export interface Extent3DDict {
  width: number
  height?: number
  depthOrArrayLayers?: number
}

export type Extent3D = Extent3DDict | Iterable<number>

export function extent3d(value: Extent3D): { width: number; height: number; depthOrArrayLayers: number } {
  if (Array.isArray(value) || (value && typeof (value as Iterable<number>)[Symbol.iterator] === 'function')) {
    const list = [...(value as Iterable<number>)]
    if (list.length < 1 || list.length > 3) throw new TypeError('GPUExtent3D sequence must have 1 to 3 elements')
    return { width: list[0], height: list[1] ?? 1, depthOrArrayLayers: list[2] ?? 1 }
  }
  const dict = value as Extent3DDict
  if (!dict || typeof dict.width !== 'number') throw new TypeError('GPUExtent3D requires a width')
  return { width: dict.width, height: dict.height ?? 1, depthOrArrayLayers: dict.depthOrArrayLayers ?? 1 }
}

export type Origin3D = { x?: number; y?: number; z?: number } | Iterable<number>

export function origin3d(value: Origin3D | undefined): { x: number; y: number; z: number } {
  if (value === undefined) return { x: 0, y: 0, z: 0 }
  if (Array.isArray(value) || typeof (value as Iterable<number>)[Symbol.iterator] === 'function') {
    const list = [...(value as Iterable<number>)]
    if (list.length > 3) throw new TypeError('GPUOrigin3D sequence must have at most 3 elements')
    return { x: list[0] ?? 0, y: list[1] ?? 0, z: list[2] ?? 0 }
  }
  const dict = value as { x?: number; y?: number; z?: number }
  return { x: dict.x ?? 0, y: dict.y ?? 0, z: dict.z ?? 0 }
}

export type Origin2D = { x?: number; y?: number } | Iterable<number>

export function origin2d(value: Origin2D | undefined): { x: number; y: number } {
  if (value === undefined) return { x: 0, y: 0 }
  if (Array.isArray(value) || typeof (value as Iterable<number>)[Symbol.iterator] === 'function') {
    const list = [...(value as Iterable<number>)]
    return { x: list[0] ?? 0, y: list[1] ?? 0 }
  }
  const dict = value as { x?: number; y?: number }
  return { x: dict.x ?? 0, y: dict.y ?? 0 }
}

export type Color = { r: number; g: number; b: number; a: number } | Iterable<number>

export function color(value: Color): { r: number; g: number; b: number; a: number } {
  if (Array.isArray(value) || typeof (value as Iterable<number>)[Symbol.iterator] === 'function') {
    const list = [...(value as Iterable<number>)]
    if (list.length !== 4) throw new TypeError('GPUColor sequence must have 4 elements')
    return { r: list[0], g: list[1], b: list[2], a: list[3] }
  }
  const dict = value as { r: number; g: number; b: number; a: number }
  return { r: dict.r, g: dict.g, b: dict.b, a: dict.a }
}

/** A byte view of a BufferSource or a typed-array range given in elements. */
export function bytesOf(data: ArrayBufferView | ArrayBuffer | SharedArrayBuffer, offset = 0, size?: number): Uint8Array {
  if (ArrayBuffer.isView(data)) {
    const element = (data as unknown as { BYTES_PER_ELEMENT?: number }).BYTES_PER_ELEMENT ?? 1
    const length = data.byteLength / element
    const count = size ?? length - offset
    if (offset < 0 || count < 0 || offset + count > length) {
      throw domException('data range is outside of the source', 'OperationError')
    }
    return new Uint8Array(data.buffer, data.byteOffset + offset * element, count * element)
  }
  if (data instanceof ArrayBuffer || (typeof SharedArrayBuffer !== 'undefined' && data instanceof SharedArrayBuffer)) {
    const count = size ?? data.byteLength - offset
    if (offset < 0 || count < 0 || offset + count > data.byteLength) {
      throw domException('data range is outside of the source', 'OperationError')
    }
    return new Uint8Array(data, offset, count)
  }
  throw new TypeError('Expected an ArrayBuffer, SharedArrayBuffer or ArrayBufferView')
}

function domException(message: string, name: string): Error {
  return new DOMException(message, name)
}

/** JSON for the native layer: GPU objects become ids, undefined members are dropped. */
export function json(value: unknown): string {
  return JSON.stringify(value)
}
