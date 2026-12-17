// Command recording. GPUCommandEncoder, its pass encoders and GPURenderBundleEncoder
// write 32-bit words into a growable stream (opcodes mirror engine/webgpu/commands.rs);
// GPUCommandEncoder.finish() hands the stream to native code in one call. Render
// bundles are word streams spliced into the pass by executeBundles().

import { ID, color, GPUObjectBase, idOf } from './base'

export const OP = {
  BEGIN_RENDER_PASS: 1,
  BEGIN_COMPUTE_PASS: 2,
  END_PASS: 3,
  COPY_B2B: 4,
  COPY_B2T: 5,
  COPY_T2B: 6,
  COPY_T2T: 7,
  CLEAR_BUFFER: 8,
  RESOLVE_QUERY_SET: 9,
  PUSH_DEBUG_GROUP: 10,
  POP_DEBUG_GROUP: 11,
  INSERT_DEBUG_MARKER: 12,
  SET_PIPELINE: 16,
  SET_BIND_GROUP: 17,
  SET_VERTEX_BUFFER: 18,
  SET_INDEX_BUFFER: 19,
  DRAW: 20,
  DRAW_INDEXED: 21,
  DRAW_INDIRECT: 22,
  DRAW_INDEXED_INDIRECT: 23,
  SET_VIEWPORT: 24,
  SET_SCISSOR: 25,
  SET_BLEND_CONSTANT: 26,
  SET_STENCIL_REF: 27,
  BEGIN_OCCLUSION: 28,
  END_OCCLUSION: 29,
  DISPATCH: 30,
  DISPATCH_INDIRECT: 31,
} as const

export const NONE = 0xffffffff
const TWO_32 = 2 ** 32

const pool: Uint32Array[] = []

export class Stream {
  words: Uint32Array
  floats: Float32Array
  length = 0
  strings: string[] = []
  refs: unknown[] = []

  constructor() {
    this.words = pool.pop() ?? new Uint32Array(1024)
    this.floats = new Float32Array(this.words.buffer)
  }

  reserve(count: number): void {
    if (this.length + count <= this.words.length) return
    let size = this.words.length * 2
    while (size < this.length + count) size *= 2
    const next = new Uint32Array(size)
    next.set(this.words.subarray(0, this.length))
    this.words = next
    this.floats = new Float32Array(next.buffer)
  }

  word(value: number): void {
    this.reserve(1)
    this.words[this.length++] = value >>> 0
  }

  u64(value: number): void {
    if (!(value >= 0) || !Number.isFinite(value)) throw new TypeError(`Expected a non-negative integer, received ${value}`)
    this.reserve(2)
    this.words[this.length++] = value % TWO_32
    this.words[this.length++] = Math.floor(value / TWO_32)
  }

  size(value: number | undefined): void {
    if (value === undefined) {
      this.reserve(2)
      this.words[this.length++] = NONE
      this.words[this.length++] = NONE
    } else {
      this.u64(value)
    }
  }

  float(value: number): void {
    this.reserve(1)
    this.floats[this.length++] = value
  }

  string(value: string): number {
    this.strings.push(String(value))
    return this.strings.length - 1
  }

  ref(value: unknown): void {
    this.refs.push(value)
  }

  /** Words written so far (a view; copy before the stream is recycled). */
  view(): Uint32Array {
    return this.words.subarray(0, this.length)
  }

  append(words: Uint32Array, refs: unknown[], strings: string[]): void {
    this.reserve(words.length)
    if (strings.length === 0) {
      this.words.set(words, this.length)
      this.length += words.length
    } else {
      // Debug-group strings are indexed per stream; re-index them.
      const base = this.strings.length
      this.strings.push(...strings)
      const copy = remapStrings(words, base)
      this.words.set(copy, this.length)
      this.length += copy.length
    }
    for (const ref of refs) this.refs.push(ref)
  }

  recycle(): void {
    if (this.words.length === 1024 && pool.length < 32) pool.push(this.words)
    this.words = new Uint32Array(0)
    this.floats = new Float32Array(0)
    this.length = 0
    this.strings = []
    this.refs = []
  }
}

/** Shifts the string index of debug-marker commands inside a bundle's words. */
function remapStrings(words: Uint32Array, base: number): Uint32Array {
  const out = new Uint32Array(words)
  let i = 0
  while (i < out.length) {
    const op = out[i]
    const size = renderCommandSize(out, i)
    if (op === OP.PUSH_DEBUG_GROUP || op === OP.INSERT_DEBUG_MARKER) out[i + 1] += base
    i += size
  }
  return out
}

function renderCommandSize(words: Uint32Array, i: number): number {
  switch (words[i]) {
    case OP.SET_PIPELINE: return 2
    case OP.SET_BIND_GROUP: return 4 + words[i + 3]
    case OP.SET_VERTEX_BUFFER: return 7
    case OP.SET_INDEX_BUFFER: return 7
    case OP.DRAW: return 5
    case OP.DRAW_INDEXED: return 6
    case OP.DRAW_INDIRECT: case OP.DRAW_INDEXED_INDIRECT: return 4
    case OP.PUSH_DEBUG_GROUP: case OP.INSERT_DEBUG_MARKER: return 2
    case OP.POP_DEBUG_GROUP: return 1
    default: throw new Error(`unexpected render bundle command ${words[i]}`)
  }
}

/** Implemented by GPUCommandEncoder so pass encoders can report and unlock. */
export interface EncoderHost {
  readonly stream: Stream
  invalidate(message: string): void
  endPass(): void
}

function dynamicOffsets(
  offsets: Iterable<number> | Uint32Array | undefined,
  start?: number,
  length?: number,
): ArrayLike<number> {
  if (offsets === undefined) return []
  if (offsets instanceof Uint32Array) {
    const from = start ?? 0
    const count = length ?? offsets.length - from
    if (from + count > offsets.length) throw new RangeError('dynamic offsets range is outside of the array')
    return offsets.subarray(from, from + count)
  }
  return [...offsets]
}

/** Commands shared by GPURenderPassEncoder and GPURenderBundleEncoder. */
export abstract class RenderCommands {
  label: string
  /** @internal */
  protected abstract out(): Stream | null

  constructor(label?: string) {
    this.label = label ?? ''
  }

  setPipeline(pipeline: GPUObjectBase): void {
    const s = this.out()
    if (!s) return
    s.word(OP.SET_PIPELINE)
    s.word(idOf(pipeline, 'GPURenderPipeline'))
    s.ref(pipeline)
  }

  setBindGroup(
    index: number,
    bindGroup: GPUObjectBase | null,
    offsets?: Iterable<number> | Uint32Array,
    dynamicOffsetsDataStart?: number,
    dynamicOffsetsDataLength?: number,
  ): void {
    const s = this.out()
    if (!s) return
    const list = dynamicOffsets(offsets, dynamicOffsetsDataStart, dynamicOffsetsDataLength)
    s.reserve(4 + list.length)
    s.word(OP.SET_BIND_GROUP)
    s.word(index)
    s.word(bindGroup === null || bindGroup === undefined ? NONE : idOf(bindGroup, 'GPUBindGroup'))
    s.word(list.length)
    for (let i = 0; i < list.length; i++) s.word(list[i])
    if (bindGroup) s.ref(bindGroup)
  }

  setVertexBuffer(slot: number, buffer: GPUObjectBase | null, offset = 0, size?: number): void {
    const s = this.out()
    if (!s) return
    s.word(OP.SET_VERTEX_BUFFER)
    s.word(slot)
    s.word(buffer === null || buffer === undefined ? NONE : idOf(buffer, 'GPUBuffer'))
    s.u64(offset)
    s.size(size)
    if (buffer) s.ref(buffer)
  }

  setIndexBuffer(buffer: GPUObjectBase, format: 'uint16' | 'uint32', offset = 0, size?: number): void {
    const s = this.out()
    if (!s) return
    if (format !== 'uint16' && format !== 'uint32') throw new TypeError(`Invalid GPUIndexFormat ${format}`)
    s.word(OP.SET_INDEX_BUFFER)
    s.word(idOf(buffer, 'GPUBuffer'))
    s.word(format === 'uint16' ? 0 : 1)
    s.u64(offset)
    s.size(size)
    s.ref(buffer)
  }

  draw(vertexCount: number, instanceCount = 1, firstVertex = 0, firstInstance = 0): void {
    const s = this.out()
    if (!s) return
    s.reserve(5)
    s.word(OP.DRAW)
    s.word(vertexCount)
    s.word(instanceCount)
    s.word(firstVertex)
    s.word(firstInstance)
  }

  drawIndexed(indexCount: number, instanceCount = 1, firstIndex = 0, baseVertex = 0, firstInstance = 0): void {
    const s = this.out()
    if (!s) return
    s.reserve(6)
    s.word(OP.DRAW_INDEXED)
    s.word(indexCount)
    s.word(instanceCount)
    s.word(firstIndex)
    s.word(baseVertex | 0)
    s.word(firstInstance)
  }

  drawIndirect(indirectBuffer: GPUObjectBase, indirectOffset: number): void {
    this.indirect(OP.DRAW_INDIRECT, indirectBuffer, indirectOffset)
  }

  drawIndexedIndirect(indirectBuffer: GPUObjectBase, indirectOffset: number): void {
    this.indirect(OP.DRAW_INDEXED_INDIRECT, indirectBuffer, indirectOffset)
  }

  pushDebugGroup(groupLabel: string): void {
    const s = this.out()
    if (!s) return
    s.word(OP.PUSH_DEBUG_GROUP)
    s.word(s.string(groupLabel))
  }

  popDebugGroup(): void {
    this.out()?.word(OP.POP_DEBUG_GROUP)
  }

  insertDebugMarker(markerLabel: string): void {
    const s = this.out()
    if (!s) return
    s.word(OP.INSERT_DEBUG_MARKER)
    s.word(s.string(markerLabel))
  }

  private indirect(op: number, buffer: GPUObjectBase, offset: number): void {
    const s = this.out()
    if (!s) return
    s.word(op)
    s.word(idOf(buffer, 'GPUBuffer'))
    s.u64(offset)
    s.ref(buffer)
  }
}

export class GPURenderPassEncoder extends RenderCommands {
  /** @internal */
  private host: EncoderHost | null

  /** @internal */
  constructor(host: EncoderHost, label?: string) {
    super(label)
    this.host = host
  }

  /** @internal */
  protected out(): Stream | null {
    return this.host?.stream ?? null
  }

  setViewport(x: number, y: number, width: number, height: number, minDepth: number, maxDepth: number): void {
    const s = this.out()
    if (!s) return
    s.reserve(7)
    s.word(OP.SET_VIEWPORT)
    s.float(x)
    s.float(y)
    s.float(width)
    s.float(height)
    s.float(minDepth)
    s.float(maxDepth)
  }

  setScissorRect(x: number, y: number, width: number, height: number): void {
    const s = this.out()
    if (!s) return
    s.reserve(5)
    s.word(OP.SET_SCISSOR)
    s.word(x)
    s.word(y)
    s.word(width)
    s.word(height)
  }

  setBlendConstant(value: Parameters<typeof color>[0]): void {
    const s = this.out()
    if (!s) return
    const c = color(value)
    s.reserve(5)
    s.word(OP.SET_BLEND_CONSTANT)
    s.float(c.r)
    s.float(c.g)
    s.float(c.b)
    s.float(c.a)
  }

  setStencilReference(reference: number): void {
    const s = this.out()
    if (!s) return
    s.word(OP.SET_STENCIL_REF)
    s.word(reference)
  }

  beginOcclusionQuery(queryIndex: number): void {
    const s = this.out()
    if (!s) return
    s.word(OP.BEGIN_OCCLUSION)
    s.word(queryIndex)
  }

  endOcclusionQuery(): void {
    this.out()?.word(OP.END_OCCLUSION)
  }

  executeBundles(bundles: Iterable<GPURenderBundle>): void {
    const s = this.out()
    if (!s) return
    for (const bundle of bundles) {
      if (!(bundle instanceof GPURenderBundle)) throw new TypeError('executeBundles() expects GPURenderBundle objects')
      s.append(bundle.words, bundle.refs, bundle.strings)
    }
  }

  end(): void {
    const host = this.host
    if (!host) return
    host.stream.word(OP.END_PASS)
    this.host = null
    host.endPass()
  }
}

export class GPUComputePassEncoder {
  label: string
  /** @internal */
  private host: EncoderHost | null

  /** @internal */
  constructor(host: EncoderHost, label?: string) {
    this.label = label ?? ''
    this.host = host
  }

  setPipeline(pipeline: GPUObjectBase): void {
    const s = this.host?.stream
    if (!s) return
    s.word(OP.SET_PIPELINE)
    s.word(idOf(pipeline, 'GPUComputePipeline'))
    s.ref(pipeline)
  }

  setBindGroup(
    index: number,
    bindGroup: GPUObjectBase | null,
    offsets?: Iterable<number> | Uint32Array,
    dynamicOffsetsDataStart?: number,
    dynamicOffsetsDataLength?: number,
  ): void {
    const s = this.host?.stream
    if (!s) return
    const list = dynamicOffsets(offsets, dynamicOffsetsDataStart, dynamicOffsetsDataLength)
    s.word(OP.SET_BIND_GROUP)
    s.word(index)
    s.word(bindGroup === null || bindGroup === undefined ? NONE : idOf(bindGroup, 'GPUBindGroup'))
    s.word(list.length)
    for (let i = 0; i < list.length; i++) s.word(list[i])
    if (bindGroup) s.ref(bindGroup)
  }

  dispatchWorkgroups(x: number, y = 1, z = 1): void {
    const s = this.host?.stream
    if (!s) return
    s.reserve(4)
    s.word(OP.DISPATCH)
    s.word(x)
    s.word(y)
    s.word(z)
  }

  dispatchWorkgroupsIndirect(indirectBuffer: GPUObjectBase, indirectOffset: number): void {
    const s = this.host?.stream
    if (!s) return
    s.word(OP.DISPATCH_INDIRECT)
    s.word(idOf(indirectBuffer, 'GPUBuffer'))
    s.u64(indirectOffset)
    s.ref(indirectBuffer)
  }

  pushDebugGroup(groupLabel: string): void {
    const s = this.host?.stream
    if (!s) return
    s.word(OP.PUSH_DEBUG_GROUP)
    s.word(s.string(groupLabel))
  }

  popDebugGroup(): void {
    this.host?.stream.word(OP.POP_DEBUG_GROUP)
  }

  insertDebugMarker(markerLabel: string): void {
    const s = this.host?.stream
    if (!s) return
    s.word(OP.INSERT_DEBUG_MARKER)
    s.word(s.string(markerLabel))
  }

  end(): void {
    const host = this.host
    if (!host) return
    host.stream.word(OP.END_PASS)
    this.host = null
    host.endPass()
  }
}

export class GPURenderBundle {
  label: string
  /** @internal */
  readonly words: Uint32Array
  /** @internal */
  readonly refs: unknown[]
  /** @internal */
  readonly strings: string[]

  /** @internal */
  constructor(words: Uint32Array, refs: unknown[], strings: string[], label?: string) {
    this.words = words
    this.refs = refs
    this.strings = strings
    this.label = label ?? ''
  }
}

export class GPURenderBundleEncoder extends RenderCommands {
  /** @internal */
  private stream: Stream | null = new Stream()

  /** @internal */
  constructor(label?: string) {
    super(label)
  }

  /** @internal */
  protected out(): Stream | null {
    return this.stream
  }

  finish(descriptor: { label?: string } = {}): GPURenderBundle {
    const stream = this.stream
    if (!stream) throw new DOMException('GPURenderBundleEncoder is already finished', 'InvalidStateError')
    this.stream = null
    const bundle = new GPURenderBundle(stream.view().slice(), stream.refs, stream.strings, descriptor.label)
    stream.recycle()
    return bundle
  }
}

export { ID }
