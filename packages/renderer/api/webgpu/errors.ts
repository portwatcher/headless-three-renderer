// WebGPU error and info objects, plus helpers that turn native error strings into
// the exception types the WebGPU specification requires.

export const GPUBufferUsage = Object.freeze({
  MAP_READ: 0x0001,
  MAP_WRITE: 0x0002,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  INDEX: 0x0010,
  VERTEX: 0x0020,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
  INDIRECT: 0x0100,
  QUERY_RESOLVE: 0x0200,
})

export const GPUTextureUsage = Object.freeze({
  COPY_SRC: 0x01,
  COPY_DST: 0x02,
  TEXTURE_BINDING: 0x04,
  STORAGE_BINDING: 0x08,
  RENDER_ATTACHMENT: 0x10,
})

export const GPUShaderStage = Object.freeze({ VERTEX: 0x1, FRAGMENT: 0x2, COMPUTE: 0x4 })
export const GPUMapMode = Object.freeze({ READ: 0x0001, WRITE: 0x0002 })
export const GPUColorWrite = Object.freeze({ RED: 0x1, GREEN: 0x2, BLUE: 0x4, ALPHA: 0x8, ALL: 0xf })

export class GPUError {
  readonly message: string
  constructor(message = '') {
    this.message = String(message)
  }
}

export class GPUValidationError extends GPUError {}
export class GPUOutOfMemoryError extends GPUError {}
export class GPUInternalError extends GPUError {}

export type GPUErrorKind = 'validation' | 'out-of-memory' | 'internal'

export function makeError(kind: GPUErrorKind, message: string): GPUError {
  if (kind === 'out-of-memory') return new GPUOutOfMemoryError(message)
  if (kind === 'internal') return new GPUInternalError(message)
  return new GPUValidationError(message)
}

export class GPUPipelineError extends Error {
  readonly reason: 'validation' | 'internal'
  constructor(message = '', options: { reason?: 'validation' | 'internal' } = {}) {
    super(message)
    this.name = 'GPUPipelineError'
    this.reason = options.reason ?? 'validation'
  }
}

export class GPUUncapturedErrorEvent extends Event {
  readonly error: GPUError
  constructor(type: string, init: { error: GPUError }) {
    super(type)
    this.error = init.error
  }
}

export class GPUDeviceLostInfo {
  readonly reason: 'unknown' | 'destroyed'
  readonly message: string
  constructor(reason: 'unknown' | 'destroyed', message: string) {
    this.reason = reason
    this.message = message
  }
}

export class GPUCompilationMessage {
  readonly message: string
  readonly type: 'error' | 'warning' | 'info'
  readonly lineNum: number
  readonly linePos: number
  readonly offset: number
  readonly length: number
  constructor(raw: { message: string; type: 'error' | 'warning' | 'info'; lineNum: number; linePos: number; offset: number; length: number }) {
    this.message = raw.message
    this.type = raw.type
    this.lineNum = raw.lineNum
    this.linePos = raw.linePos
    this.offset = raw.offset
    this.length = raw.length
  }
}

export class GPUCompilationInfo {
  readonly messages: readonly GPUCompilationMessage[]
  constructor(messages: GPUCompilationMessage[]) {
    this.messages = Object.freeze(messages)
  }
}

export function domException(message: string, name: string): Error {
  return new DOMException(message, name)
}

/** Native errors are `"Kind: message"`; map them to the WebGPU exception types. */
export function rethrow(error: unknown): never {
  const text = String((error as Error)?.message ?? error)
  const match = /^(TypeError|RangeError|OperationError|InvalidStateError|AbortError): ?([\s\S]*)$/.exec(text)
  if (!match) throw error
  if (match[1] === 'TypeError') throw new TypeError(match[2])
  if (match[1] === 'RangeError') throw new RangeError(match[2])
  throw domException(match[2], match[1])
}

/** Runs a native call and converts its error strings. */
export function call<T>(fn: () => T): T {
  try {
    return fn()
  } catch (error) {
    rethrow(error)
  }
}
