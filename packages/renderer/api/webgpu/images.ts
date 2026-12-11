// Image sources for copyExternalImageToTexture in Node.js: a headless ImageBitmap
// (decoded RGBA8), createImageBitmap(), ImageData-like objects, headless canvases,
// and preparation of textures that this package's loaders filled with encoded bytes.

import { N } from './native'

const CANVAS_PIXELS = Symbol.for('headless-three.webgpu.canvasPixels')

/** Decoded RGBA8 pixels, top row first. Installed as the global `ImageBitmap`. */
export class ImageBitmap {
  readonly width: number
  readonly height: number
  /** @internal */
  data: Uint8Array
  /** @internal */
  readonly premultiplied: boolean

  /** @internal */
  constructor(width: number, height: number, data: Uint8Array, premultiplied = false) {
    this.width = width
    this.height = height
    this.data = data
    this.premultiplied = premultiplied
  }

  close(): void {
    this.data = new Uint8Array(0)
  }
}

export interface ExternalPixels {
  data: Uint8Array
  width: number
  height: number
  premultiplied: boolean
}

function isEncoded(value: unknown): value is ArrayBuffer | ArrayBufferView {
  return value instanceof ArrayBuffer || ArrayBuffer.isView(value)
}

function toBuffer(value: ArrayBuffer | ArrayBufferView): Buffer {
  if (value instanceof ArrayBuffer) return Buffer.from(value)
  return Buffer.from(value.buffer, value.byteOffset, value.byteLength)
}

/** Decodes PNG, JPEG or WebP bytes into an ImageBitmap (synchronously). */
export function decodeImageBitmap(bytes: ArrayBuffer | ArrayBufferView): ImageBitmap {
  const decoded = N.decodeImage(toBuffer(bytes))
  const data = new Uint8Array(decoded.data.buffer, decoded.data.byteOffset, decoded.data.byteLength)
  return new ImageBitmap(decoded.width, decoded.height, data)
}

function isImageDataLike(value: any): value is { data: ArrayBufferView; width: number; height: number } {
  return (
    value !== null &&
    typeof value === 'object' &&
    ArrayBuffer.isView(value.data) &&
    typeof value.width === 'number' &&
    typeof value.height === 'number' &&
    value.data.byteLength >= value.width * value.height * 4
  )
}

/** Pixels of every source kind that copyExternalImageToTexture accepts here. */
export function externalImagePixels(source: any): ExternalPixels {
  if (source instanceof ImageBitmap) {
    return { data: source.data, width: source.width, height: source.height, premultiplied: source.premultiplied }
  }
  if (source && typeof source[CANVAS_PIXELS] === 'function') {
    return source[CANVAS_PIXELS]()
  }
  if (source && source.canvas && typeof source.canvas[CANVAS_PIXELS] === 'function') {
    return source.canvas[CANVAS_PIXELS]()
  }
  if (isImageDataLike(source)) {
    const data = source.data
    return {
      data: new Uint8Array(data.buffer, data.byteOffset, source.width * source.height * 4),
      width: source.width,
      height: source.height,
      premultiplied: false,
    }
  }
  if (isEncoded(source)) {
    const bitmap = decodeImageBitmap(source)
    return { data: bitmap.data, width: bitmap.width, height: bitmap.height, premultiplied: false }
  }
  throw new TypeError(
    'copyExternalImageToTexture(): unsupported source. In Node.js give an ImageBitmap (createImageBitmap()), ' +
      'an ImageData-like { data, width, height } with RGBA8 data, a HeadlessCanvas, or encoded PNG/JPEG/WebP bytes.',
  )
}

function flipRows(data: Uint8Array, width: number, height: number): Uint8Array {
  const row = width * 4
  const out = new Uint8Array(row * height)
  for (let y = 0; y < height; y++) out.set(data.subarray(y * row, (y + 1) * row), (height - 1 - y) * row)
  return out
}

function crop(pixels: ExternalPixels, x: number, y: number, width: number, height: number): ExternalPixels {
  if (x === 0 && y === 0 && width === pixels.width && height === pixels.height) return pixels
  const out = new Uint8Array(width * height * 4)
  for (let row = 0; row < height; row++) {
    const sy = y + row
    if (sy < 0 || sy >= pixels.height) continue
    for (let col = 0; col < width; col++) {
      const sx = x + col
      if (sx < 0 || sx >= pixels.width) continue
      const from = (sy * pixels.width + sx) * 4
      out.set(pixels.data.subarray(from, from + 4), (row * width + col) * 4)
    }
  }
  return { ...pixels, data: out, width, height }
}

export interface ImageBitmapOptions {
  imageOrientation?: 'from-image' | 'flipY' | 'none'
  premultiplyAlpha?: 'none' | 'premultiply' | 'default'
  colorSpaceConversion?: 'none' | 'default'
  resizeWidth?: number
  resizeHeight?: number
}

/**
 * `createImageBitmap()` for Node.js. Accepts a Blob, encoded PNG/JPEG/WebP bytes
 * (ArrayBuffer, typed array or Buffer), an ImageBitmap, an ImageData-like object or
 * a HeadlessCanvas. Resizing is not supported.
 */
export async function createImageBitmap(source: any, ...rest: any[]): Promise<ImageBitmap> {
  let options: ImageBitmapOptions = {}
  let rect: [number, number, number, number] | null = null
  if (rest.length >= 4) {
    rect = [rest[0], rest[1], rest[2], rest[3]]
    options = rest[4] ?? {}
  } else if (rest.length > 0) {
    options = rest[0] ?? {}
  }
  if (options.resizeWidth !== undefined || options.resizeHeight !== undefined) {
    throw new TypeError('createImageBitmap(): resizeWidth/resizeHeight are not supported in Node.js')
  }
  let pixels: ExternalPixels
  if (source && typeof source.arrayBuffer === 'function' && !(source instanceof ImageBitmap)) {
    const bitmap = decodeImageBitmap(new Uint8Array(await source.arrayBuffer()))
    pixels = { data: bitmap.data, width: bitmap.width, height: bitmap.height, premultiplied: false }
  } else {
    const found = externalImagePixels(source)
    pixels = { ...found, data: new Uint8Array(found.data) }
  }
  if (rect) pixels = crop(pixels, rect[0], rect[1], rect[2], rect[3])
  let data = pixels.data
  if (options.imageOrientation === 'flipY') data = flipRows(data, pixels.width, pixels.height)
  let premultiplied = pixels.premultiplied
  if (options.premultiplyAlpha === 'premultiply' && !premultiplied) {
    data = data === pixels.data ? new Uint8Array(data) : data
    for (let i = 0; i < data.length; i += 4) {
      const alpha = data[i + 3] / 255
      data[i] = Math.round(data[i] * alpha)
      data[i + 1] = Math.round(data[i + 1] * alpha)
      data[i + 2] = Math.round(data[i + 2] * alpha)
    }
    premultiplied = true
  }
  return new ImageBitmap(pixels.width, pixels.height, data, premultiplied)
}

const TEXTURE_KEYS_SKIP = new Set(['envMap'])

function decodeTextureImage(texture: any): boolean {
  const image = texture.image
  if (!isEncoded(image) || isImageDataLike(image)) return false
  const bitmap = decodeImageBitmap(image)
  texture.image = bitmap
  if (texture.source && texture.source.data === image) texture.source.data = bitmap
  texture.needsUpdate = true
  return true
}

/**
 * Replaces encoded image bytes (how this package's Node loaders store glTF and VRM
 * images for the scene renderer) with decoded ImageBitmaps, so that three's
 * WebGPURenderer sizes and uploads the textures. Returns the number of textures.
 */
export function prepareTextureImages(root: any): number {
  const seen = new Set<unknown>()
  let count = 0
  const visitTexture = (texture: any) => {
    if (!texture?.isTexture || seen.has(texture)) return
    seen.add(texture)
    if (decodeTextureImage(texture)) count++
  }
  const visitMaterial = (material: any) => {
    if (!material || seen.has(material)) return
    seen.add(material)
    for (const key of Object.keys(material)) {
      if (TEXTURE_KEYS_SKIP.has(key) && !material[key]?.isTexture) continue
      const value = material[key]
      if (value?.isTexture) visitTexture(value)
      else if (value?.isUniform === undefined && value?.value?.isTexture) visitTexture(value.value)
    }
    const uniforms = material.uniforms
    if (uniforms && typeof uniforms === 'object') {
      for (const uniform of Object.values(uniforms) as any[]) if (uniform?.value?.isTexture) visitTexture(uniform.value)
    }
  }
  const visit = (object: any) => {
    if (object.material) for (const material of Array.isArray(object.material) ? object.material : [object.material]) visitMaterial(material)
    if (object.background?.isTexture) visitTexture(object.background)
    if (object.environment?.isTexture) visitTexture(object.environment)
  }
  if (typeof root?.traverse === 'function') root.traverse(visit)
  else visit(root)
  return count
}

export { CANVAS_PIXELS }
