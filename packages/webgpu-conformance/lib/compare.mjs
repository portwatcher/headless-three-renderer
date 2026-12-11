// Pixel metrics: per pixel d = max over RGB of |a - b|; statistics over the pixels
// of the figure (pixels whose colour differs from the reference's top-left
// background colour by more than 3 in either image), or over all pixels.
import { decodeImage, encodePng } from '@headless-three/renderer/native.js'
import fs from 'node:fs'

export function readPng(file) {
  const decoded = decodeImage(fs.readFileSync(file))
  return { width: decoded.width, height: decoded.height, data: new Uint8Array(decoded.data.buffer, decoded.data.byteOffset, decoded.data.byteLength) }
}

export function writePng(file, frame) {
  fs.writeFileSync(file, encodePng(Buffer.from(frame.data.buffer, frame.data.byteOffset, frame.data.byteLength), frame.width, frame.height))
}

export function compareFrames(reference, actual, { allPixels = false } = {}) {
  if (reference.width !== actual.width || reference.height !== actual.height) {
    throw new Error(`size ${actual.width}x${actual.height} differs from the reference ${reference.width}x${reference.height}`)
  }
  const a = reference.data
  const b = actual.data
  const bg = [a[0], a[1], a[2]]
  const histogram = new Uint32Array(256)
  let pixels = 0
  let sum = 0
  for (let i = 0; i < a.length; i += 4) {
    if (!allPixels) {
      const inA = Math.max(Math.abs(a[i] - bg[0]), Math.abs(a[i + 1] - bg[1]), Math.abs(a[i + 2] - bg[2])) > 3
      const inB = Math.max(Math.abs(b[i] - bg[0]), Math.abs(b[i + 1] - bg[1]), Math.abs(b[i + 2] - bg[2])) > 3
      if (!inA && !inB) continue
    }
    const d = Math.max(Math.abs(a[i] - b[i]), Math.abs(a[i + 1] - b[i + 1]), Math.abs(a[i + 2] - b[i + 2]))
    histogram[d]++
    sum += d
    pixels++
  }
  let p99 = 0
  let max = 0
  let cumulative = 0
  const target = pixels * 0.99
  for (let d = 0; d < 256; d++) {
    if (histogram[d] === 0) continue
    if (cumulative < target && cumulative + histogram[d] >= target) p99 = d
    cumulative += histogram[d]
    max = d
  }
  return { pixels, mean: pixels ? sum / pixels : 0, p99, max }
}
