// The implementation under test: @headless-three/renderer/webgpu.
import { HeadlessCanvas, installWebGPUGlobals } from '@headless-three/renderer/webgpu'

export const name = 'ours'

export function install() {
  installWebGPUGlobals()
}

export function createCanvas(width, height) {
  return new HeadlessCanvas(width, height)
}

export async function readFrame(canvas) {
  return canvas.readPixels()
}
