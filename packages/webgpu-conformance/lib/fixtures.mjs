// Asset loading for the acceptance scenes. Assets are the renderer package's
// committed fixtures (see docs/gltf-sample-assets.md for their licences).
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

export const FIXTURES = fileURLToPath(new URL('../../renderer/test/fixtures/', import.meta.url))

// Node's fetch() cannot read file:// URLs; three's GLTFLoader and ImageBitmapLoader fetch them.
export function installFileFetch() {
  if (globalThis.fetch.__fileFetch) return
  const original = globalThis.fetch
  const fileFetch = async (input, init) => {
    const url = typeof input === 'string' ? input : input.url
    if (url.startsWith('file:')) return new Response(fs.readFileSync(new URL(url)), { status: 200 })
    return original(input, init)
  }
  fileFetch.__fileFetch = true
  globalThis.fetch = fileFetch
}

export async function loadGltf(THREE, file, configure) {
  installFileFetch()
  const { GLTFLoader } = await import('three/addons/loaders/GLTFLoader.js')
  const loader = new GLTFLoader()
  configure?.(loader)
  return loader.loadAsync(pathToFileURL(path.resolve(FIXTURES, file)).href)
}

export async function loadImageTexture(THREE, file, { colorSpace = THREE.SRGBColorSpace, flipY = true } = {}) {
  const bytes = fs.readFileSync(path.resolve(FIXTURES, file))
  const bitmap = await createImageBitmap(new Blob([bytes]), { imageOrientation: 'none', premultiplyAlpha: 'none', colorSpaceConversion: 'none' })
  const texture = new THREE.Texture(bitmap)
  texture.colorSpace = colorSpace
  texture.flipY = flipY
  texture.needsUpdate = true
  return texture
}
