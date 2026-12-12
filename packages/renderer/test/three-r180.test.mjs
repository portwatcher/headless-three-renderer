// three.js r180 compatibility. The peer range is three >= 0.150.0 and r180 stays in use,
// so the package must load and render with it, although its shading follows r187. A
// resolve hook maps `three` and its subpaths to the three-r180 alias for this process,
// also for the package's own loading of three and for @pixiv/three-vrm.
import assert from 'node:assert/strict'
import { createRequire, registerHooks } from 'node:module'
import test from 'node:test'
import { fileURLToPath } from 'node:url'

const parentURL = new URL('../package.json', import.meta.url).href
registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier === 'three' || specifier.startsWith('three/')) {
      return nextResolve(`three-r180${specifier.slice('three'.length)}`, { ...context, parentURL })
    }
    return nextResolve(specifier, context)
  },
})

const require = createRequire(import.meta.url)
const THREE = await import('three')
const { render, loadGltfFromFile, loadVrmFromFile } = require('../dist/index.js')
const fixture = (relative) => fileURLToPath(new URL(`./fixtures/${relative}`, import.meta.url))
const WIDTH = 64
const HEIGHT = 48

function renderRgba(scene, camera) {
  const pixels = render(scene, camera, { width: WIDTH, height: HEIGHT, format: 'rgba' })
  assert.equal(pixels.length, WIDTH * HEIGHT * 4)
  return pixels
}

function pixel(pixels, x, y) {
  const i = (y * WIDTH + x) * 4
  return [pixels[i], pixels[i + 1], pixels[i + 2]]
}

function differsFromBackground(pixels) {
  const background = pixel(pixels, 0, 0)
  let count = 0
  for (let i = 0; i < pixels.length; i += 4) {
    if (Math.abs(pixels[i] - background[0]) + Math.abs(pixels[i + 1] - background[1]) + Math.abs(pixels[i + 2] - background[2]) > 6) count++
  }
  return count
}

function camera() {
  const value = new THREE.PerspectiveCamera(45, WIDTH / HEIGHT, 0.1, 100)
  value.position.set(0, 1.2, 4)
  value.lookAt(0, 0.5, 0)
  return value
}

test('three resolves to r180 in this process, also for require()', () => {
  assert.equal(THREE.REVISION, '180')
  assert.equal(require('three').REVISION, '180')
})

test('r180 scene with PBR, Lambert, Phong, Toon, an environment and a shadow renders', () => {
  const scene = new THREE.Scene()
  scene.background = new THREE.Color(0x101418)
  const data = new Float32Array(64 * 32 * 4)
  for (let y = 0; y < 32; y++) {
    for (let x = 0; x < 64; x++) {
      const i = (y * 64 + x) * 4
      data.set([0.2 + y / 40, 0.3, 0.5 - y / 80, 1], i)
    }
  }
  const environment = new THREE.DataTexture(data, 64, 32, THREE.RGBAFormat, THREE.FloatType)
  environment.mapping = THREE.EquirectangularReflectionMapping
  environment.needsUpdate = true
  scene.environment = environment
  const light = new THREE.DirectionalLight(0xffffff, 2)
  light.position.set(2, 4, 3)
  light.castShadow = true
  scene.add(light)
  const materials = [
    new THREE.MeshStandardMaterial({ color: 0xcc8844, metalness: 0.4, roughness: 0.35 }),
    new THREE.MeshPhysicalMaterial({ color: 0x4488cc, clearcoat: 1, sheen: 0.5, sheenColor: 0xffffff }),
    new THREE.MeshLambertMaterial({ color: 0x88cc44 }),
    new THREE.MeshPhongMaterial({ color: 0xcc44aa, shininess: 60 }),
    new THREE.MeshToonMaterial({ color: 0x44ccaa }),
  ]
  materials.forEach((material, index) => {
    const mesh = new THREE.Mesh(new THREE.SphereGeometry(0.3, 24, 16), material)
    mesh.position.set(index * 0.7 - 1.4, 0.5, 0)
    mesh.castShadow = true
    scene.add(mesh)
  })
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(6, 6), new THREE.MeshStandardMaterial({ color: 0x808080 }))
  floor.rotation.x = -Math.PI / 2
  floor.receiveShadow = true
  scene.add(floor)
  const pixels = renderRgba(scene, camera())
  assert.ok(differsFromBackground(pixels) > WIDTH * HEIGHT * 0.3, 'the spheres and the floor are drawn')
})

test('r180 glTF with a texture loads and renders', async () => {
  const gltf = await loadGltfFromFile(fixture('gltf-sample-assets/BoxTextured/glTF/BoxTextured.gltf'))
  const scene = new THREE.Scene()
  scene.add(new THREE.AmbientLight(0xffffff, 1))
  scene.add(gltf.scene)
  const pixels = renderRgba(scene, camera())
  assert.ok(differsFromBackground(pixels) > 100, 'the box is drawn')
})

test('r180 VRM with MToon loads and renders', async () => {
  const gltf = await loadVrmFromFile(fixture('vrm-specification/Seed-san/vrm/Seed-san.vrm'))
  const vrm = gltf.userData.vrm
  assert.ok(vrm, 'the VRM loader plugin ran')
  const scene = new THREE.Scene()
  scene.add(new THREE.DirectionalLight(0xffffff, Math.PI))
  scene.add(vrm.scene)
  vrm.update(0)
  const view = new THREE.PerspectiveCamera(30, WIDTH / HEIGHT, 0.1, 20)
  view.position.set(0, 1.3, -2.5)
  view.lookAt(0, 1.2, 0)
  const pixels = renderRgba(scene, view)
  assert.ok(differsFromBackground(pixels) > 200, 'the character is drawn')
})
