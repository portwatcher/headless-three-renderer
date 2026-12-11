// (a) Lit meshes with MeshStandardNodeMaterial, image and data textures, a directional shadow.
import { loadImageTexture } from '../lib/fixtures.mjs'

export const name = 'a-lit-shadow'
export const width = 640
export const height = 400
export const frames = 2

export async function createScene({ THREE }) {
  const scene = new THREE.Scene()
  scene.background = new THREE.Color(0x202428)

  const camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 50)
  camera.position.set(3.2, 2.6, 4.4)
  camera.lookAt(0, 0.4, 0)

  const logo = await loadImageTexture(THREE, 'gltf-sample-assets/BoxTextured/glTF/CesiumLogoFlat.png')
  logo.wrapS = logo.wrapT = THREE.RepeatWrapping

  // Checker data texture (writeTexture path).
  const size = 64
  const data = new Uint8Array(size * size * 4)
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const on = ((x >> 3) + (y >> 3)) % 2 === 0
      const i = (y * size + x) * 4
      data[i] = on ? 210 : 70
      data[i + 1] = on ? 205 : 90
      data[i + 2] = on ? 190 : 120
      data[i + 3] = 255
    }
  }
  const checker = new THREE.DataTexture(data, size, size, THREE.RGBAFormat)
  checker.colorSpace = THREE.SRGBColorSpace
  checker.wrapS = checker.wrapT = THREE.RepeatWrapping
  checker.repeat.set(4, 4)
  checker.magFilter = THREE.NearestFilter
  checker.generateMipmaps = true
  checker.minFilter = THREE.LinearMipmapLinearFilter
  checker.needsUpdate = true

  const ground = new THREE.Mesh(
    new THREE.PlaneGeometry(8, 8),
    new THREE.MeshStandardNodeMaterial({ map: checker, roughness: 0.85, metalness: 0 }),
  )
  ground.rotation.x = -Math.PI / 2
  ground.receiveShadow = true
  scene.add(ground)

  const box = new THREE.Mesh(
    new THREE.BoxGeometry(1, 1, 1),
    new THREE.MeshStandardNodeMaterial({ map: logo, roughness: 0.45, metalness: 0.1 }),
  )
  box.position.set(-0.8, 0.5, 0)
  box.rotation.y = 0.5
  box.castShadow = true
  box.receiveShadow = true
  scene.add(box)

  const sphere = new THREE.Mesh(
    new THREE.SphereGeometry(0.55, 48, 24),
    new THREE.MeshStandardNodeMaterial({ color: 0xd05a3c, roughness: 0.3, metalness: 0.6 }),
  )
  sphere.position.set(0.9, 0.55, 0.3)
  sphere.castShadow = true
  scene.add(sphere)

  const torus = new THREE.Mesh(
    new THREE.TorusKnotGeometry(0.28, 0.09, 96, 12),
    new THREE.MeshStandardNodeMaterial({ color: 0x4f8fd8, roughness: 0.55, metalness: 0.0, emissive: 0x081830 }),
  )
  torus.position.set(0.1, 0.45, -1.1)
  torus.castShadow = true
  scene.add(torus)

  scene.add(new THREE.HemisphereLight(0xbfd4ff, 0x40342a, 0.6))
  const sun = new THREE.DirectionalLight(0xffffff, 2.4)
  sun.position.set(-2.5, 5, 2.5)
  sun.castShadow = true
  sun.shadow.mapSize.set(1024, 1024)
  sun.shadow.camera.left = -4
  sun.shadow.camera.right = 4
  sun.shadow.camera.top = 4
  sun.shadow.camera.bottom = -4
  sun.shadow.camera.near = 0.5
  sun.shadow.camera.far = 15
  sun.shadow.bias = -0.0005
  scene.add(sun)
  const point = new THREE.PointLight(0xffa060, 3, 6, 2)
  point.position.set(-1.5, 1.6, 1.4)
  scene.add(point)

  return {
    scene,
    camera,
    configureRenderer(renderer) {
      renderer.shadowMap.enabled = true
      renderer.shadowMap.type = THREE.PCFShadowMap
      renderer.toneMapping = THREE.NoToneMapping
    },
  }
}
