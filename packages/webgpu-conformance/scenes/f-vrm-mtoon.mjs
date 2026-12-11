// (f) A VRM (Seed-san, VRM 1.0) with MToonNodeMaterial from @pixiv/three-vrm/nodes 3.4.4,
// posed, with an expression (morph targets on a skinned mesh) and outlines.
import { loadGltf } from '../lib/fixtures.mjs'

export const name = 'f-vrm-mtoon'
export const width = 512
export const height = 640
export const frames = 1

export async function createScene({ THREE }) {
  const { VRMLoaderPlugin, MToonMaterialLoaderPlugin, VRMUtils } = await import('@pixiv/three-vrm')
  const { MToonNodeMaterial } = await import('@pixiv/three-vrm/nodes')

  const gltf = await loadGltf(THREE, 'vrm-specification/Seed-san/vrm/Seed-san.vrm', (loader) => {
    loader.register((parser) => {
      const mtoonMaterialPlugin = new MToonMaterialLoaderPlugin(parser, { materialType: MToonNodeMaterial })
      return new VRMLoaderPlugin(parser, { mtoonMaterialPlugin })
    })
  })
  const vrm = gltf.userData.vrm
  VRMUtils.rotateVRM0(vrm)

  const scene = new THREE.Scene()
  scene.background = new THREE.Color(0x3a4452)
  scene.add(vrm.scene)

  const humanoid = vrm.humanoid
  const set = (bone, x, y, z) => {
    const node = humanoid.getNormalizedBoneNode(bone)
    if (node) node.rotation.set(x, y, z)
  }
  set('leftUpperArm', 0, 0, -1.15)
  set('rightUpperArm', 0, 0, 1.15)
  set('leftLowerArm', 0, -0.35, 0)
  set('rightLowerArm', 0, 0.35, 0)
  set('neck', 0.05, 0.15, 0)
  vrm.expressionManager?.setValue('happy', 0.8)
  vrm.update(0)

  const head = humanoid.getNormalizedBoneNode('head')
  head.updateWorldMatrix(true, false)
  const headPos = new THREE.Vector3().setFromMatrixPosition(head.matrixWorld)

  const camera = new THREE.PerspectiveCamera(30, width / height, 0.05, 20)
  camera.position.set(0.0, headPos.y - 0.05, 1.25)
  camera.lookAt(0, headPos.y - 0.12, 0)

  scene.add(new THREE.AmbientLight(0xffffff, 0.6))
  const sun = new THREE.DirectionalLight(0xffffff, 2.2)
  sun.position.set(0.6, 1.5, 1.5)
  scene.add(sun)

  return {
    scene,
    camera,
    vrm,
    configureRenderer(renderer) {
      renderer.toneMapping = THREE.NoToneMapping
    },
  }
}
