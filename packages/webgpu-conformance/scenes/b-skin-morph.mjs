// (b) Skinned glTF (CesiumMan, textured, own animation) plus a morph-target glTF
// (AnimatedMorphCube, own animation), animated over several frames.
import { loadGltf } from '../lib/fixtures.mjs'

export const name = 'b-skin-morph'
export const width = 512
export const height = 512
export const frames = 4

export async function createScene({ THREE }) {
  const scene = new THREE.Scene()
  scene.background = new THREE.Color(0x1d2026)

  const camera = new THREE.PerspectiveCamera(40, width / height, 0.05, 50)
  camera.position.set(0.25, 1.0, 2.9)
  camera.lookAt(0.25, 0.72, 0)

  const man = await loadGltf(THREE, 'gltf-sample-assets/CesiumMan/glTF/CesiumMan.gltf')
  man.scene.position.set(-0.35, 0, 0)
  man.scene.rotation.y = -0.7
  scene.add(man.scene)

  const cube = await loadGltf(THREE, 'gltf-sample-assets/AnimatedMorphCube/glTF/AnimatedMorphCube.gltf')
  cube.scene.scale.setScalar(0.22)
  cube.scene.position.set(0.85, 0.8, 0)
  cube.scene.rotation.set(0.4, -0.6, 0)
  cube.scene.traverse((o) => {
    if (o.isMesh) {
      o.material = new THREE.MeshStandardNodeMaterial({ color: 0x7fb069, roughness: 0.4, metalness: 0.2 })
    }
  })
  scene.add(cube.scene)

  scene.add(new THREE.AmbientLight(0xffffff, 0.5))
  const sun = new THREE.DirectionalLight(0xffffff, 2.5)
  sun.position.set(1, 2, 3)
  scene.add(sun)

  const mixers = [man, cube].map((gltf) => {
    const mixer = new THREE.AnimationMixer(gltf.scene)
    for (const clip of gltf.animations) mixer.clipAction(clip).play()
    return { mixer, duration: Math.max(...gltf.animations.map((clip) => clip.duration)) }
  })

  return {
    scene,
    camera,
    configureRenderer(renderer) {
      renderer.toneMapping = THREE.NoToneMapping
    },
    beforeFrame(index) {
      // Deterministic times: 0, 1/4, 2/4 and 3/4 of each clip, plus 0.1 s.
      for (const { mixer, duration } of mixers) mixer.setTime(0.1 + (index / frames) * duration)
    },
  }
}
