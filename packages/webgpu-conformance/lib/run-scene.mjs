// Renders one acceptance scene with three's WebGPURenderer, unchanged, on the
// environment's navigator.gpu, and returns its frames as RGBA8.
import { selectThreeRelease } from './three-release.mjs'

export const SCENES = ['a-lit-shadow', 'b-skin-morph', 'c-custom-tsl', 'd-rtt-post', 'e-compute', 'f-vrm-mtoon']

export async function loadThree(release) {
  const selected = selectThreeRelease(release)
  const THREE = await import('three/webgpu')
  const TSL = await import('three/tsl')
  if (`r${THREE.REVISION}` !== selected) throw new Error(`loaded three r${THREE.REVISION}, expected ${selected}`)
  return { THREE, TSL, release: selected }
}

export function advanceNodeFrame(renderer) {
  renderer._nodes?.nodeFrame?.update()
}

export async function runScene(env, three, sceneName, { pixelRatio = 1, onError } = {}) {
  const scene = await import(`../scenes/${sceneName}.mjs`)
  const built = await scene.createScene(three)
  const canvas = env.createCanvas(scene.width, scene.height)
  const renderer = new three.THREE.WebGPURenderer({ canvas, antialias: false })
  await renderer.init()
  const device = renderer.backend.device
  const errors = []
  device.addEventListener?.('uncapturederror', (event) => {
    errors.push(event.error.message)
    onError?.(event.error)
  })
  renderer.setPixelRatio(pixelRatio)
  renderer.setSize(scene.width, scene.height, false)
  built.configureRenderer?.(renderer)
  const frames = []
  for (let index = 0; index < scene.frames; index++) {
    built.beforeFrame?.(index)
    // three r180 starts a node frame (skinning bone matrices) only in its own
    // requestAnimationFrame loop; outside it, start one before each new pose.
    advanceNodeFrame(renderer)
    if (built.renderFrame) await built.renderFrame(renderer)
    else renderer.render(built.scene, built.camera)
    frames.push(await env.readFrame(canvas))
  }
  const check = built.check ? await built.check(renderer) : null
  renderer.dispose()
  return { frames, check, errors, scene }
}
