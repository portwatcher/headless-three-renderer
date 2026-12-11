// (c) A custom TSL material: vertex displacement, procedural colour with Fn/If/Loop,
// a uniform, a TSL noise function, and a lit node material with a custom normal.
export const name = 'c-custom-tsl'
export const width = 512
export const height = 384
export const frames = 1

export async function createScene({ THREE, TSL }) {
  const { Fn, If, Loop, float, vec2, vec3, vec4, uv, uniform, sin, cos, mix, smoothstep, fract, floor, positionLocal, normalLocal, mx_noise_float, color, abs, length, step, select } = TSL

  const scene = new THREE.Scene()
  scene.background = new THREE.Color(0x101418)
  const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 30)
  camera.position.set(0, 0.6, 4.2)
  camera.lookAt(0, 0.1, 0)

  const phase = uniform(0.7)
  const stripes = uniform(6)

  // Unlit procedural plane with a loop and branches.
  const proceduralColor = Fn(() => {
    const p = uv().mul(2).sub(1).toVar()
    const acc = float(0).toVar()
    Loop(5, ({ i }) => {
      const k = float(i).add(1)
      acc.addAssign(sin(p.x.mul(k).mul(stripes).add(phase.mul(k))).mul(cos(p.y.mul(k).mul(3))).div(k))
    })
    const base = mix(color(0x1b4965), color(0xf4a259), smoothstep(-0.6, 0.6, acc))
    const out = vec3(base).toVar()
    If(length(p).greaterThan(0.85), () => {
      out.assign(out.mul(0.35))
    })
    const cell = fract(uv().mul(8))
    const grid = step(0.94, cell.x).max(step(0.94, cell.y))
    out.assign(mix(out, vec3(1, 1, 1), grid.mul(0.25)))
    return vec4(out, 1)
  })

  const plane = new THREE.Mesh(new THREE.PlaneGeometry(1.8, 1.8, 1, 1), new THREE.MeshBasicNodeMaterial())
  plane.material.colorNode = proceduralColor()
  plane.position.set(-1.05, 0.1, 0)
  scene.add(plane)

  // Lit sphere with vertex displacement by noise and a noise-tinted colour.
  const lit = new THREE.MeshStandardNodeMaterial({ roughness: 0.35, metalness: 0.1 })
  const n = mx_noise_float(positionLocal.mul(3.5).add(vec3(phase, 0, 0)))
  lit.positionNode = positionLocal.add(normalLocal.mul(n.mul(0.12)))
  lit.colorNode = mix(color(0x2a9d8f), color(0xe76f51), n.mul(0.5).add(0.5))
  lit.roughnessNode = select(n.greaterThan(0), float(0.2), float(0.7))
  const sphere = new THREE.Mesh(new THREE.IcosahedronGeometry(0.8, 24), lit)
  sphere.position.set(1.0, 0.1, 0)
  scene.add(sphere)

  scene.add(new THREE.AmbientLight(0xffffff, 0.35))
  const sun = new THREE.DirectionalLight(0xffffff, 2.2)
  sun.position.set(2, 3, 4)
  scene.add(sun)

  return {
    scene,
    camera,
    configureRenderer(renderer) {
      renderer.toneMapping = THREE.NoToneMapping
    },
  }
}
