// (d) A render target plus a full-screen quad (post-processing): the scene is drawn
// into a RenderTarget, then a QuadMesh with a TSL material samples it (chromatic
// offset, vignette, scanline tint) and draws to the canvas.
export const name = 'd-rtt-post'
export const width = 512
export const height = 384
export const frames = 1

export async function createScene({ THREE, TSL }) {
  const { texture, uv, vec2, vec4, float, length, smoothstep, mix, sin, uniform, screenUV } = TSL

  const scene = new THREE.Scene()
  scene.background = new THREE.Color(0x2a3d45)
  const camera = new THREE.PerspectiveCamera(50, width / height, 0.1, 30)
  camera.position.set(0, 1.2, 3.5)
  camera.lookAt(0, 0.3, 0)

  const mats = [0xef476f, 0xffd166, 0x06d6a0, 0x118ab2].map((c) => new THREE.MeshStandardNodeMaterial({ color: c, roughness: 0.4 }))
  for (let i = 0; i < 4; i++) {
    const mesh = new THREE.Mesh(i % 2 ? new THREE.BoxGeometry(0.7, 0.7, 0.7) : new THREE.SphereGeometry(0.42, 32, 16), mats[i])
    mesh.position.set(-1.35 + i * 0.9, 0.35 + (i % 2) * 0.2, -0.2 * i)
    mesh.rotation.set(0.3 * i, 0.5 * i, 0)
    scene.add(mesh)
  }
  scene.add(new THREE.AmbientLight(0xffffff, 0.4))
  const sun = new THREE.DirectionalLight(0xffffff, 2.5)
  sun.position.set(1, 3, 2)
  scene.add(sun)

  let target = null
  let quad = null
  const strength = uniform(0.006)

  return {
    scene,
    camera,
    configureRenderer(renderer) {
      renderer.toneMapping = THREE.NoToneMapping
      const size = renderer.getDrawingBufferSize(new THREE.Vector2())
      target = new THREE.RenderTarget(size.x, size.y, { type: THREE.HalfFloatType, samples: 1 })
      target.texture.name = 'post-input'
      const tex = target.texture
      const material = new THREE.NodeMaterial()
      const offset = vec2(strength, 0)
      const r = texture(tex, uv().add(offset)).r
      const g = texture(tex, uv()).g
      const b = texture(tex, uv().sub(offset)).b
      const centered = uv().sub(0.5)
      const vignette = smoothstep(0.75, 0.25, length(centered))
      const scan = sin(uv().y.mul(float(height * 3.14159))).mul(0.04).add(0.96)
      material.fragmentNode = vec4(vec4(r, g, b, 1).rgb.mul(vignette).mul(scan), 1)
      quad = new THREE.QuadMesh(material)
    },
    async renderFrame(renderer) {
      renderer.setRenderTarget(target)
      renderer.render(scene, camera)
      renderer.setRenderTarget(null)
      quad.render(renderer)
    },
  }
}
