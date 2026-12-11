// (e) A compute node: a TSL compute shader writes positions and colours into
// storage buffers; an instanced mesh reads them; the buffer is read back.
export const name = 'e-compute'
export const width = 512
export const height = 512
export const frames = 1

export const COUNT = 1024

export async function createScene({ THREE, TSL }) {
  const { Fn, instanceIndex, storage, float, vec3, vec4, sin, cos, uniform, hash, positionLocal, instancedArray } = TSL

  const scene = new THREE.Scene()
  scene.background = new THREE.Color(0x0b0f14)
  const camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 50)
  camera.position.set(0, 0, 6)
  camera.lookAt(0, 0, 0)

  const positions = instancedArray(COUNT, 'vec3')
  const colors = instancedArray(COUNT, 'vec3')
  const turns = uniform(5)

  const computeInit = Fn(() => {
    const i = float(instanceIndex)
    const t = i.div(COUNT)
    const angle = t.mul(turns).mul(Math.PI * 2)
    const radius = t.mul(2.2).add(0.2)
    const jitter = hash(instanceIndex).sub(0.5).mul(0.15)
    positions.element(instanceIndex).assign(vec3(cos(angle).mul(radius), sin(angle).mul(radius), jitter))
    colors.element(instanceIndex).assign(vec3(t, float(1).sub(t), sin(t.mul(9)).mul(0.5).add(0.5)))
  })().compute(COUNT)

  const material = new THREE.MeshBasicNodeMaterial()
  material.positionNode = positionLocal.add(positions.toAttribute())
  material.colorNode = colors.toAttribute()
  const mesh = new THREE.InstancedMesh(new THREE.SphereGeometry(0.045, 8, 6), material, COUNT)
  mesh.frustumCulled = false
  scene.add(mesh)

  return {
    scene,
    camera,
    computeNode: computeInit,
    positions,
    configureRenderer(renderer) {
      renderer.toneMapping = THREE.NoToneMapping
    },
    async renderFrame(renderer) {
      await renderer.computeAsync(computeInit)
      renderer.render(scene, camera)
    },
    async check(renderer) {
      const buffer = await renderer.getArrayBufferAsync(positions.value)
      const f = new Float32Array(buffer)
      // vec3 storage is padded to vec4 in three's instancedArray
      const stride = f.length / COUNT
      const i = 511
      const t = i / COUNT
      const angle = t * 5 * Math.PI * 2
      const radius = t * 2.2 + 0.2
      return {
        stride,
        sample: [f[i * stride], f[i * stride + 1]],
        expected: [Math.cos(angle) * radius, Math.sin(angle) * radius],
      }
    },
  }
}
