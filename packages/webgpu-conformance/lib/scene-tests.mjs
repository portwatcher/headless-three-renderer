// The acceptance scene tests for one three release: three's WebGPURenderer, unchanged, on
// @headless-three/renderer/webgpu, compared with references rendered by Dawn.
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { test } from 'node:test'
import { fileURLToPath } from 'node:url'
import * as ours from './ours.mjs'
import { compareFrames, readPng, writePng } from './compare.mjs'
import { SCENES, loadThree, runScene } from './run-scene.mjs'

export async function defineSceneTests(release) {
  const root = fileURLToPath(new URL('..', import.meta.url))
  const references = path.join(root, 'references', release)
  const failures = path.join(root, 'out', 'failures', release)

  ours.install()
  const three = await loadThree(release)

  // The references come from Dawn on Apple Metal; there the two implementations agree
  // to the last bit. Other GPUs and drivers (llvmpipe/lavapipe in CI) rasterize and
  // round differently, so they get a looser bound.
  const appleMetal = process.platform === 'darwin'
  const limits = appleMetal ? { mean: 0.25, p99: 1 } : { mean: 3, p99: 24 }

  const cases = [...SCENES.map((scene) => [scene, 1]), ['f-vrm-mtoon', 2]]

  for (const [sceneName, pixelRatio] of cases) {
    test(`three ${release} ${sceneName} at pixel ratio ${pixelRatio} matches the Dawn reference`, async () => {
      const result = await runScene(ours, three, sceneName, { pixelRatio })
      assert.deepEqual(result.errors, [], 'no WebGPU validation errors')
      result.frames.forEach((frame, index) => {
        const name = `${sceneName}-pr${pixelRatio}-f${index}.png`
        const metrics = compareFrames(readPng(path.join(references, name)), frame, { allPixels: sceneName === 'd-rtt-post' })
        const ok = metrics.mean <= limits.mean && metrics.p99 <= limits.p99
        if (!ok) {
          fs.mkdirSync(failures, { recursive: true })
          writePng(path.join(failures, name), frame)
        }
        assert.ok(ok, `${name}: mean ${metrics.mean.toFixed(3)}, p99 ${metrics.p99}, max ${metrics.max} over ${metrics.pixels} pixels (limits ${JSON.stringify(limits)})`)
      })
      if (sceneName === 'b-skin-morph') {
        const first = result.frames[0]
        const last = result.frames.at(-1)
        assert.ok(compareFrames(first, last, { allPixels: true }).max > 64, 'the animation moves between frames')
      }
      if (sceneName === 'e-compute') {
        const { sample, expected, stride } = result.check
        assert.equal(stride, 4)
        assert.ok(Math.abs(sample[0] - expected[0]) < 1e-5 && Math.abs(sample[1] - expected[1]) < 1e-5, 'compute output read back with getArrayBufferAsync()')
      }
    })
  }
}
