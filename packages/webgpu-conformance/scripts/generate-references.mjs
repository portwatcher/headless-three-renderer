// Regenerates references/<release>/*.png with the Dawn oracle (npm `webgpu`).
// node scripts/generate-references.mjs [--three=r187|r180]
// Each case is rendered twice in separate processes; the references are written
// only when both runs agree pixel for pixel.
import { execFileSync } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { compareFrames, readPng } from '../lib/compare.mjs'

const root = fileURLToPath(new URL('..', import.meta.url))
const release = (process.argv.slice(2).find((a) => a.startsWith('--three=')) ?? '--three=r187').slice('--three='.length)
const references = path.join(root, 'references', release)
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'webgpu-references-'))
const render = (out, pr, scenes) =>
  execFileSync(process.execPath, [path.join(root, 'scripts/render-all.mjs'), '--env=dawn', `--out=${out}`, `--three=${release}`, `--pr=${pr}`, ...scenes], { stdio: 'inherit' })
const cases = [['1', []], ['2', ['f-vrm-mtoon']]]
for (let attempt = 1; attempt <= 3; attempt++) {
  const runs = [path.join(tmp, `a${attempt}`), path.join(tmp, `b${attempt}`)]
  for (const run of runs) for (const [pr, scenes] of cases) render(run, pr, scenes)
  const files = fs.readdirSync(runs[0]).filter((f) => f.endsWith('.png'))
  const unstable = files.filter((f) => compareFrames(readPng(path.join(runs[0], f)), readPng(path.join(runs[1], f)), { allPixels: true }).max > 0)
  if (unstable.length === 0) {
    fs.mkdirSync(references, { recursive: true })
    for (const f of files) fs.copyFileSync(path.join(runs[0], f), path.join(references, f))
    console.log(`wrote ${files.length} references`)
    process.exit(0)
  }
  console.warn(`attempt ${attempt}: Dawn runs disagree on ${unstable.join(', ')}; retrying`)
}
throw new Error('Dawn references are not reproducible')
