// Records the WebGPU surface (methods, descriptor fields, features, limits,
// formats) that three's WebGPURenderer uses for the acceptance scenes, on Dawn.
// node scripts/record-surface.mjs out.json [--three=r187|r180]
import { execFileSync } from 'node:child_process'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const root = fileURLToPath(new URL('..', import.meta.url))
const output = path.resolve(process.argv.slice(2).find((a) => !a.startsWith('--')) ?? 'surface.json')
const three = process.argv.slice(2).find((a) => a.startsWith('--three=')) ?? '--three=r187'
execFileSync(process.execPath, [
  path.join(root, 'scripts/render-all.mjs'), '--env=dawn', `--out=${path.join(os.tmpdir(), 'webgpu-surface')}`, '--pr=1,2', three, `--record=${output}`,
], { stdio: 'inherit' })
console.log(`surface written to ${output}`)
