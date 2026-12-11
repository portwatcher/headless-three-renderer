// Records the WebGPU surface (methods, descriptor fields, features, limits,
// formats) that three's WebGPURenderer uses for the acceptance scenes, on Dawn.
// node scripts/record-surface.mjs out.json
import { execFileSync } from 'node:child_process'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const root = fileURLToPath(new URL('..', import.meta.url))
const output = path.resolve(process.argv[2] ?? 'surface.json')
execFileSync(process.execPath, [
  path.join(root, 'scripts/render-all.mjs'), '--env=dawn', `--out=${path.join(os.tmpdir(), 'webgpu-surface')}`, '--pr=1,2', `--record=${output}`,
], { stdio: 'inherit' })
console.log(`surface written to ${output}`)
