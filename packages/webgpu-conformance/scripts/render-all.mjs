// node scripts/render-all.mjs --env=ours|dawn --out=dir [--three=r187|r180] [--pr=1,2] [scene...]
// Renders acceptance scenes in this process with one WebGPU implementation and
// writes <scene>-pr<ratio>-f<frame>.png plus results.json (checks, errors, timings).
import fs from 'node:fs'
import path from 'node:path'
import { SCENES, loadThree, runScene } from '../lib/run-scene.mjs'
import { writePng } from '../lib/compare.mjs'

const args = process.argv.slice(2)
const flags = Object.fromEntries(args.filter((a) => a.startsWith('--')).map((a) => a.slice(2).split('=')))
const scenes = args.filter((a) => !a.startsWith('--'))
const env = await import(`../lib/${flags.env ?? 'ours'}.mjs`)
const out = path.resolve(flags.out ?? `out/${env.name}`)
const ratios = (flags.pr ?? '1').split(',').map(Number)
fs.mkdirSync(out, { recursive: true })
await env.install({ record: flags.record !== undefined })
const three = await loadThree(flags.three)
const results = {}
for (const sceneName of scenes.length ? scenes : SCENES) {
  for (const pixelRatio of ratios) {
    const started = performance.now()
    const result = await runScene(env, three, sceneName, { pixelRatio })
    result.frames.forEach((frame, index) => writePng(path.join(out, `${sceneName}-pr${pixelRatio}-f${index}.png`), frame))
    results[`${sceneName}-pr${pixelRatio}`] = { check: result.check, errors: result.errors, ms: Math.round(performance.now() - started) }
    console.log(`${env.name} ${three.release} ${sceneName} @${pixelRatio}x: ${result.frames.length} frame(s), ${result.errors.length} error(s), ${results[`${sceneName}-pr${pixelRatio}`].ms} ms`)
  }
}
fs.writeFileSync(path.join(out, 'results.json'), JSON.stringify(results, null, 1))
if (flags.record !== undefined && env.recorder) fs.writeFileSync(path.resolve(flags.record), JSON.stringify(env.recorder.toJSON(), null, 1))
process.exit(0)
