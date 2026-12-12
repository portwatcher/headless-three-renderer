// Parity of @headless-three/renderer/webgpu against the Dawn oracle (and optionally
// a directory of Chrome WebGPU frames with the same file names).
// node scripts/parity-report.mjs [--three=r187|r180] [--pr=1,2] [--chrome=dir] [--json=out.json]
import { execFileSync } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { compareFrames, readPng } from '../lib/compare.mjs'

const root = fileURLToPath(new URL('..', import.meta.url))
const flags = Object.fromEntries(process.argv.slice(2).filter((a) => a.startsWith('--')).map((a) => a.slice(2).split('=')))
const pr = flags.pr ?? '1,2'
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'webgpu-parity-'))
const dirs = { ours: path.join(tmp, 'ours'), dawn: path.join(tmp, 'dawn') }
for (const env of ['ours', 'dawn']) {
  execFileSync(process.execPath, [path.join(root, 'scripts/render-all.mjs'), `--env=${env}`, `--out=${dirs[env]}`, `--three=${flags.three ?? 'r187'}`, `--pr=${pr}`], { stdio: 'inherit' })
}
const rows = []
for (const file of fs.readdirSync(dirs.ours).filter((f) => f.endsWith('.png')).sort()) {
  const ours = readPng(path.join(dirs.ours, file))
  const allPixels = file.startsWith('d-')
  const row = { file, dawn: compareFrames(readPng(path.join(dirs.dawn, file)), ours, { allPixels }) }
  if (flags.chrome && fs.existsSync(path.join(flags.chrome, file))) row.chrome = compareFrames(readPng(path.join(flags.chrome, file)), ours, { allPixels })
  rows.push(row)
}
const fmt = (m) => (m ? `${m.mean.toFixed(3)} / ${m.p99} / ${m.max}` : '–')
console.log('| frame | pixels | vs Dawn mean / p99 / max | vs Chrome mean / p99 / max |')
console.log('|---|---:|---|---|')
for (const row of rows) console.log(`| ${row.file} | ${row.dawn.pixels} | ${fmt(row.dawn)} | ${fmt(row.chrome)} |`)
if (flags.json) fs.writeFileSync(flags.json, JSON.stringify(rows, null, 1))
console.log(`frames: ${tmp}`)
