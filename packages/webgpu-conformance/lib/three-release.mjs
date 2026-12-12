// The scenes run with three r187 and @pixiv/three-vrm 3.6.1 (the `three` and
// `@pixiv/three-vrm` dev dependencies) or with three r180 and three-vrm 3.4.4 (the
// `three-r180` and `three-vrm-r180` aliases). For r180 a resolve hook maps `three`,
// `@pixiv/three-vrm` and their subpaths, also inside three's addons, to the
// aliases. Select before the first import of either.
import { registerHooks } from 'node:module'

export const RELEASES = ['r187', 'r180']
let selected = null

export function selectThreeRelease(release = process.env.THREE_RELEASE ?? 'r187') {
  if (!RELEASES.includes(release)) throw new Error(`unknown three release ${release}; use ${RELEASES.join(' or ')}`)
  if (selected) {
    if (selected !== release) throw new Error(`three ${selected} is already selected in this process`)
    return release
  }
  selected = release
  if (release === 'r180') {
    const parentURL = new URL('../package.json', import.meta.url).href
    registerHooks({
      resolve(specifier, context, nextResolve) {
        if (specifier === 'three' || specifier.startsWith('three/')) {
          return nextResolve(`three-r180${specifier.slice('three'.length)}`, { ...context, parentURL })
        }
        if (specifier === '@pixiv/three-vrm' || specifier.startsWith('@pixiv/three-vrm/')) {
          return nextResolve(`three-vrm-r180${specifier.slice('@pixiv/three-vrm'.length)}`, { ...context, parentURL })
        }
        return nextResolve(specifier, context)
      },
    })
  }
  return release
}
