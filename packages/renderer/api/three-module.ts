// Loads the application's three.js. three r187 deprecates its CommonJS build: a
// `require('three')` prints a DeprecationWarning and loads a second copy of three
// next to the application's ES module. Where Node.js can require ES modules (20.19+,
// 22.12+), this loads three's ES module build instead, the same module instance as
// `import 'three'` in the application; on older Node.js it falls back to the
// CommonJS build.
import path from 'node:path'

const FALLBACK_CODES = new Set(['ERR_REQUIRE_ESM', 'ERR_REQUIRE_ASYNC_MODULE', 'MODULE_NOT_FOUND', 'ERR_UNKNOWN_FILE_EXTENSION'])

export function requireThree<T>(): T {
  // Resolving does not run three's CommonJS build.
  const entry = require.resolve('three')
  try {
    return require(path.join(path.dirname(entry), 'three.module.js')) as T
  } catch (error) {
    if (!FALLBACK_CODES.has((error as { code?: string }).code ?? '')) throw error
    return require('three') as T
  }
}
