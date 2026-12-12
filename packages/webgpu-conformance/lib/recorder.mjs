// Records the WebGPU surface that a client (three's WebGPURenderer) uses.
// Wraps every GPU object in a Proxy; records method calls, property reads,
// descriptor field paths and enum-like string values.

const SKIP_VALUE_KEYS = new Set(['code', 'label', 'source'])

export class SurfaceRecorder {
  constructor() {
    this.calls = new Map() // 'GPUDevice.createBuffer' -> count
    this.props = new Map() // 'GPUBuffer.size' -> count
    this.fields = new Map() // 'GPUDevice.createRenderPipeline#vertex.buffers[].attributes[].format' -> Set(values)
    this.features = new Set()
    this.limits = new Map()
    this.formats = new Set()
    this.targets = new WeakMap() // proxy -> target
    this.proxies = new WeakMap() // target -> proxy
    this.hooks = {}
  }

  bump(map, key) {
    map.set(key, (map.get(key) || 0) + 1)
  }

  recordValue(path, value) {
    let set = this.fields.get(path)
    if (!set) this.fields.set(path, (set = new Set()))
    if (set.size < 64) set.add(value)
  }

  walk(path, value, depth = 0) {
    if (depth > 8) return
    if (value === null || value === undefined) {
      this.recordValue(path, String(value))
      return
    }
    const t = typeof value
    if (t === 'string') {
      const key = path.split(/[.#]/).pop()
      if (SKIP_VALUE_KEYS.has(key)) this.recordValue(path, 'string')
      else this.recordValue(path, JSON.stringify(value))
      if (/format$/i.test(key) || key === 'format') this.formats.add(value)
      return
    }
    if (t === 'number' || t === 'boolean') {
      const key = path.split(/[.#]/).pop()
      if (/usage|visibility|writeMask|mode$/i.test(key)) this.recordValue(path, `${t}:${value}`)
      else this.recordValue(path, t)
      return
    }
    if (t === 'function') {
      this.recordValue(path, 'function')
      return
    }
    if (this.targets.has(value)) {
      const target = this.targets.get(value)
      this.recordValue(path, `<${target.constructor?.name || 'object'}>`)
      return
    }
    if (ArrayBuffer.isView(value) || value instanceof ArrayBuffer) {
      this.recordValue(path, `<${value.constructor.name}>`)
      return
    }
    if (Array.isArray(value)) {
      this.recordValue(path, 'array')
      for (const item of value) this.walk(`${path}[]`, item, depth + 1)
      return
    }
    if (value && typeof value === 'object' && value.constructor && value.constructor !== Object) {
      this.recordValue(path, `<${value.constructor.name}>`)
      if (value.constructor.name === 'HeadlessImageBitmap' || value.constructor.name === 'ImageBitmap') return
    } else {
      this.recordValue(path, 'object')
    }
    for (const key of Object.keys(value)) this.walk(`${path}.${key}`, value[key], depth + 1)
  }

  unwrap(value, depth = 0) {
    if (value === null || typeof value !== 'object') return value
    if (this.targets.has(value)) return this.targets.get(value)
    if (depth > 8 || ArrayBuffer.isView(value) || value instanceof ArrayBuffer) return value
    if (Array.isArray(value)) return value.map((item) => this.unwrap(item, depth + 1))
    // three r187 builds descriptors as classes (GPURenderPassDescriptor, ...): copy
    // those as well, so that no proxy reaches the native implementation.
    if (value.constructor && value.constructor !== Object && !/^GPU/.test(value.constructor.name)) return value
    const out = {}
    for (const key of Object.keys(value)) out[key] = this.unwrap(value[key], depth + 1)
    return out
  }

  isGpuObject(value) {
    if (value === null || typeof value !== 'object') return false
    const name = value.constructor?.name || ''
    return /^GPU/.test(name)
  }

  wrap(value) {
    if (!this.isGpuObject(value)) return value
    if (this.proxies.has(value)) return this.proxies.get(value)
    const recorder = this
    const iface = value.constructor.name
    const proxy = new Proxy(value, {
      get(target, prop) {
        if (typeof prop === 'symbol') {
          const v = Reflect.get(target, prop, target)
          return typeof v === 'function' ? v.bind(target) : v
        }
        const v = Reflect.get(target, prop, target)
        if (typeof v === 'function') {
          return function (...args) {
            const name = `${iface}.${prop}`
            recorder.bump(recorder.calls, name)
            args.forEach((arg, index) => recorder.walk(`${name}#${index}`, arg))
            if (name === 'GPUAdapter.requestDevice' && args[0]) {
              for (const f of args[0].requiredFeatures || []) recorder.features.add(f)
              for (const [k, l] of Object.entries(args[0].requiredLimits || {})) recorder.limits.set(k, l)
            }
            const hook = recorder.hooks[name]
            if (hook) {
              const hooked = hook(target, args.map((a) => recorder.unwrap(a)), recorder)
              if (hooked !== undefined) return recorder.wrapResult(hooked)
            }
            const result = v.apply(target, args.map((a) => recorder.unwrap(a)))
            return recorder.wrapResult(result)
          }
        }
        recorder.bump(recorder.props, `${iface}.${prop}`)
        return recorder.wrap(v)
      },
      set(target, prop, value) {
        recorder.bump(recorder.props, `${iface}.${String(prop)}=`)
        return Reflect.set(target, prop, value, target)
      },
    })
    this.targets.set(proxy, value)
    this.proxies.set(value, proxy)
    return proxy
  }

  wrapResult(result) {
    if (result && typeof result.then === 'function') return result.then((r) => this.wrap(r))
    return this.wrap(result)
  }

  toJSON() {
    const sortMap = (map) => Object.fromEntries([...map.entries()].sort((a, b) => a[0].localeCompare(b[0])))
    return {
      calls: sortMap(this.calls),
      props: sortMap(this.props),
      fields: Object.fromEntries([...this.fields.entries()].sort((a, b) => a[0].localeCompare(b[0])).map(([k, v]) => [k, [...v].sort()])),
      features: [...this.features].sort(),
      limits: Object.fromEntries(this.limits),
      formats: [...this.formats].sort(),
    }
  }

  merge(other) {
    for (const [k, v] of other.calls) this.calls.set(k, (this.calls.get(k) || 0) + v)
    for (const [k, v] of other.props) this.props.set(k, (this.props.get(k) || 0) + v)
    for (const [k, v] of other.fields) {
      let set = this.fields.get(k)
      if (!set) this.fields.set(k, (set = new Set()))
      for (const x of v) set.add(x)
    }
    for (const f of other.features) this.features.add(f)
    for (const [k, v] of other.limits) this.limits.set(k, v)
    for (const f of other.formats) this.formats.add(f)
  }
}
