// Members that three.js r181-r187 added to the CommonRenderer class (WebGPURenderer and
// its WebGL fallback). Renderer mirrors that class surface; these internals of three's node
// renderer have no equivalent in this renderer. three's own WebGPURenderer runs unchanged on
// @headless-three/renderer/webgpu.
import { Renderer } from './index.part-008'
import { unsupportedComputeError, unsupportedNodeOperationError } from './index.part-016'

declare module './index.part-008' {
  interface Renderer {
    /** Three.js r187 CommonRenderer drawing pipeline; this renderer has none. */
    readonly drawingPipeline: null
    compileComputeAsync(computeNodes?: unknown, onProgress?: unknown): Promise<never>
    _beginPreCompile(precompilationState?: unknown): never
    _finishPreCompile(): never
    _bundleNeedsUpdate(bundleGroup?: unknown, renderBundleData?: unknown): never
    _destroyCanvasTarget(canvasTarget?: unknown): never
    _onCanvasTargetDispose(event?: unknown): never
    _onError(info?: unknown): never
    _renderOutputLayers(quad?: unknown, renderTarget?: unknown): never
    _updateCamera(camera?: unknown): never
    _updateDispatchSize(computeNode?: unknown, dispatchSize?: unknown): never
  }
}

const NODE_RENDERER_INTERNALS: Record<string, string> = {
  _beginPreCompile: 'node pipeline precompilation',
  _finishPreCompile: 'node pipeline precompilation',
  _bundleNeedsUpdate: 'render bundles',
  _destroyCanvasTarget: 'canvas targets',
  _onCanvasTargetDispose: 'canvas targets',
  _onError: 'node renderer error reporting',
  _renderOutputLayers: 'array render-target output layers',
  _updateCamera: 'node renderer camera updates',
}

for (const [name, operation] of Object.entries(NODE_RENDERER_INTERNALS)) {
  Object.defineProperty(Renderer.prototype, name, {
    configurable: true,
    writable: true,
    value(): never {
      throw unsupportedNodeOperationError(`Renderer.${name}`, operation)
    },
  })
}

Object.defineProperties(Renderer.prototype, {
  drawingPipeline: {
    configurable: true,
    get(): null {
      return null
    },
  },
  compileComputeAsync: {
    configurable: true,
    writable: true,
    async value(): Promise<never> {
      throw unsupportedComputeError('Renderer.compileComputeAsync')
    },
  },
  _updateDispatchSize: {
    configurable: true,
    writable: true,
    value(): never {
      throw unsupportedComputeError('Renderer._updateDispatchSize')
    },
  },
})
