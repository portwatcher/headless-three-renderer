// Typed view of the native WebGPU functions in `engine/webgpu/` (napi-rs exports).

export interface NativeExternalImageSource {
  data: Uint8Array
  width: number
  height: number
  originX: number
  originY: number
  flipY: boolean
  premultiplied: boolean
}

export interface NativeExternalImageDestination {
  texture: number
  mipLevel: number
  originX: number
  originY: number
  originZ: number
  premultipliedAlpha: boolean
  width: number
  height: number
}

export interface NativeWebGpu {
  webgpuRequestAdapter(optionsJson: string): string | null
  webgpuRequestDevice(adapterId: number, descriptorJson: string, onEvent: (json: string) => void): string
  webgpuAdapterFormatFeatures(adapterId: number, format: string): string[]
  webgpuCreateBuffer(deviceId: number, descriptorJson: string): number
  webgpuBufferMapAsync(bufferId: number, mode: number, offset: number, size: number): Promise<number>
  webgpuBufferReadMapped(bufferId: number, offset: number, size: number): Buffer
  webgpuBufferWriteMapped(bufferId: number, offset: number, data: Uint8Array): void
  webgpuBufferUnmap(bufferId: number): void
  webgpuBufferDestroy(bufferId: number): void
  webgpuCreateTexture(deviceId: number, descriptorJson: string): number
  webgpuTextureDestroy(textureId: number): void
  webgpuCreateView(textureId: number, descriptorJson: string): number
  webgpuCreateSampler(deviceId: number, descriptorJson: string): number
  webgpuCreateQuerySet(deviceId: number, descriptorJson: string): number
  webgpuQuerySetDestroy(querySetId: number): void
  webgpuRelease(ids: number[]): void
  webgpuLiveObjectCount(): number
  webgpuPushErrorScope(deviceId: number, filter: string): void
  webgpuPopErrorScope(deviceId: number): string | null
  webgpuDeviceDestroy(deviceId: number): void
  webgpuDevicePoll(deviceId: number): void
  webgpuDeviceWaitIdle(deviceId: number): void
  webgpuDeviceThrottle(deviceId: number, maxFramesInFlight: number): void
  webgpuDeviceReportError(deviceId: number, kind: string, message: string): void
  webgpuCreateInvalidCommandBuffer(): number
  webgpuCreateShaderModule(deviceId: number, label: string | undefined | null, code: string): number
  webgpuShaderCompilationInfo(moduleId: number): string
  webgpuCreateBindGroupLayout(deviceId: number, descriptorJson: string): number
  webgpuCreatePipelineLayout(deviceId: number, descriptorJson: string): number
  webgpuCreateBindGroup(deviceId: number, descriptorJson: string): number
  webgpuCreateRenderPipeline(deviceId: number, descriptorJson: string, capture: boolean): string
  webgpuCreateComputePipeline(deviceId: number, descriptorJson: string, capture: boolean): string
  webgpuPipelineBindGroupLayout(pipelineId: number, compute: boolean, index: number): number
  webgpuEncoderFinish(deviceId: number, label: string | undefined | null, words: Uint32Array, strings: string[]): number
  webgpuQueueSubmit(deviceId: number, commandBufferIds: number[]): void
  webgpuQueueWriteBuffer(bufferId: number, offset: number, data: Uint8Array): void
  webgpuQueueWriteTexture(commandJson: string, data: Uint8Array): void
  webgpuQueueCopyExternalImage(source: NativeExternalImageSource, destination: NativeExternalImageDestination): void
  webgpuQueueWorkDone(deviceId: number): Promise<number>
  webgpuTextureReadRgba(textureId: number, forceOpaque: boolean): Promise<Buffer>
  webgpuTextureReadRgbaSync(textureId: number, forceOpaque: boolean): Buffer
  decodeImage(data: Buffer): { data: Buffer; width: number; height: number }
  encodePng(data: Buffer, width: number, height: number): Buffer
}

// eslint-disable-next-line @typescript-eslint/no-require-imports
export const N = require('../../native.js') as NativeWebGpu
