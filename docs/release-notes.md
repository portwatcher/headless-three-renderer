# Release Notes

## 0.6.1

This patch release fixes native GPU memory, device, registry, and worker-thread leaks in `@headless-three/renderer/webgpu` and GPU media frame pools.

- `GPUDevice` and `GPUAdapter` wrappers now register with the finalization registry so abandoned adapters and devices are released on GC; consumed `GPUAdapter` handles release immediately when `requestDevice()` succeeds.
- `GPUDevice.destroy()` immediately removes the device and all child resources it owns from the native registry, clears weak event callbacks, drops the device's `MediaContext` and worker thread, destroys and polls the `wgpu::Device`, and returns GPU memory to the driver.
- `GPUBuffer.destroy()`, `GPUTexture.destroy()`, and `GPUQuerySet.destroy()` remove their native entries immediately and stay idempotent after `device.destroy()`; `GPUQueue.submit()` removes submitted command buffers on submission; `GPUDevice.createBindGroup()` binds `GPUTexture` entries without leaving temporary `GPUTextureView` entries in the registry.
- `FinalizationRegistry` callbacks always schedule a coalesced `setImmediate` flush instead of waiting for 256 queued handles, and buffer/texture allocations report external memory to V8.
- `GpuFramePool.close()` and `WebGPUFramePool.close()` destroy and drop unleased slot textures/buffers immediately and release the pool's `MediaContext`, converter, renderer, and capture-device references once in-flight leases finish.
- WebGPU devices now default to `wgpu::MemoryHints::MemoryUsage` to keep per-device Vulkan/DX12 allocator slabs compact across multi-session workloads (override with `HEADLESS_THREE_MEMORY_HINTS=performance`).

## 0.6.0

This release follows Three.js r187 (the current release) instead of r180 and adds
`@headless-three/renderer/webgpu`, which runs three's own `WebGPURenderer` in Node.js.

- The scene renderer's look follows Three.js r187 `WebGLRenderer` (checked against
  Chrome WebGL r187: 42 parity scenes within 2-3 levels, 108 golden fixtures).
  r181-r187 changed standard and physical lighting: a DFG lookup table instead of
  `DFGApprox`, multi-scattering energy compensation for direct light, a `1 - F` weight
  on direct diffuse light, indirect diffuse light reduced by the dielectric specular
  energy, separate dielectric and metal multiple scattering, minimum roughness 0.045,
  and new sheen terms. Rough metals are brighter (a white metal at roughness 1 reflects
  about as much as a white diffuse surface), and dielectrics are a few levels darker.
- Image-based light uses a GPU port of the r187 `PMREMGenerator`: a cube with GGX mip
  levels (at least 256 px faces) instead of the r180 CubeUV atlas from a CPU port.
  Environments smaller than 64 px (equirectangular) or 16 px (cube faces) now light
  materials, as in r187, where r180 gave them no image-based light.
- `MeshLambertMaterial` and `MeshPhongMaterial` without an `envMap` of their own take
  the irradiance of `scene.environment` (r183). PCF shadows use five Vogel-disk samples
  rotated per pixel by interleaved gradient noise (r182). `BackSide` meshes keep their
  vertex tangents (r185).
- Three.js 0.150 and later remain supported. With r180 the package loads and renders as
  before but with the r187 look; there is no switch back to the r180 model. Against r180
  WebGL output the parity cases change by up to 13 levels for direct PBR light, 28 for
  environment light on PBR materials, 38 for `BackSide` normal maps, 44 for Lambert and
  Phong under an environment, and 95 for small environments. `test:three-r180` renders PBR, environment, shadow, glTF, and VRM
  scenes with three 0.180.0.
- The package loads three's ES module build where Node.js can require ES modules (20.19+,
  22.12+), so three r187 prints no `require('three')` deprecation warning and the
  application's three and the package's are one module. It reads
  `iridescenceThicknessMinimum`/`Maximum` where they exist (r187 warns on every read of
  `iridescenceThicknessRange`).
- `Renderer` and its `backend`, `info`, `nodes`, `lighting`, `renderLists`, and `state`
  facades have the members that r181-r187 added to the corresponding three classes;
  `PMREMGenerator` and `GTAOPass` shader passes of r187 fail with the same guidance as
  their r180 versions.
- New entry `@headless-three/renderer/webgpu`: a WebGPU JavaScript API (`navigator.gpu`)
  on the native wgpu, on which three's `WebGPURenderer` runs unchanged, with r187 and
  with r180. Frames are read back as RGBA or PNG or captured into the GPU frame pool
  (NV12, P010, I420, packed NV12) without a CPU copy. Its acceptance scenes match Dawn
  within 1 level and Chrome WebGPU within 2 levels on Apple Metal, for both releases.
  See [the WebGPU path guide](./webgpu.md).
- The GPU frame pools run on a media context, so that a pool can also serve a WebGPU
  device; the scene renderer's output is unchanged.

## 0.5.2

- Added `nv12-packed` pools and `renderNv12()` for rawvideo encoders. A GPU
  pass produces tight BT.601 limited-range Y and interleaved UV. The CPU
  receives 1.5 bytes per pixel, ready for FFmpeg's NV12 input and VAAPI upload.
- Packed video frames transfer geometry in contiguous buffers. Static mesh
  attributes can be reused across animated frames.
- Fixed an asynchronous mesh-cache race when a synchronous render used the
  same geometry before the queued render installed its buffers.
- Linux native packages target glibc 2.35 so they load on Debian Bookworm
  and Ubuntu 22.04.

## 0.4.5

- sRGB output uses the sRGB transfer function of Three.js `sRGBTransferOETF`
  instead of a 2.2 gamma, in the material, background, and fog paths, so PNG,
  raw RGBA, and GPU media frames share the WebGL curve. Very dark tones were up
  to 8 levels too light: linear 0.0005 rendered 8 instead of 2.
- Direct PBR specular uses Three.js r180 `BRDF_GGX` (`F_Schlick` with
  `specularF90`, `V_GGX_SmithCorrelated`, `D_GGX`) and roughness
  `max(roughness, 0.0525) + geometryRoughness`. A white metal sphere at
  roughness 0.5 under the npcify avatar lights was up to 16 levels darker and
  now matches Chrome within 1 level. Clearcoat attenuates the base layer with
  its Fresnel term (it rendered nothing on meshes without tangents), sheen
  applies its energy compensation and the r180 `IBLSheenBRDF`, transmission
  replaces only diffuse light, and orthographic cameras use the constant view
  direction of `geometryViewDir`.
- `scene.environment` and material `envMap`: a CPU port of the r180
  `PMREMGenerator` builds the CubeUV atlas (RGBA16F), sampled with
  `textureCubeUV`, `DFGApprox` multi-scattering, and `aoMap` specular
  occlusion. 0.4.4 stored its IBL maps sRGB-encoded but sampled them as linear
  (mid tones about 1.46x too bright), clamped HDR values at 1, and ignored
  `flipY`, so equirectangular `DataTexture` environments were upside down. As
  in r180, the scene environment lights only MeshStandardMaterial and
  MeshPhysicalMaterial (Lambert, Phong, Toon, and Basic ignore it, and it
  counts as a light source for the no-light fallback),
  `scene.environmentIntensity` replaces `envMapIntensity` for scene
  environments, legacy Basic/Lambert/Phong env maps sample an unblurred cube
  and ignore `envMapIntensity`, and environment maps without a color space stay
  linear like `NoColorSpace`. Equirectangular maps narrower than 64 px and cube
  faces smaller than 16 px give no image-based light, as their r180 PMREM cube
  is too small (WebGL renders black IBL). The environment cases were up to
  116-180 levels off and now match within 1.
- sRGB textures use sRGB GPU formats, so the GPU decodes before filtering and
  generated mipmaps average linear values, like WebGL `SRGB8_ALPHA8`. A
  black/white sRGB checker in its last mip rendered 127 instead of 188, and
  magnified sRGB edges differed by up to 71 levels. Generated mipmaps now round
  to nearest.
- Normal maps use the Three.js tangent frames: vertex tangents only for
  geometries with a `tangent` attribute, else the `getTangentFrame` derivative
  frame (zero for constant UVs, so WebGL ignores such normal maps);
  `DoubleSide` back faces flip the tangent and bitangent, `BackSide` keeps the
  bitangent sign, and bump maps carry `faceDirection`, which stays 1 for
  `BackSide`. Back faces of double-sided normal-mapped surfaces were mirrored
  (up to 47 levels).
- A `metalnessMap` alone no longer sets roughness from its green channel, and a
  `roughnessMap` alone no longer sets metalness from its blue channel, as these
  are separate slots in Three.js (up to 31 and 60 levels on a test sphere).
- Texture orientation: `flipY = true` textures with `offset`, `repeat`, or
  `rotation` were mirrored vertically; MeshMatcapMaterial matcaps with
  `flipY = true` and MToon matcaps with glTF (`flipY = false`) textures were
  upside down; equirectangular backgrounds now honor `flipY`, and cube
  textures (backgrounds and environments) are mirrored like Three.js
  `flipEnvMap = -1`, while CubeCamera captures stay unmirrored like render
  targets. CubeTexture faces may be `DataTexture` objects.
- Fog mixes the output-encoded fog color like Three.js. MToon outlines are lit
  with the outward normal, as three-vrm does. Material, emissive, Phong
  specular, light, and vertex colors above 1 are no longer clamped before tone
  mapping. Texture backgrounds without the sRGB transfer are tone mapped like
  Three.js backgrounds; because `Renderer.toneMapping` defaults to
  `ACESFilmicToneMapping` in this package, linear and HDR texture backgrounds
  now get ACES unless tone mapping is off (npcify sets `NoToneMapping`).
- Added `test:parity`, run on every CI platform: 42 scenes, 559 sample pixels
  compared with Chrome WebGL output of Three.js r180 and three-vrm 3.4.4
  (`test/parity-references.json`, regenerated by `generate:parity-reference`;
  SwiftShader differs from the committed GPU values by at most 1 level) within
  2 levels, or 3 near specular highlights and derivative tangent frames. 0.4.4
  fails 40 of the 42 cases.
- Test expectations that encoded 0.4.4 output were rechecked against Three.js
  r180 (Chrome WebGL replicas for the orientation, BackSide, legacy env-map,
  transmission, and background cases) and updated: image-based-light fixtures
  in the corpus, conformance, and glTF tests use 64x32 equirectangular maps or
  16 px cube faces; environment-rotation checks expect the r180 orientation
  (the reflected +Z direction samples `u = 0.75`) and turn by PI instead of a
  quarter turn onto a color boundary; Lambert, Phong, and Toon ignore
  `scene.environment`; legacy Phong env maps add or multiply their lit color;
  normal-map tests with constant UVs use nearly constant UVs so the tangent
  frame exists; BackSide/DoubleSide checks expect the r180 equalities;
  highlight and clearcoat thresholds use r180 values (a smooth texel
  saturates, a clearcoat reflects 4 %); texture-background sampling checks set
  `NoToneMapping`; the RollerCoaster shadow range follows the exact sRGB
  curve; transmission and dispersion thresholds accept both renderers. Browser
  references are unchanged because they are WebGL output; all 109 golden
  assertions pass, and the mean difference over the 104 Linux x64 fixtures
  drops from 2.44 to 1.98 (for example, `physical-ibl-shadow` from 11.99 to
  0.53 and `avatar-like-skinned-toon` from 8.36 to 1.96).
- With npcify's VRMs (same scene and cameras in Chrome and natively, no MSAA),
  the mean channel difference drops from 0.17-3.03 to 0.00-0.36 levels; the
  rest is texture detail from CPU skinning precision.
- Three.js r181-r183 changed standard/physical lighting (DFG lookup texture,
  multi-scattering for direct light) and added scene-environment lighting for
  Lambert and Phong. This release follows r180; WebGL output of those versions
  differs by up to 24 levels for PBR and 43 for Lambert/Phong with an
  environment.
- Known remaining differences: `RectAreaLight` (approximation, mean 30 levels
  on a test sphere), iridescence (8.8), transmission (41), and
  `backgroundBlurriness` (5.2; Three.js blurs cube and equirectangular
  backgrounds with PMREM and does not blur 2D backgrounds). Render targets
  store tone-mapped, output-encoded colors (Three.js stores linear colors
  without tone mapping: 128 instead of 188 for linear 0.5). Separate
  `metalnessMap` and `roughnessMap` textures share the `metalnessMap`
  texture; legacy env-map cubes ignore the source filter and mipmaps;
  `UVMapping` environments are treated as equirectangular (Three.js gives them
  no IBL); physical extension texture packs still decode sRGB on the CPU; and
  `Renderer.shadowMap.enabled` still defaults to true.

## 0.4.4

- Lit materials now use Three.js r155+ physical light units for indirect
  diffuse light. AmbientLight, HemisphereLight, LightProbe, and light-map
  irradiance reach Standard, Physical, Lambert, Phong, and Toon materials as
  `irradiance * diffuse / PI`; Standard/Physical diffuse excludes metalness,
  and `aoMap` applies to all of these terms. 0.4.3 used the full ambient color
  without the `1 / PI` and also lit metals with it: a white
  `MeshStandardMaterial` plane under AmbientLight 0.7 and DirectionalLight 1.2
  rendered 241 instead of the 172 of Three.js r180 WebGL, and creator VRM
  faces clipped to white under brighter lights. They now match the browser
  within 2 levels.
- Ambient lights are summed as color × intensity (0.4.3 clamped the summed
  colors) and also apply with an environment map (0.4.3 dropped them). A
  visible AmbientLight, also with zero intensity, turns off the renderer's
  no-light preview fallback. The fallback stays for lit materials in scenes
  without any light source; a light map now counts as a light source.
- HemisphereLight takes its sky direction from the normalized light world
  position, as Three.js does, instead of from its rotation. This also applies
  to Pixiv MToon.
- Standard/Physical direct diffuse no longer has a Fresnel weight, as in
  Three.js `RE_Direct_Physical` (about 4 % brighter for dielectrics).
- Added `test:lighting`, run on every CI platform, with expected values
  checked against Three.js r180 and r183 WebGL output. `test:mtoon` adds
  three-vrm 3.4.4 regressions for shading shift textures (sRGB decode of its
  color-texture assignment, generated-face edge/inside values) and for lit and
  shade factors changed after a `VRMC_materials_mtoon` load and before the
  first frame; these MToon paths already matched in 0.4.3.
- Browser references are unchanged because they are WebGL output. All 109
  golden assertions pass against both committed reference sets; for example,
  `skinned-morphed-plane` drops from a mean diff of 5.90 to 0.28 and
  `mesh-standard-displacement-map` from 7.25 to 2.16. Tests that assumed the
  old ambient scale now multiply ambient intensities by PI, light metallic
  glTF samples with a neutral environment map, or render default-material
  geometry checks as dielectrics.
- `material.dithering`, `material.precision`, `wireframeLinewidth`,
  `wireframeLinecap`, and `wireframeLinejoin` are no longer validated because
  they have no native effect; invalid values are ignored instead of failing.
- Known remaining differences: sRGB output uses a 2.2 gamma curve, so very
  dark tones are up to about 8 levels lighter than WebGL; direct specular
  keeps a Schlick-GGX geometry term, so off-normal metal highlights differ by
  a few levels; and `scene.environment` image-based lighting renders brighter
  than Three.js and also lights Lambert, Phong, and Toon materials, which
  Three.js does not.

## 0.4.3

- Replaced native per-frame byte fingerprints with XXH3 for texture, mesh,
  and uniform caches. Full payload validation is retained, including in-place
  pixel edits with Three.js `needsUpdate`; this is a local cache key, not an asset
  integrity or security hash.
- Cache CopyShader/OutputShader classification by exact GLSL source in a bounded
  map, avoiding repeated whitespace scans of unchanged MToon shaders. Replacing
  the source still changes material support checks immediately.
- Added a reused-renderer regression for live texture and shader replacement.
  Output semantics and golden tolerances are unchanged; existing browser
  references remain authoritative for this performance-only release.

## 0.4.2

- Replaced the generic toon approximation for Pixiv MToon with its own native
  lighting path: authored shade color/texture, shading shift and toony factors,
  rim/matcap textures and expression factors, and VRM0 shade clamping. Ambient
  irradiance now uses the same Lambert normalization as Pixiv WebGL, avoiding
  washed-out skin and clothing. World- and screen-coordinate outlines extrude
  back faces using the authored width texture and outline color/lighting mix.
- Shade/rim maps use direct GPU texture uploads and color decoding instead
  of repeated CPU PBR texture packing. Constant-color outlines skip lighting
  textures. Independent texture transforms and UV channels have regressions.
- Fixed transformed SkinnedMesh geometry and normals: CPU skinning returns
  mesh-local vertices, so the object world transform must still be applied.
- Added targeted regressions for lighting, dynamic factors/textures, outlines,
  and transformed skinning. UV animation and debug modes remain unsupported.
- A same-model, same-pose WebGL comparison at 600×720 reduced mean RGB error
  from 44.04 to 1.65 out of 255 in the consuming NPCify application. Its private
  model is not committed. Regenerated all 104 WebGL corpus images with Three.js
  r183 and passed all 109 golden assertions without changing tolerances. The
  generator now accepts r183's unpacked distance shader as well as the older
  packed output. Existing committed Linux x64/macOS arm64 references also pass
  and remain unchanged; other platforms retain the documented no-reference
  skip path. Targeted MToon tests now run on every CI platform.

## 0.4.1

- Added a native toon surface adapter for Pixiv `MToonMaterial`, fixing real
  VRM loads failing at the `ShaderMaterial` boundary. Base-color textures,
  color/opacity expression bindings, alpha testing, normal/emissive maps,
  sidedness, and vertex-color opt-out use the existing native material path.
  The original material and its uniforms are retained, including live updates.
- MToon parity remains partial: shading uses native Three.js toon lighting;
  authored shade ramps, rim lighting, matcaps, UV animation, and extruded
  outlines are not translated. Outline draw groups are omitted instead of
  incorrectly painting their unextruded surfaces over the avatar.
- Added tests using the real optional Pixiv loader and committed Seed-san
  avatar, plus texture-alpha, live color/opacity, vertex-color, outline-group,
  and unsupported generic shader regression coverage.

## 0.4.0

- Moved pooled render, conversion completion, and diagnostic readback waits off
  N-API/libuv async work onto one renderer-owned media thread. Pooled render and
  conversion now wait once for the exact final submission instead of creating
  two global completion bubbles. Synchronous reservation also occurs before
  JS scene extraction, preserving fixed-capacity `error`/`drop-newest`
  scheduling under overload.
- Added capability-gated `i420-planes` and `GpuFramePool.renderI420()`: GPU
  BT.601 limited-range conversion, tight Y/U/V packing, only 1.5 B/pixel CPU
  readback, preallocated per-slot GPU/readback resources, and reusable exact
  caller buffers. Added a real optional `@roamhq/wrtc` source test across every
  packaged platform, running on the production Node 20 runtime. Linux and
  macOS additionally verify the sink dimensions and bytes. Windows cannot make
  that second assertion because `@roamhq/wrtc` 0.10.0 corrupts RTCVideoSink
  dimensions on Node 20 and 24, while accepting the same source frame. The
  consumer receives a documented plain `{ width, height, data }` frame rather
  than renderer-specific native metadata; the rest of renderer CI remains on
  Node 24.
- On Apple M4/Metal/Node 24 with `UV_THREADPOOL_SIZE=1`, the released 0.3.0
  1080p NV12 pool averaged 3.169 ms; 0.4.0 averaged 1.598 ms after removing the
  second completion bubble. An unrelated PBKDF2 probe changed from 0.535 ms
  idle / 5.212 ms during a 4K pooled frame to 0.409 ms / 0.038 ms. The new
  1080p packed-I420 benchmark read 3,110,400 bytes instead of 8,294,400 bytes.
- In the same environment, a 100-frame `@roamhq/wrtc` run averaged 2.986 ms for
  legacy RGBA readback + libyuv conversion + `onFrame`, versus 1.772 ms for GPU
  packed I420 + `onFrame` (1.69x throughput, with renderer caller-buffer reuse).
- Added a Linux Vulkan single-device prerequisite bootstrap that safely enables
  the external-memory, DMA-BUF, DRM-modifier, foreign-queue, and semaphore-fd
  extensions when available, and reports that state separately from support.
  DMA-BUF/encoder surfaces remain unavailable until a VA-created surface can be
  imported, synchronized, encoded, lifetime-tested, and fd-leak-tested on
  matched AMD amdgpu/VCN hardware; no unusable VkImage or fd is exposed.
- In a production-equivalent container on the matched AMD amdgpu/VCN host,
  Vulkan reported `encoderSurface.prerequisitesReady=true` while correctly
  keeping encoder-surface/DMA-BUF support false. All 10 GPU media tests passed.
  A 720x720, 120-frame run (after 20 warm-up frames) reduced mean/p95 output
  time from 1.702/2.302 ms for legacy RGBA to 0.996/1.034 ms for packed I420,
  and reduced readback from 2,073,600 to 777,600 bytes per frame with one fixed
  allocation reused for the remaining 139 submissions.

## 0.3.0

- Added a genuinely asynchronous, fixed-capacity `GpuFramePool` with default
  triple buffering, synchronous pre-libuv reservation, `error`/`drop-newest`
  overflow behavior, reuse statistics, deterministic close, and no per-frame
  output surface allocation after warm-up.
- Added real GPU compute conversion to truthful `nv12-planes` and optional
  `p010-planes` outputs. Both expose separate Y and interleaved UV textures,
  BT.709 limited-range/centered-chroma metadata, and validated plane content;
  P010 uses upper-10-bit word placement.
- Added explicit per-plane native handle, dimensions, logical row semantics,
  backend state restoration, external-use acknowledgement, and unsafe-slot
  retirement contracts.
- Kept DMA-BUF, IOSurface/CVPixelBuffer, shared D3D12, and encoder-native
  multi-planar surface capabilities false with wgpu 29-specific blockers rather
  than presenting separate textures as portable encoder surfaces.

## 0.2.0

- Added capability-gated `Renderer.renderGpuFrame()` output for a leased,
  submission-complete native GPU texture without CPU RGBA readback. Borrowed
  Metal, Vulkan, and D3D12 handles have explicit same-device lifetime rules.
- Added the future DMA-BUF lease surface with precise unsupported capability
  reporting. Current wgpu-managed Vulkan textures are not falsely advertised as
  exportable because their allocations lack external-memory flags.
- Split large Rust, TypeScript, JavaScript test, and WGSL sources into real
  modules and added a repository-wide 800-line source guard.

## 0.1.11

- Package metadata now targets `0.1.11` for a compatibility release that restores conformance coverage against Three.js `0.183.x`.
- The renderer backend and conformance suite now cover the CommonRenderer timestamp, bind group, DOM element, XR, and example module surface changes introduced by the Three.js `0.183.x` upgrade.

## 0.1.10

- Package metadata now targets `0.1.10` for a metadata-only npm publish that refreshes the npm README and keyword list from the GitHub package metadata.
- The renderer package README is now kept below npm registry README metadata limits and links to the full GitHub compatibility and loader documentation.

## 0.1.9

- Reusable `Renderer` instances now retain native mesh buffers after a seed render and send compact native mesh references for unchanged, cacheable geometry on later frames. This reduces repeated JS-to-native geometry payloads for transform-heavy animation with mostly static mesh attributes.
- The cache is conservative: meshes that need native vertex re-preparation for displacement, normal maps, bump maps, clearcoat normal maps, or anisotropy continue sending full geometry payloads.
- Package metadata now targets `0.1.9` for the root package and optional native binary packages.
