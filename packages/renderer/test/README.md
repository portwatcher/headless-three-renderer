# Tests

Test suite for `@headless-three/renderer`, using Node's built-in test runner (`node --test`).

## Running

```bash
npm run build        # or: npm run build:debug  (faster, dev)
npm test
```

The tests require the native binary (`headless_three_renderer.*.node`) to be built and the TypeScript `dist/` to be generated. `npm run build` produces both.

## What is covered

- **`smoke.test.mjs`** — module loads, `Renderer` can be constructed, loader/avatar helper exports are present, basic scenes render to correctly-sized PNG buffers, renderer instances are reusable.
- **`docs.test.mjs`** — public Markdown links resolve, the release checklist keeps compatibility/golden-reference gates documented, and the Khronos glTF Sample Asset Coverage doc stays synchronized with the committed `gltf.test.mjs` fixture constants.
- **`gltf.test.mjs`** — local glTF fixtures load geometry/materials, vertex colors, morph targets, skinning attributes, encoded data-URI textures, GLB bufferView images, minimal synthetic, generated humanoid, practical full-avatar, and real external VRM/VRMA extension fixtures, external image files, external buffers, URI-encoded local filenames with spaces, texture color-role metadata, and committed Khronos glTF Sample Assets through the exported local glTF helper, including large textured architectural scenes, WebP image payloads, diffuse-transmission metadata, volume-scatter metadata, legacy spec-gloss metadata, animation-pointer metadata, clearcoat/transmission variant metadata, material variants, animation clips, external and embedded compressed-image failure guidance, the loader plugin/configuration hook, and render through the documented Node loader setup.
- **`corpus.test.mjs`** — generated representative scenes render without crashes and produce visible non-background pixels for transparent layers, custom blend equations/factors, 4x-MSAA alpha-to-coverage, stencil-masked render state, camera/object/light layer filtering, ArrayCamera/CubeCamera outputs including update capture, focused depth/distance material output, Standard displacement output, 2D/equirectangular/cube and packed CubeUV background textures plus renderer-only raw and CubeUV cube background textures, signed raw DataTextures, browser-reference alpha/AO/emissive/Phong specular explicit texture matrices and light-map texture coverage, toon texture-slot routing, toon alpha-map cutouts, LightProbe lit-material models, renderer-only LightProbe/environment material models, material env maps including renderer-only CubeUV cube and packed CubeUV material env maps, mask/object-id/normal/depth render modes, renderer-only MRT render-mode attachments, ShadowMaterial opacity scaling, output color-space conversion, and fog opt-out, skinned/morphed geometry, avatar-style toon/skinned combinations, physical IBL + shadows, renderer-only physical clearcoat, sheen, specular, anisotropy, iridescence, and transmission/thickness maps, browser-reference mixed directional/spot/point shadow lights and shadow-map gating plus renderer-only custom/source shadow displacement maps, renderer-only sprite/point billboard point-light shadows, browser-reference LineBasicMaterial selected UV-channel routing, renderer-only custom-distance and LineLoop dashed lines, instanced points/lines plus renderer-only Line/LineLoop no-bridge checks, browser-reference BatchedMesh instance/range/repack/indexed-group/group/culling-opt-out/sort fixtures plus renderer-only multi-source group offsets, LOD/groups, and pathological geometry.
- **`lighting.test.mjs`** — Three.js r155+ physical light units for lit materials: ambient, summed ambient colors, hemisphere direction, LightProbe, light-map, AO, and metalness terms of indirect diffuse, the no-light fallback boundary, ambient light with an environment map, and direct PBR diffuse, with expected values checked against Three.js r180/r183 WebGL output.
- **`parity.test.mjs`** — WebGL parity for the lighting model, output, and textures: 42 scenes from `parity-cases.mjs` (scene helpers in `parity-scenes.mjs`) cover the sRGB output curve, sRGB texture filtering and mipmaps, texture transforms with `flipY`, matcaps, direct PBR (`BRDF_GGX`), single `metalnessMap`/`roughnessMap` slots, clearcoat, sheen, orthographic view directions, PMREM scene environments (also equirectangular maps narrower than 64 px and cube faces smaller than 16 px, which get no image-based light), material envMaps, the scene environment that Lambert/Phong/Toon ignore, equirectangular backgrounds and tone-mapped linear backgrounds, fog, HDR colors, normal-map and BackSide/DoubleSide bump-map frames, and MToon matcaps/outlines. Sample pixels must match `parity-references.json`, which holds Chrome WebGLRenderer output of Three.js r180 with @pixiv/three-vrm 3.4.4, within 2 levels (3 near specular highlights and derivative-based tangent frames). See [Parity References](#parity-references).
- **`mtoon.test.mjs`** — real Pixiv three-vrm 3.4.4 `MToonMaterial` behavior: lighting factors, shade/rim/matcap textures, outlines, skinned transforms, shading shift textures with the sRGB decode of three-vrm's color-texture assignment, and `VRMC_materials_mtoon` factors changed after load and before the first frame (`mtoon-face-gltf.mjs` builds the glTF fixture).
- **`golden.test.mjs`** — browser-reference comparison for the generated corpus. It uses committed platform references when `browser-reference/references/<platform>-<arch>/` exists, accepts explicit `HEADLESS_THREE_BROWSER_REFERENCE_DIR` inputs, requires the committed Linux x64 references in CI, runs automatically on platforms with committed default references, and otherwise skips platforms without committed references.
- **`scale.test.mjs`** — 1,936-mesh, 512-group material-array mesh, 2,048-group nested hierarchy plus 256 visible meshes, mixed 144-mesh raw-texture/light, 7,056-instance, 2,048-BatchedMesh packed-instance, 4,096-point billboard, 2,048 separate transformed `Points` objects, 2,048-sprite billboard, 4,032-wide-line-segment, 2,048 separate transformed line objects, 225-map raw texture-heavy, 169-map encoded texture-heavy, 512 x 512 raw texture, 512 x 512 output-size, and supported 64-light budget scenes render; generated NodePerformanceTest-shaped glTF graphs with 10,000 nodes/meshes/materials/texture definitions load; and larger visible non-ambient light sets fail clearly.
- **`scenes.test.mjs`** — scene-level invariants: `rgba` format produces `width * height * 4` bytes, meshes cover reasonable portions of the frame, different materials produce different pixel statistics, LOD distance/zoom/hysteresis selection behaves consistently, EffectComposer helper flows including CopyShader passes and OutputPass render through target readback, examples helpers cover generated/debris geometry, transform, morph-animation, collision math, and utility paths, PBR scenes show lighting gradients, line/point topologies render without error, empty scene renders background color.

The default harness intentionally tests **invariants** (dimensions, color statistics, non-emptiness) rather than exact pixel matches, so the same suite passes across Metal / Vulkan / DX12 / llvmpipe without per-platform snapshot drift.
The generated corpus, committed Linux x64 and macOS arm64 browser references, minimal local glTF fixtures, committed humanoid/full-avatar VRM/VRMA fixtures, and committed Khronos glTF Sample Assets are broader no-crash/visibility sweeps and run in CI; browser references for the remaining supported platforms remain future work.

## CI software rendering

On Linux CI runners without a GPU, `mesa-vulkan-drivers` provides `lavapipe` (software Vulkan) which wgpu auto-selects. The CI workflow installs it in the test job.

## Browser Reference Corpus

`test/browser-reference/index.html` renders the WebGL-compatible subset of the generated corpus with `THREE.WebGLRenderer` in a real browser and offers one PNG download per fixture plus `manifest.json`. Each fixture pre-clears the full canvas before applying viewport/scissor settings so saved PNGs do not retain pixels from earlier fixtures, fixture-level background/environment controls are applied to the browser scene before rendering, browser-default `NoToneMapping` state is recorded in the generated manifest, supported linear `outputColorSpace` aliases are normalized while unsupported values fail during generation, mask/object-id/normal/depth render modes use WebGL-compatible material overrides, and MeshDistanceMaterial main-pass references receive synthetic distance uniforms plus the renderer's red-distance output convention. Renderer-only corpus fixtures, such as Three.js features that WebGLRenderer cannot reference or fixture coverage without committed browser references, still run through `test:corpus`. Serve the repository root with any static server, open the page, and save the downloaded files into a local reference directory:

```bash
# from the repository root
python3 -m http.server 4173
# open http://localhost:4173/packages/renderer/test/browser-reference/
```

For reproducible local generation, install Playwright only in the workspace
where you are regenerating references, then run the optional headless wrapper:

```bash
pnpm add -D playwright
pnpm exec playwright install chromium
pnpm -C packages/renderer run generate:browser-reference -- --output test/browser-reference/references/<platform>-<arch>
```

Alternatively, point the wrapper at an installed Chrome or Chromium executable:

```bash
pnpm -C packages/renderer run generate:browser-reference -- --browser-executable "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --output test/browser-reference/references/<platform>-<arch>
```

Compare those browser PNGs against the headless renderer with:

```bash
HEADLESS_THREE_BROWSER_REFERENCE_DIR=/path/to/browser-pngs pnpm run test:golden
```

If references are committed under `packages/renderer/test/browser-reference/references/<platform>-<arch>/`,
`pnpm run test:golden` detects that platform directory without the environment
variable.

The harness defaults to a mean RGBA tolerance of `18`. Use
`HEADLESS_THREE_REFERENCE_MAX_MEAN_DIFF` to override that policy for ad hoc
local comparisons against a chosen browser/GPU reference platform.
Set `HEADLESS_THREE_REQUIRE_BROWSER_REFERENCES=1` in CI when golden references are expected to be present; without it, `test:golden` keeps the no-reference skip mode for platforms where references have not been committed yet.

## Parity References

`parity-references.json` comes from `browser-reference/parity.html`, rendered by Chrome with
Three.js r187 (the lighting model of this renderer and the package's three dev dependency; the
generator refuses other revisions) and @pixiv/three-vrm 3.4.4. The committed values come from
Chrome 158 on Apple Metal through ANGLE. To regenerate:

```bash
pnpm -C packages/renderer run generate:parity-reference -- --browser-executable "/path/to/chrome"
# compare another GPU or SwiftShader without writing:
pnpm -C packages/renderer run generate:parity-reference -- --browser-executable "/path/to/chrome" --swiftshader --check test/parity-references.json
```

The golden browser references (`browser-reference/references/<platform>`) come from the same
three release through `generate:browser-reference` on SwiftShader; the linux-x64 set was
rendered in a linux/amd64 container with Google Chrome.

## Adding visual-regression snapshots (optional)

Pixel-accurate snapshots are not committed by default because they differ across GPU backends. If you want to add them for a single canonical platform, prefer browser-generated references from `test/browser-reference/`, save them under the platform reference directory, and keep `HEADLESS_THREE_BROWSER_REFERENCE_DIR` for ad hoc local comparisons.

Scale-test counts and platform notes are documented in [`docs/scale-budgets.md`](../../../docs/scale-budgets.md).
