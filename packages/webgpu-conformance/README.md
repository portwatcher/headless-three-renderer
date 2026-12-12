# WebGPU conformance scenes

Private workspace package (never published). It runs three.js' own
`WebGPURenderer` (`three/webgpu`), unchanged, in Node.js on
[`@headless-three/renderer/webgpu`](../../docs/webgpu.md) with two releases: three
0.187.0 with `@pixiv/three-vrm` 3.6.1 (`test/scenes-r187.test.mjs`) and three 0.180.0 with
`@pixiv/three-vrm` 3.4.4 (the aliases `three-r180` and `three-vrm-r180`,
`test/scenes-r180.test.mjs`; `lib/three-release.mjs` maps the imports for r180). Every
frame is compared with a reference of the same release (`references/r187`,
`references/r180`) rendered by the same code on
[Dawn](https://dawn.googlesource.com/dawn) through the npm `webgpu` package.

| Scene | What it covers |
| --- | --- |
| `a-lit-shadow` | `MeshStandardNodeMaterial`, an image texture (`copyExternalImageToTexture`), a mipmapped data texture, a PCF directional shadow, hemisphere and point lights |
| `b-skin-morph` | CesiumMan (skinned, textured, own animation) and AnimatedMorphCube (morph targets), four animation frames |
| `c-custom-tsl` | custom TSL: `Fn`, `Loop`, `If`, `select`, `mx_noise_float` vertex displacement, uniforms |
| `d-rtt-post` | a `RenderTarget` plus a full-screen `QuadMesh` TSL post-process |
| `e-compute` | a TSL compute node writing `instancedArray` storage, read by an instanced mesh and read back with `getArrayBufferAsync()` |
| `f-vrm-mtoon` | Seed-san (VRM 1.0) with `MToonNodeMaterial` from `@pixiv/three-vrm/nodes` 3.4.4, posed, an expression, outlines; pixel ratios 1 and 2 |

Assets are the renderer package's committed fixtures; their licences are listed in
[`docs/gltf-sample-assets.md`](../../docs/gltf-sample-assets.md) and the fixture
READMEs (Seed-san: VRM Public License 1.0).

```bash
pnpm --filter @headless-three/webgpu-conformance test
pnpm --filter @headless-three/webgpu-conformance generate:references -- --three=r187  # loads Dawn
pnpm --filter @headless-three/webgpu-conformance record:surface out.json --three=r187
pnpm --filter @headless-three/webgpu-conformance parity -- --three=r187 --pr=1,2
```

The references were rendered on Apple Metal, where Dawn and wgpu agree to the
last bit; other drivers get looser bounds in `test/scenes.test.mjs`.

`test` compares with the committed references and does not load Dawn. Only
`generate:references`, `parity` and `record:surface` load the Dawn oracle; its
prebuilt binaries (npm `webgpu` 0.6.2) need macOS 26.0 or later, Linux x64/arm64
with glibc 2.34 or later and GCC 12's libstdc++, or Windows x64/arm64. On other
hosts these scripts stop with a message that says so.
