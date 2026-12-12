// GPU port of the Three.js r187 PMREMGenerator (MIT). The environment becomes a cube
// render target whose mip levels hold GGX-prefiltered radiance, from a mirror at level 0
// to roughness 1 at the last level. Three.js renders each cube face with a box mesh;
// here each invocation writes one texel of one face (z = face) at its center direction.

const PI: f32 = 3.141592653589793;
const GGX_SAMPLES: u32 = 256u;
const INTEGRATION_SIZE: i32 = 16;

struct PmremParams {
  // Face size of the level written.
  size: u32,
  roughness: f32,
  // GGX pass: the solid-angle terms of the source mip choice that do not depend on the sample.
  lod_bias: f32,
  // Integration pass: the source mip with INTEGRATION_SIZE texels per face.
  source_lod: f32,
};

@group(0) @binding(0) var<uniform> params: PmremParams;
@group(0) @binding(1) var output: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(2) var source_equirect: texture_2d<f32>;
@group(0) @binding(3) var source_level: texture_2d_array<f32>;
@group(0) @binding(4) var source_cube: texture_cube<f32>;
@group(0) @binding(5) var source_sampler: sampler;

// Direction of texel (x, y) on a cube face, in the cube map convention that WebGL and
// WebGPU share (+X, -X, +Y, -Y, +Z, -Z).
fn texel_direction(face: u32, x: f32, y: f32, size: f32) -> vec3<f32> {
  let u = (x + 0.5) / size * 2.0 - 1.0;
  let v = (y + 0.5) / size * 2.0 - 1.0;
  switch face {
    case 0u: { return vec3<f32>(1.0, -v, -u); }
    case 1u: { return vec3<f32>(-1.0, -v, u); }
    case 2u: { return vec3<f32>(u, 1.0, v); }
    case 3u: { return vec3<f32>(u, -1.0, -v); }
    case 4u: { return vec3<f32>(u, -v, 1.0); }
    default: { return vec3<f32>(-u, -v, -1.0); }
  }
}

fn in_bounds(id: vec3<u32>) -> bool {
  return id.x < params.size && id.y < params.size && id.z < 6u;
}

// Three.js equirectUv; the equirect rows are uploaded in WebGL order (t = 0 first).
fn sample_equirect(direction: vec3<f32>) -> vec3<f32> {
  let d = normalize(direction);
  let uv = vec2<f32>(atan2(d.z, d.x) * (0.5 / PI) + 0.5, asin(clamp(d.y, -1.0, 1.0)) / PI + 0.5);
  return textureSampleLevel(source_equirect, source_sampler, uv, 0.0).rgb;
}

// PMREMEquirectangularToCubemap: four subpixel samples per texel preserve small, bright
// features. The direction derivatives are those of a 2 x 2 fragment quad.
@compute @workgroup_size(8, 8, 1)
fn equirect_to_cube(@builtin(global_invocation_id) id: vec3<u32>) {
  if !in_bounds(id) {
    return;
  }
  let size = f32(params.size);
  let x = f32(id.x);
  let y = f32(id.y);
  let direction = normalize(texel_direction(id.z, x, y, size));
  let x0 = x - f32(id.x & 1u);
  let y0 = y - f32(id.y & 1u);
  let dx = (normalize(texel_direction(id.z, x0 + 1.0, y, size)) - normalize(texel_direction(id.z, x0, y, size))) * 0.25;
  let dy = (normalize(texel_direction(id.z, x, y0 + 1.0, size)) - normalize(texel_direction(id.z, x, y0, size))) * 0.25;
  var color = sample_equirect(direction - dx - dy);
  color += sample_equirect(direction + dx - dy);
  color += sample_equirect(direction - dx + dy);
  color += sample_equirect(direction + dx + dy);
  textureStore(output, vec2<u32>(id.xy), id.z, vec4<f32>(color * 0.25, 1.0));
}

// generateMipmaps of the source cube: each texel averages 2 x 2 texels of the level above.
@compute @workgroup_size(8, 8, 1)
fn downsample(@builtin(global_invocation_id) id: vec3<u32>) {
  if !in_bounds(id) {
    return;
  }
  let base = vec2<i32>(id.xy) * 2;
  let face = i32(id.z);
  var color = textureLoad(source_level, base, face, 0).rgb;
  color += textureLoad(source_level, base + vec2<i32>(1, 0), face, 0).rgb;
  color += textureLoad(source_level, base + vec2<i32>(0, 1), face, 0).rgb;
  color += textureLoad(source_level, base + vec2<i32>(1, 1), face, 0).rgb;
  textureStore(output, vec2<u32>(id.xy), id.z, vec4<f32>(color * 0.25, 1.0));
}

fn tangent_frame(n: vec3<f32>) -> mat2x3<f32> {
  let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.z) < 0.999);
  let tangent = normalize(cross(up, n));
  return mat2x3<f32>(tangent, cross(n, tangent));
}

// PMREMGGXConvolution: GGX importance sampling with V = N (Hammersley points), each
// sample read from the source mip that matches its solid angle.
@compute @workgroup_size(8, 8, 1)
fn ggx(@builtin(global_invocation_id) id: vec3<u32>) {
  if !in_bounds(id) {
    return;
  }
  let n = normalize(texel_direction(id.z, f32(id.x), f32(id.y), f32(params.size)));
  if params.roughness < 0.001 {
    textureStore(output, vec2<u32>(id.xy), id.z, vec4<f32>(textureSampleLevel(source_cube, source_sampler, n, 0.0).rgb, 1.0));
    return;
  }
  let alpha = params.roughness * params.roughness;
  let alpha2 = alpha * alpha;
  let frame = tangent_frame(n);
  var color = vec3<f32>(0.0);
  var total_weight = 0.0;
  for (var i = 0u; i < GGX_SAMPLES; i = i + 1u) {
    let xi = vec2<f32>(f32(i) / f32(GGX_SAMPLES), f32(reverseBits(i)) * 2.3283064365386963e-10);
    let inv_q = 1.0 / (1.0 - xi.x + alpha2 * xi.x);
    let n_dot_l = (1.0 - xi.x - alpha2 * xi.x) * inv_q;
    if n_dot_l > 0.0 {
      let phi = 2.0 * PI * xi.y;
      let sin_theta = 2.0 * alpha * sqrt(xi.x * (1.0 - xi.x)) * inv_q;
      let l = n * n_dot_l + (frame[0] * cos(phi) + frame[1] * sin(phi)) * sin_theta;
      let lod = max(log2(alpha2 * inv_q) + params.lod_bias, 0.0);
      color += textureSampleLevel(source_cube, source_sampler, l, lod).rgb * n_dot_l;
      total_weight += n_dot_l;
    }
  }
  textureStore(output, vec2<u32>(id.xy), id.z, vec4<f32>(color / total_weight, 1.0));
}

// PMREMGGXIntegration: the rough levels weight every texel of a 16 px source mip with the
// GGX lobe; of two opposite texels only the one in the normal's hemisphere contributes.
@compute @workgroup_size(8, 8, 1)
fn integrate(@builtin(global_invocation_id) id: vec3<u32>) {
  if !in_bounds(id) {
    return;
  }
  let n = normalize(texel_direction(id.z, f32(id.x), f32(id.y), f32(params.size)));
  let alpha = params.roughness * params.roughness;
  let alpha2 = alpha * alpha;
  let texel_size = 2.0 / f32(INTEGRATION_SIZE);
  var color = vec3<f32>(0.0);
  var total_weight = 0.0;
  for (var face = 0; face < 3; face = face + 1) {
    for (var y = 0; y < INTEGRATION_SIZE; y = y + 1) {
      for (var x = 0; x < INTEGRATION_SIZE; x = x + 1) {
        let uv = (vec2<f32>(f32(x), f32(y)) + 0.5) * texel_size - 1.0;
        var direction = vec3<f32>(uv, 1.0);
        if face == 0 {
          direction = vec3<f32>(1.0, uv);
        } else if face == 1 {
          direction = vec3<f32>(uv.x, 1.0, uv.y);
        }
        let inv_distance = inverseSqrt(1.0 + dot(uv, uv));
        var n_dot_l = dot(n, direction);
        direction *= select(1.0, -1.0, n_dot_l < 0.0);
        n_dot_l = abs(n_dot_l) * inv_distance;
        let d = 1.0 + alpha2 + (alpha2 - 1.0) * n_dot_l;
        let weight = n_dot_l * inv_distance * inv_distance * inv_distance / (d * d);
        color += textureSampleLevel(source_cube, source_sampler, direction, params.source_lod).rgb * weight;
        total_weight += weight;
      }
    }
  }
  textureStore(output, vec2<u32>(id.xy), id.z, vec4<f32>(color / total_weight, 1.0));
}
