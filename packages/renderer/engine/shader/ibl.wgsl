// Image-based lighting and specular BRDF terms ported from Three.js r187 (MIT):
// bsdfs, lights_physical_pars_fragment, and envmap_physical_pars_fragment. The PMREM cube
// comes from the GPU port of PMREMGenerator (renderer/pmrem_gpu.rs, shader/pmrem.wgsl).

const RECIPROCAL_PI: f32 = 0.3183098861837907;
const BRDF_EPSILON: f32 = 1e-6;

fn f_schlick(f0: vec3<f32>, f90: f32, dot_vh: f32) -> vec3<f32> {
  // Optimized variant (presented by Epic at SIGGRAPH '13), as in Three.js F_Schlick.
  let fresnel = exp2((-5.55473 * dot_vh - 6.98316) * dot_vh);
  return f0 * (1.0 - fresnel) + vec3<f32>(f90 * fresnel);
}

fn f_schlick_scalar(f0: f32, f90: f32, dot_vh: f32) -> f32 {
  let fresnel = exp2((-5.55473 * dot_vh - 6.98316) * dot_vh);
  return f0 * (1.0 - fresnel) + f90 * fresnel;
}

fn v_ggx_smith_correlated(alpha: f32, dot_nl: f32, dot_nv: f32) -> f32 {
  let a2 = alpha * alpha;
  let gv = dot_nl * sqrt(a2 + (1.0 - a2) * dot_nv * dot_nv);
  let gl = dot_nv * sqrt(a2 + (1.0 - a2) * dot_nl * dot_nl);
  return 0.5 / max(gv + gl, BRDF_EPSILON);
}

fn d_ggx(alpha: f32, dot_nh: f32) -> f32 {
  let a2 = alpha * alpha;
  let denom = dot_nh * dot_nh * (a2 - 1.0) + 1.0;
  return RECIPROCAL_PI * a2 / (denom * denom);
}

// Three.js BRDF_GGX without anisotropy: F * (V * D), alpha = roughness^2.
fn brdf_ggx(L: vec3<f32>, V: vec3<f32>, N: vec3<f32>, f0: vec3<f32>, f90: f32, roughness: f32) -> vec3<f32> {
  let alpha = roughness * roughness;
  let H = normalize(L + V);
  let dot_nl = saturate(dot(N, L));
  let dot_nv = saturate(dot(N, V));
  let dot_nh = saturate(dot(N, H));
  let dot_vh = saturate(dot(V, H));
  return f_schlick(f0, f90, dot_vh) * (v_ggx_smith_correlated(alpha, dot_nl, dot_nv) * d_ggx(alpha, dot_nh));
}

fn v_ggx_smith_correlated_anisotropic(
  alpha_t: f32,
  alpha_b: f32,
  dot_tv: f32,
  dot_bv: f32,
  dot_tl: f32,
  dot_bl: f32,
  dot_nv: f32,
  dot_nl: f32,
) -> f32 {
  let gv = dot_nl * length(vec3<f32>(alpha_t * dot_tv, alpha_b * dot_bv, dot_nv));
  let gl = dot_nv * length(vec3<f32>(alpha_t * dot_tl, alpha_b * dot_bl, dot_nl));
  return 0.5 / max(gv + gl, BRDF_EPSILON);
}

fn d_ggx_anisotropic(alpha_t: f32, alpha_b: f32, dot_nh: f32, dot_th: f32, dot_bh: f32) -> f32 {
  let a2 = alpha_t * alpha_b;
  let v = vec3<f32>(alpha_b * dot_th, alpha_t * dot_bh, a2 * dot_nh);
  let w2 = a2 / dot(v, v);
  return RECIPROCAL_PI * a2 * w2 * w2;
}

// Three.js BRDF_GGX with USE_ANISOTROPY: alphaB is roughness^2, T/B are the anisotropy directions.
fn brdf_ggx_anisotropic(
  L: vec3<f32>,
  V: vec3<f32>,
  N: vec3<f32>,
  f0: vec3<f32>,
  f90: f32,
  roughness: f32,
  alpha_t: f32,
  anisotropy_t: vec3<f32>,
  anisotropy_b: vec3<f32>,
) -> vec3<f32> {
  let alpha = roughness * roughness;
  let H = normalize(L + V);
  let dot_nl = saturate(dot(N, L));
  let dot_nv = saturate(dot(N, V));
  let dot_nh = saturate(dot(N, H));
  let dot_vh = saturate(dot(V, H));
  let visibility = v_ggx_smith_correlated_anisotropic(
    alpha_t, alpha,
    dot(anisotropy_t, V), dot(anisotropy_b, V),
    dot(anisotropy_t, L), dot(anisotropy_b, L),
    dot_nv, dot_nl,
  );
  let distribution = d_ggx_anisotropic(alpha_t, alpha, dot_nh, dot(anisotropy_t, H), dot(anisotropy_b, H));
  return f_schlick(f0, f90, dot_vh) * (visibility * distribution);
}

// Three.js D_Charlie, V_Neubelt, and BRDF_Sheen.
fn d_charlie(roughness: f32, dot_nh: f32) -> f32 {
  // Three.js: alpha = roughness^2 with roughness >= 0.0001; the floor only keeps a zero
  // sheenRoughnessMap texel finite.
  let alpha = max(roughness * roughness, 1e-8);
  let inv_alpha = 1.0 / alpha;
  let cos2h = dot_nh * dot_nh;
  let sin2h = max(1.0 - cos2h, 0.0078125);
  return (2.0 + inv_alpha) * pow(sin2h, inv_alpha * 0.5) / (2.0 * PI);
}

fn v_neubelt(dot_nv: f32, dot_nl: f32) -> f32 {
  return saturate(1.0 / (4.0 * (dot_nl + dot_nv - dot_nl * dot_nv)));
}

fn brdf_sheen(L: vec3<f32>, V: vec3<f32>, N: vec3<f32>, sheen_color: vec3<f32>, sheen_roughness: f32) -> vec3<f32> {
  let H = normalize(L + V);
  let dot_nl = saturate(dot(N, L));
  let dot_nv = saturate(dot(N, V));
  let dot_nh = saturate(dot(N, H));
  return sheen_color * (d_charlie(sheen_roughness, dot_nh) * v_neubelt(dot_nv, dot_nl));
}

// Three.js IBLSheenBRDF: the hemispherical albedo of the Charlie sheen lobe (curve fit).
fn ibl_sheen_brdf(N: vec3<f32>, V: vec3<f32>, roughness: f32) -> f32 {
  let dot_nv = saturate(dot(N, V));
  let r2 = roughness * roughness;
  let r_inv = 1.0 / (roughness + 0.1);
  let a = -1.9362 + 1.0678 * roughness + 0.4573 * r2 - 0.8469 * r_inv;
  let b = -0.6014 + 0.5538 * roughness - 0.4670 * r2 - 0.1255 * r_inv;
  return saturate(exp(a * dot_nv + b));
}

// Three.js EnvironmentBRDF with the DFG lookup table.
fn environment_brdf(N: vec3<f32>, V: vec3<f32>, specular_color: vec3<f32>, specular_f90: f32, roughness: f32) -> vec3<f32> {
  let fab = dfg_lut(roughness, saturate(dot(N, V)));
  return specular_color * fab.x + specular_f90 * fab.y;
}

// Three.js computeMultiscattering: x = single scattering, y = multiple scattering.
struct Multiscattering {
  single: vec3<f32>,
  multi: vec3<f32>,
};

fn compute_multiscattering(fab: vec2<f32>, specular_color: vec3<f32>, specular_f90: f32) -> Multiscattering {
  let fss_ess = specular_color * fab.x + specular_f90 * fab.y;
  let ess = fab.x + fab.y;
  let ems = 1.0 - ess;
  let favg = specular_color + (vec3<f32>(1.0) - specular_color) * 0.047619;
  let fms = fss_ess * favg / (vec3<f32>(1.0) - ems * favg);
  return Multiscattering(fss_ess, fms * ems);
}

fn compute_specular_occlusion(dot_nv: f32, ambient_occlusion: f32, roughness: f32) -> f32 {
  return saturate(pow(dot_nv + ambient_occlusion, exp2(-16.0 * roughness - 1.0)) - 1.0 + ambient_occlusion);
}

// Three.js geometryViewDir in world space: the camera's +Z axis for orthographic cameras.
fn view_direction(world_pos: vec3<f32>) -> vec3<f32> {
  if uniforms.camera_pos.w > 0.5 {
    return normalize(vec3<f32>(uniforms.view[0].z, uniforms.view[1].z, uniforms.view[2].z));
  }
  return normalize(uniforms.camera_pos.xyz - world_pos);
}

// Three.js envMapRotation applied to a world-space lookup direction.
fn rotate_environment_direction(direction: vec3<f32>) -> vec3<f32> {
  return uniforms.env_rotation[0].xyz * direction.x
    + uniforms.env_rotation[1].xyz * direction.y
    + uniforms.env_rotation[2].xyz * direction.z;
}

// Three.js r187 roughnessToMip, the inverse of PMREMGenerator.lodToRoughness;
// env_params.x is ENVMAP_MAX_LOD.
fn roughness_to_mip(roughness: f32) -> f32 {
  let r = clamp(roughness, 0.0, 1.0);
  return uniforms.env_params.x * r * (2.0 - r);
}

fn sample_pmrem(direction: vec3<f32>, mip: f32) -> vec3<f32> {
  return textureSampleLevel(t_env_pmrem, s_ibl, direction, mip).rgb;
}

// Three.js getIBLIrradiance: PI * the roughest PMREM level * envMapIntensity.
fn ibl_irradiance(N: vec3<f32>) -> vec3<f32> {
  return PI * sample_pmrem(rotate_environment_direction(N), uniforms.env_params.x) * uniforms.ibl_params.x;
}

// Three.js getIBLRadiance: the reflection vector leans toward the normal with roughness^4.
fn ibl_radiance(V: vec3<f32>, N: vec3<f32>, roughness: f32) -> vec3<f32> {
  let r2 = roughness * roughness;
  let reflect_vec = normalize(mix(reflect(-V, N), N, r2 * r2));
  return sample_pmrem(rotate_environment_direction(reflect_vec), roughness_to_mip(roughness)) * uniforms.ibl_params.x;
}

// Three.js getIBLAnisotropyRadiance: the bent normal for anisotropic reflections.
fn ibl_anisotropy_radiance(V: vec3<f32>, N: vec3<f32>, roughness: f32, bitangent: vec3<f32>, anisotropy: f32) -> vec3<f32> {
  var bent_normal = cross(bitangent, V);
  bent_normal = normalize(cross(bent_normal, bitangent));
  let weight = 1.0 - anisotropy * (1.0 - roughness);
  bent_normal = normalize(mix(bent_normal, N, weight * weight * weight * weight));
  return ibl_radiance(V, bent_normal, roughness);
}

// Unblurred environment for legacy MeshBasic/Lambert/Phong envMap lookups (WebGLCubeMaps).
fn legacy_environment_color(direction: vec3<f32>) -> vec3<f32> {
  return textureSampleLevel(t_env_cube, s_ibl, rotate_environment_direction(direction), 0.0).rgb;
}
