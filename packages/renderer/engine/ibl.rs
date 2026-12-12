use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;

use anyhow::{Context, Result};

use crate::pmrem::{EnvWrap, Equirect, EquirectSampling};

/// Image-based lighting data, prepared on the CPU from an equirectangular HDR/LDR environment for
/// the two maps of Three.js r187 WebGLRenderer:
/// 1. the source of the PMREM (`PMREMGenerator`), which the GPU prefilters into a cube with GGX
///    mip levels (`renderer/pmrem_gpu.rs`); MeshStandardMaterial and MeshPhysicalMaterial sample
///    its radiance and irradiance, MeshLambertMaterial and MeshPhongMaterial its irradiance, and
/// 2. the unblurred cube map (`WebGLEnvironments`) for the legacy MeshBasic/Lambert/Phong envMap.
///
/// Both hold linear RGBA16F texels, so HDR values above 1 survive.
const MAX_ENV_CUBE_SIZE: u32 = 512;
const MAX_IBL_CACHE_ENTRIES: usize = 8;

static IBL_MAPS: OnceLock<Mutex<HashMap<IblCacheKey, Arc<IblMaps>>>> = OnceLock::new();

pub struct IblMaps {
    /// Legacy environment cube: 6 faces of RGBA16F texels (little-endian bytes), WebGPU face order.
    pub env_cube_faces: Vec<Vec<u8>>,
    pub env_cube_size: u32,
    /// The equirect source of the PMREM, when a material samples it.
    pub pmrem: Option<PmremSource>,
    /// Hash of the source pixels and sampling state, for GPU upload caches.
    pub content_key: u64,
}

impl IblMaps {
    /// `ENVMAP_MAX_LOD`: the last mip level of the PMREM cube (0 without a PMREM).
    pub fn pmrem_max_lod(&self) -> f32 {
        self.pmrem
            .as_ref()
            .map_or(0.0, |source| pmrem_max_lod(source.cube_size) as f32)
    }
}

/// The equirectangular environment as the PMREM generator samples it.
pub struct PmremSource {
    /// RGBA16F texels in WebGL upload order: row 0 is texture coordinate t = 0.
    pub texels: Vec<u8>,
    pub width: u32,
    pub height: u32,
    /// Face size of the PMREM cube: `PMREMGenerator._setSize`.
    pub cube_size: u32,
    pub linear: bool,
    pub wrap_s: EnvWrap,
    pub wrap_t: EnvWrap,
}

// Three.js r187 PMREMGenerator: MIN_SIZE and LOD_MIN.
const PMREM_MIN_SIZE: u32 = 256;
const PMREM_LOD_MIN: u32 = 3;

/// `PMREMGenerator._setSize`: the largest power of two not above the cube face size (a fourth of
/// an equirect's width), at least 256, so that every PMREM has its mip levels.
pub fn pmrem_cube_size(equirect_width: u32, cube_face_size: Option<u32>) -> u32 {
    let size = cube_face_size.map_or(equirect_width as f32 / 4.0, |face| face as f32);
    let floor = if size >= 1.0 {
        1u32 << (size.log2().floor() as u32).min(15)
    } else {
        0
    };
    floor.max(PMREM_MIN_SIZE)
}

/// The last PMREM mip level, whose faces are 2^LOD_MIN (8) px.
pub fn pmrem_max_lod(cube_size: u32) -> u32 {
    cube_size.trailing_zeros().saturating_sub(PMREM_LOD_MIN)
}

/// Which environment representations the scene's materials sample.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct IblNeeds {
    pub pmrem: bool,
    pub env_cube: bool,
}

/// An HDR equirect environment map stored as linear f32 RGB pixels in data order.
pub struct EnvMap {
    pub pixels: Vec<[f32; 3]>,
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct IblCacheKey {
    width: u32,
    height: u32,
    pixels_hash: u64,
    sampling: EquirectSampling,
    needs: IblNeeds,
    cube_face_size: Option<u32>,
}

impl IblCacheKey {
    fn new(env_map: &EnvMap, sampling: EquirectSampling, needs: IblNeeds, cube_face_size: Option<u32>) -> Self {
        let mut hasher = DefaultHasher::new();
        for pixel in &env_map.pixels {
            for channel in pixel {
                f32_key(*channel).hash(&mut hasher);
            }
        }
        Self {
            width: env_map.width,
            height: env_map.height,
            pixels_hash: hasher.finish(),
            sampling,
            needs,
            cube_face_size,
        }
    }

    fn content_key(&self) -> u64 {
        let mut hasher = DefaultHasher::new();
        self.hash(&mut hasher);
        hasher.finish()
    }
}

fn f32_key(value: f32) -> u32 {
    if value == 0.0 { 0 } else { value.to_bits() }
}

impl EnvMap {
    /// Decode from raw image bytes (PNG, JPEG, WebP, or HDR Radiance).
    /// Also accepts raw RGBA8 bytes if width/height hints are given.
    pub fn from_bytes(
        data: &[u8],
        width_hint: Option<u32>,
        height_hint: Option<u32>,
        is_srgb: bool,
    ) -> Result<Self> {
        let w = width_hint.unwrap_or(0);
        let h = height_hint.unwrap_or(0);

        // Raw RGBA8 bytes?
        if w > 0 && h > 0 && data.len() == (w as usize) * (h as usize) * 4 {
            let mut pixels = Vec::with_capacity((w * h) as usize);
            for i in 0..(w * h) as usize {
                pixels.push([
                    decode_ldr_environment_channel(data[i * 4], is_srgb),
                    decode_ldr_environment_channel(data[i * 4 + 1], is_srgb),
                    decode_ldr_environment_channel(data[i * 4 + 2], is_srgb),
                ]);
            }
            return Ok(Self {
                pixels,
                width: w,
                height: h,
            });
        }

        // Raw RGBA16F (half-float)? Three.js HalfFloatType = data is Float16 (2 bytes per component, 8 per pixel)
        if w > 0 && h > 0 && data.len() == (w as usize) * (h as usize) * 8 {
            let mut pixels = Vec::with_capacity((w * h) as usize);
            for i in 0..(w * h) as usize {
                let offset = i * 8;
                let r = half_to_f32(u16::from_le_bytes([data[offset], data[offset + 1]]));
                let g = half_to_f32(u16::from_le_bytes([data[offset + 2], data[offset + 3]]));
                let b = half_to_f32(u16::from_le_bytes([data[offset + 4], data[offset + 5]]));
                pixels.push([r, g, b]);
            }
            return Ok(Self {
                pixels,
                width: w,
                height: h,
            });
        }

        // Raw RGBA32F?
        if w > 0 && h > 0 && data.len() == (w as usize) * (h as usize) * 16 {
            let mut pixels = Vec::with_capacity((w * h) as usize);
            for i in 0..(w * h) as usize {
                let offset = i * 16;
                let r = f32::from_le_bytes([
                    data[offset],
                    data[offset + 1],
                    data[offset + 2],
                    data[offset + 3],
                ]);
                let g = f32::from_le_bytes([
                    data[offset + 4],
                    data[offset + 5],
                    data[offset + 6],
                    data[offset + 7],
                ]);
                let b = f32::from_le_bytes([
                    data[offset + 8],
                    data[offset + 9],
                    data[offset + 10],
                    data[offset + 11],
                ]);
                pixels.push([r, g, b]);
            }
            return Ok(Self {
                pixels,
                width: w,
                height: h,
            });
        }

        // Try decoding as an image file
        let img =
            image::load_from_memory(data).context("failed to decode environment map image")?;
        let rgba = img.to_rgba8();
        let w = rgba.width();
        let h = rgba.height();
        let raw = rgba.into_raw();
        let mut pixels = Vec::with_capacity((w * h) as usize);
        for i in 0..(w * h) as usize {
            pixels.push([
                decode_ldr_environment_channel(raw[i * 4], is_srgb),
                decode_ldr_environment_channel(raw[i * 4 + 1], is_srgb),
                decode_ldr_environment_channel(raw[i * 4 + 2], is_srgb),
            ]);
        }
        Ok(Self {
            pixels,
            width: w,
            height: h,
        })
    }
}

fn decode_ldr_environment_channel(value: u8, is_srgb: bool) -> f32 {
    let normalized = value as f32 / 255.0;
    if is_srgb {
        srgb_to_linear(normalized)
    } else {
        normalized
    }
}

/// `cube_face_size` is the face size of a cube environment that arrives as an equirect.
pub fn compute_ibl(
    env_map: &EnvMap,
    sampling: EquirectSampling,
    needs: IblNeeds,
    cube_face_size: Option<u32>,
) -> Arc<IblMaps> {
    let key = IblCacheKey::new(env_map, sampling, needs, cube_face_size);
    let cache = IBL_MAPS.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(maps) = cache
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(&key)
        .cloned()
    {
        return maps;
    }

    let maps = Arc::new(compute_ibl_uncached(
        env_map,
        sampling,
        needs,
        cube_face_size,
        key.content_key(),
    ));
    let mut guard = cache
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if guard.len() >= MAX_IBL_CACHE_ENTRIES && !guard.contains_key(&key) {
        guard.clear();
    }
    guard.entry(key).or_insert_with(|| maps.clone()).clone()
}

fn compute_ibl_uncached(
    env_map: &EnvMap,
    sampling: EquirectSampling,
    needs: IblNeeds,
    cube_face_size: Option<u32>,
    content_key: u64,
) -> IblMaps {
    let source = Equirect {
        pixels: &env_map.pixels,
        width: env_map.width,
        height: env_map.height,
        sampling,
    };
    let pmrem = needs.pmrem.then(|| pmrem_source(env_map, sampling, cube_face_size));
    let (env_cube_faces, env_cube_size) = if needs.env_cube {
        let size = env_map.height.clamp(1, MAX_ENV_CUBE_SIZE);
        (equirect_to_cube_faces(&source, size), size)
    } else {
        (vec![rgba16f_bytes(&[[0.0; 3]]); 6], 1)
    };
    IblMaps {
        env_cube_faces,
        env_cube_size,
        pmrem,
        content_key,
    }
}

fn pmrem_source(env_map: &EnvMap, sampling: EquirectSampling, cube_face_size: Option<u32>) -> PmremSource {
    let width = env_map.width as usize;
    let height = env_map.height as usize;
    let mut rows = Vec::with_capacity(width * height);
    for gl_row in 0..height {
        let row = if sampling.flip_y { height - 1 - gl_row } else { gl_row };
        rows.extend_from_slice(&env_map.pixels[row * width..(row + 1) * width]);
    }
    PmremSource {
        texels: rgba16f_bytes(&rows),
        width: env_map.width,
        height: env_map.height,
        cube_size: pmrem_cube_size(env_map.width, cube_face_size),
        linear: sampling.linear,
        wrap_s: sampling.wrap_s,
        wrap_t: sampling.wrap_t,
    }
}

/// `WebGLCubeRenderTarget.fromEquirectangularTexture`: each cube texel samples the equirect in
/// its direction. Faces follow the WebGPU order +X, -X, +Y, -Y, +Z, -Z.
fn equirect_to_cube_faces(source: &Equirect<'_>, size: u32) -> Vec<Vec<u8>> {
    thread::scope(|scope| {
        let handles = (0..6u32)
            .map(|face| {
                scope.spawn(move || {
                    let mut texels = Vec::with_capacity((size * size) as usize);
                    for y in 0..size {
                        for x in 0..size {
                            texels.push(source.sample_direction(cube_dir(face, x, y, size)));
                        }
                    }
                    rgba16f_bytes(&texels)
                })
            })
            .collect::<Vec<_>>();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("environment cube worker panicked"))
            .collect()
    })
}

/// Direction of texel (x, y) on a WebGPU cube face.
fn cube_dir(face: u32, x: u32, y: u32, size: u32) -> [f32; 3] {
    let u = (x as f32 + 0.5) / size as f32 * 2.0 - 1.0;
    let v = (y as f32 + 0.5) / size as f32 * 2.0 - 1.0;
    match face {
        0 => [1.0, -v, -u],
        1 => [-1.0, -v, u],
        2 => [u, 1.0, v],
        3 => [u, -1.0, -v],
        4 => [u, -v, 1.0],
        _ => [-u, -v, -1.0],
    }
}

fn rgba16f_bytes(texels: &[[f32; 3]]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(texels.len() * 8);
    for texel in texels {
        for value in [texel[0], texel[1], texel[2], 1.0] {
            bytes.extend_from_slice(&f32_to_f16(value).to_le_bytes());
        }
    }
    bytes
}

/// IEEE 754 binary16 with round-to-nearest-even.
pub(crate) fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x7f_ffff;
    if exponent == 0xff {
        return sign | 0x7c00 | if mantissa != 0 { 0x200 } else { 0 };
    }
    let half_exponent = exponent - 127 + 15;
    if half_exponent >= 0x1f {
        return sign | 0x7c00;
    }
    if half_exponent <= 0 {
        if half_exponent < -10 {
            return sign;
        }
        let full = mantissa | 0x80_0000;
        let shift = (14 - half_exponent) as u32;
        let truncated = full >> shift;
        let remainder = full & ((1 << shift) - 1);
        let halfway = 1 << (shift - 1);
        let rounded = if remainder > halfway || (remainder == halfway && truncated & 1 == 1) {
            truncated + 1
        } else {
            truncated
        };
        return sign | rounded as u16;
    }
    let truncated = mantissa >> 13;
    let remainder = mantissa & 0x1fff;
    let mut result = ((half_exponent as u32) << 10) | truncated;
    if remainder > 0x1000 || (remainder == 0x1000 && truncated & 1 == 1) {
        result += 1;
    }
    sign | result as u16
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn half_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x3FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign << 31);
        }
        // Subnormal
        let mut e = 0i32;
        let mut m = mant;
        while (m & 0x400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x3FF;
        let f_exp = (127 - 15 + 1 + e) as u32;
        return f32::from_bits((sign << 31) | (f_exp << 23) | (m << 13));
    }
    if exp == 31 {
        if mant == 0 {
            return f32::from_bits((sign << 31) | (0xFF << 23));
        }
        return f32::NAN;
    }
    let f_exp = exp + (127 - 15);
    f32::from_bits((sign << 31) | (f_exp << 23) | (mant << 13))
}

#[cfg(test)]
mod tests {
    use super::{EnvMap, IblCacheKey, IblNeeds, f32_to_f16, half_to_f32, pmrem_cube_size, pmrem_max_lod};
    use crate::pmrem::{EnvWrap, EquirectSampling};

    const SAMPLING: EquirectSampling = EquirectSampling {
        flip_y: false,
        linear: true,
        wrap_s: EnvWrap::Clamp,
        wrap_t: EnvWrap::Clamp,
    };
    const NEEDS: IblNeeds = IblNeeds {
        pmrem: true,
        env_cube: false,
    };

    #[test]
    fn ibl_cache_keys_track_pixels_and_sampling() {
        let env = EnvMap {
            pixels: vec![[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
            width: 2,
            height: 1,
        };
        assert_eq!(
            IblCacheKey::new(&env, SAMPLING, NEEDS, None),
            IblCacheKey::new(&env, SAMPLING, NEEDS, None)
        );
        let flipped = EquirectSampling {
            flip_y: true,
            ..SAMPLING
        };
        assert_ne!(
            IblCacheKey::new(&env, SAMPLING, NEEDS, None),
            IblCacheKey::new(&env, flipped, NEEDS, None)
        );
        let both = IblNeeds {
            pmrem: true,
            env_cube: true,
        };
        assert_ne!(
            IblCacheKey::new(&env, SAMPLING, NEEDS, None),
            IblCacheKey::new(&env, SAMPLING, both, None)
        );
        let changed_env = EnvMap {
            pixels: vec![[0.1, 0.2, 0.35], [0.4, 0.5, 0.6]],
            width: 2,
            height: 1,
        };
        assert_ne!(
            IblCacheKey::new(&env, SAMPLING, NEEDS, None),
            IblCacheKey::new(&changed_env, SAMPLING, NEEDS, None)
        );
    }

    #[test]
    fn pmrem_size_follows_three_r187() {
        // A fourth of the equirect width, as a power of two, and at least 256.
        assert_eq!(pmrem_cube_size(64, None), 256);
        assert_eq!(pmrem_cube_size(2048, None), 512);
        assert_eq!(pmrem_cube_size(3000, None), 512);
        assert_eq!(pmrem_cube_size(4096, None), 1024);
        // Cube sources use their face size.
        assert_eq!(pmrem_cube_size(32, Some(8)), 256);
        assert_eq!(pmrem_cube_size(2048, Some(512)), 512);
        assert_eq!(pmrem_max_lod(256), 5);
        assert_eq!(pmrem_max_lod(1024), 7);
    }

    #[test]
    fn half_float_conversion_round_trips_hdr_values() {
        for value in [0.0f32, 1.0, 0.5, 0.001, 12.0, 1000.0, -3.25, 6.0e-6] {
            let round_trip = half_to_f32(f32_to_f16(value));
            assert!(
                (round_trip - value).abs() <= value.abs() * 1e-3 + 1e-7,
                "{value} -> {round_trip}"
            );
        }
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(65520.0), 0x7c00);
    }
}
