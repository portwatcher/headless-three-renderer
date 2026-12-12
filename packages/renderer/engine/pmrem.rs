//! Equirectangular environment sampling on the CPU, as WebGL samples the texture: the legacy
//! environment cube (`WebGLEnvironments`) is built from it. The PMREM of Three.js r187 is
//! prefiltered on the GPU from the same source (`renderer/pmrem_gpu.rs`).

use std::f32::consts::PI;

/// Texture wrap mode of the equirectangular source, as Three.js wrapS/wrapT.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum EnvWrap {
    Clamp,
    Repeat,
    Mirror,
}

impl EnvWrap {
    pub fn from_str_opt(value: Option<&str>) -> Self {
        match value {
            Some("repeat") => Self::Repeat,
            Some("mirror") => Self::Mirror,
            _ => Self::Clamp,
        }
    }

    fn index(self, index: i64, size: i64) -> usize {
        let wrapped = match self {
            Self::Clamp => index.clamp(0, size - 1),
            Self::Repeat => index.rem_euclid(size),
            Self::Mirror => {
                let period = index.rem_euclid(2 * size);
                if period < size {
                    period
                } else {
                    2 * size - 1 - period
                }
            }
        };
        wrapped as usize
    }
}

/// How WebGL samples the equirectangular texture: `flipY`, filter, and wrap modes.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct EquirectSampling {
    /// Three.js `texture.flipY`: when true, data row 0 is the top of the image (GL row H-1).
    pub flip_y: bool,
    /// Bilinear (LinearFilter) or nearest (NearestFilter) sampling.
    pub linear: bool,
    pub wrap_s: EnvWrap,
    pub wrap_t: EnvWrap,
}

/// Linear RGB equirectangular pixels in data order, sampled like a WebGL texture.
pub struct Equirect<'a> {
    pub pixels: &'a [[f32; 3]],
    pub width: u32,
    pub height: u32,
    pub sampling: EquirectSampling,
}

impl Equirect<'_> {
    fn texel(&self, x: i64, gl_y: i64) -> [f32; 3] {
        let w = self.width as i64;
        let h = self.height as i64;
        let x = self.sampling.wrap_s.index(x, w);
        let gl_y = self.sampling.wrap_t.index(gl_y, h);
        let row = if self.sampling.flip_y {
            h as usize - 1 - gl_y
        } else {
            gl_y
        };
        self.pixels[row * self.width as usize + x]
    }

    /// `texture2D(envMap, uv)` with GL texture coordinates (v = 0 is GL row 0).
    pub fn sample(&self, u: f32, v: f32) -> [f32; 3] {
        let fx = u * self.width as f32;
        let fy = v * self.height as f32;
        if !self.sampling.linear {
            return self.texel(fx.floor() as i64, fy.floor() as i64);
        }
        let x = fx - 0.5;
        let y = fy - 0.5;
        let x0 = x.floor();
        let y0 = y.floor();
        let tx = x - x0;
        let ty = y - y0;
        let (x0, y0) = (x0 as i64, y0 as i64);
        let c00 = self.texel(x0, y0);
        let c10 = self.texel(x0 + 1, y0);
        let c01 = self.texel(x0, y0 + 1);
        let c11 = self.texel(x0 + 1, y0 + 1);
        let mut out = [0.0; 3];
        for c in 0..3 {
            let top = c00[c] + (c10[c] - c00[c]) * tx;
            let bottom = c01[c] + (c11[c] - c01[c]) * tx;
            out[c] = top + (bottom - top) * ty;
        }
        out
    }

    /// Three.js `equirectUv` for a unit direction, then `texture2D`.
    pub fn sample_direction(&self, direction: [f32; 3]) -> [f32; 3] {
        let d = normalize(direction);
        let u = d[2].atan2(d[0]) * (0.5 / PI) + 0.5;
        let v = d[1].clamp(-1.0, 1.0).asin() / PI + 0.5;
        self.sample(u, v)
    }
}

fn normalize(v: [f32; 3]) -> [f32; 3] {
    let length = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if length <= 1e-20 {
        return [0.0, 1.0, 0.0];
    }
    [v[0] / length, v[1] / length, v[2] / length]
}
