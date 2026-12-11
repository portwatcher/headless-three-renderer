//! Pixel conversion for `copyExternalImageToTexture`: RGBA8 sources (decoded images,
//! ImageData-like objects, canvas readbacks) into the destination texture format.
//! The colour values keep their sRGB encoding, as a browser copy in the `srgb`
//! colour space does; an `-srgb` destination decodes them when sampled.

use wgpu::TextureFormat as F;

use super::queue::ExternalImageSource;

pub(super) fn texel_size(format: F) -> Option<u32> {
    Some(match format {
        F::R8Unorm => 1,
        F::Rg8Unorm | F::R16Float => 2,
        F::Rgba8Unorm | F::Rgba8UnormSrgb | F::Bgra8Unorm | F::Bgra8UnormSrgb | F::Rgb10a2Unorm => 4,
        F::Rg16Float | F::R32Float => 4,
        F::Rgba16Float | F::Rg32Float => 8,
        F::Rgba32Float => 16,
        _ => return None,
    })
}

/// IEEE 754 half from f32, round to nearest even.
pub(super) fn f16_bits(value: f32) -> u16 {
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
        let mantissa = mantissa | 0x80_0000;
        let shift = (14 - half_exponent) as u32;
        let half = mantissa >> shift;
        let remainder = mantissa & ((1 << shift) - 1);
        let halfway = 1 << (shift - 1);
        let round = remainder > halfway || (remainder == halfway && (half & 1) == 1);
        return sign | (half as u16 + round as u16);
    }
    let half = ((half_exponent as u32) << 10) | (mantissa >> 13);
    let remainder = mantissa & 0x1fff;
    let round = remainder > 0x1000 || (remainder == 0x1000 && (half & 1) == 1);
    sign | (half + round as u32) as u16
}

pub(super) fn convert(
    source: &ExternalImageSource,
    width: u32,
    height: u32,
    format: F,
    premultiply: bool,
) -> Vec<u8> {
    let texel = texel_size(format).unwrap_or(4) as usize;
    let mut out = Vec::with_capacity(width as usize * height as usize * texel);
    let stride = source.width as usize * 4;
    let data: &[u8] = &source.data;
    for row in 0..height {
        let source_row = if source.flip_y {
            source.height - 1 - (source.origin_y + row)
        } else {
            source.origin_y + row
        } as usize;
        let start = source_row * stride + source.origin_x as usize * 4;
        for pixel in data[start..start + width as usize * 4].chunks_exact(4) {
            let mut rgba = [pixel[0] as f32, pixel[1] as f32, pixel[2] as f32, pixel[3] as f32];
            if premultiply != source.premultiplied {
                let alpha = rgba[3] / 255.0;
                for channel in &mut rgba[..3] {
                    *channel = if premultiply {
                        *channel * alpha
                    } else if alpha > 0.0 {
                        (*channel / alpha).min(255.0)
                    } else {
                        0.0
                    };
                }
            }
            write_texel(&mut out, format, rgba);
        }
    }
    out
}

fn write_texel(out: &mut Vec<u8>, format: F, rgba: [f32; 4]) {
    let unorm8 = |value: f32| value.round().clamp(0.0, 255.0) as u8;
    let unit = |value: f32| value / 255.0;
    match format {
        F::R8Unorm => out.push(unorm8(rgba[0])),
        F::Rg8Unorm => out.extend([unorm8(rgba[0]), unorm8(rgba[1])]),
        F::Rgba8Unorm | F::Rgba8UnormSrgb => out.extend(rgba.map(unorm8)),
        F::Bgra8Unorm | F::Bgra8UnormSrgb => {
            out.extend([unorm8(rgba[2]), unorm8(rgba[1]), unorm8(rgba[0]), unorm8(rgba[3])])
        }
        F::Rgb10a2Unorm => {
            let ten = |value: f32| ((unit(value) * 1023.0).round() as u32).min(1023);
            let two = ((unit(rgba[3]) * 3.0).round() as u32).min(3);
            let packed = ten(rgba[0]) | (ten(rgba[1]) << 10) | (ten(rgba[2]) << 20) | (two << 30);
            out.extend(packed.to_le_bytes());
        }
        F::R16Float => out.extend(f16_bits(unit(rgba[0])).to_le_bytes()),
        F::Rg16Float => {
            for value in &rgba[..2] {
                out.extend(f16_bits(unit(*value)).to_le_bytes());
            }
        }
        F::Rgba16Float => {
            for value in rgba {
                out.extend(f16_bits(unit(value)).to_le_bytes());
            }
        }
        F::R32Float => out.extend(unit(rgba[0]).to_le_bytes()),
        F::Rg32Float => {
            for value in &rgba[..2] {
                out.extend(unit(*value).to_le_bytes());
            }
        }
        _ => {
            for value in rgba {
                out.extend(unit(value).to_le_bytes());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::f16_bits;

    #[test]
    fn half_conversion_matches_known_values() {
        assert_eq!(f16_bits(0.0), 0x0000);
        assert_eq!(f16_bits(1.0), 0x3c00);
        assert_eq!(f16_bits(0.5), 0x3800);
        assert_eq!(f16_bits(-2.0), 0xc000);
        assert_eq!(f16_bits(65504.0), 0x7bff);
        assert_eq!(f16_bits(1.0 / 255.0), 0x1c04);
    }
}
