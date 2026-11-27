@group(0) @binding(0) var rgba_source: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> packed_nv12: array<u32>;

fn code(value: f32) -> u32 {
    return u32(clamp(value, 0.0, 255.0) + 0.5);
}

fn sample_rgb(pixel: u32, width: u32) -> vec3<f32> {
    return textureLoad(rgba_source, vec2<i32>(i32(pixel % width), i32(pixel / width)), 0).rgb;
}

fn luma(pixel: u32, width: u32) -> u32 {
    return code(16.0 + 219.0 * dot(sample_rgb(pixel, width), vec3<f32>(0.299, 0.587, 0.114)));
}

fn chroma(index: u32, width: u32, luma_length: u32) -> u32 {
    if (index >= luma_length / 2u) {
        return 0u;
    }
    let top = index % width + (index / width) * width * 2u;
    let rgb = (sample_rgb(top, width) + sample_rgb(top + 1u, width) +
        sample_rgb(top + width, width) + sample_rgb(top + width + 1u, width)) * 0.25;
    let cb = dot(rgb, vec3<f32>(-0.168736, -0.331264, 0.5));
    let cr = dot(rgb, vec3<f32>(0.5, -0.418688, -0.081312));
    return code(128.0 + 224.0 * cb) | (code(128.0 + 224.0 * cr) << 8u);
}

@compute @workgroup_size(64)
fn convert(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    let word = id.x + id.y * groups.x * 64u;
    if (word >= arrayLength(&packed_nv12)) {
        return;
    }

    let size = textureDimensions(rgba_source, 0);
    let luma_length = size.x * size.y;
    let first = word * 4u;
    if (first < luma_length) {
        packed_nv12[word] = luma(first, size.x) |
            (luma(first + 1u, size.x) << 8u) |
            (luma(first + 2u, size.x) << 16u) |
            (luma(first + 3u, size.x) << 24u);
    } else {
        let uv = first - luma_length;
        packed_nv12[word] = chroma(uv, size.x, luma_length) |
            (chroma(uv + 2u, size.x, luma_length) << 16u);
    }
}
