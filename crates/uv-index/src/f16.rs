//! Pure-Rust IEEE 754 binary16 (`fp16`) conversion helpers for `vec_full_blobs`.

/// Converts an `f32` value to IEEE 754 binary16 (`u16` bit pattern) with round-to-nearest-even.
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        // NaN or Inf
        if mant != 0 {
            return sign | 0x7e00 | ((mant >> 13) as u16).max(1);
        }
        return sign | 0x7c00;
    }

    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        return sign | 0x7c00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - half_exp) as u32;
        let rounded = m + (1_u32 << (shift - 1));
        return sign | ((rounded >> shift) as u16);
    }

    let half_mant = (mant + 0x0000_0fff + ((mant >> 13) & 1)) >> 13;
    if half_mant >= 0x0400 {
        let next_exp = half_exp + 1;
        if next_exp >= 31 {
            return sign | 0x7c00;
        }
        return sign | ((next_exp as u16) << 10);
    }

    sign | ((half_exp as u16) << 10) | (half_mant as u16)
}

/// Converts an IEEE 754 binary16 (`u16` bit pattern) back to `f32`.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);

    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal half-precision number
            let mut m = mant;
            let mut e = 127_u32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        if mant == 0 {
            sign | 0x7f80_0000
        } else {
            sign | 0x7fc0_0000 | (mant << 13)
        }
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };

    f32::from_bits(f32_bits)
}

/// Encodes a slice of `f32` values into little-endian `fp16` bytes.
pub fn encode_f16_slice(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
    }
    out
}

/// Decodes little-endian `fp16` bytes into `Vec<f32>`.
pub fn decode_f16_bytes(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for &chunk in bytes.as_chunks::<2>().0 {
        out.push(f16_to_f32(u16::from_le_bytes(chunk)));
    }
    out
}
