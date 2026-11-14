use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::OnceLock;
use std::time::UNIX_EPOCH;

use image::imageops::FilterType;
use image::{DynamicImage, GrayImage};
use uv_core::{RgbaImage, ThumbVariant, TsMs, UvError};
use xxhash_rust::xxh3::Xxh3;

/// Window size (64 KiB) read from the head and tail of a file for `quick_hash`.
pub const QUICK_HASH_WINDOW_BYTES: usize = 64 * 1024;

const PHASH_DCT_SIZE: usize = 32;
const PHASH_LOW_FREQ: usize = 8;

/// Computes the 128-bit `quick_hash` (`xxh3_128`) over file size, mtime, first 64 KiB, and last 64 KiB.
pub fn quick_hash(path: &Path) -> Result<[u8; 16], UvError> {
    let mut file = File::open(path)?;
    let meta = file.metadata()?;
    let size = meta.len();
    let mtime_ns = meta.modified().ok().map(system_time_to_nanos).unwrap_or(0);

    let head_len = (size as usize).min(QUICK_HASH_WINDOW_BYTES);
    let mut head = vec![0u8; head_len];
    if head_len > 0 {
        file.read_exact(&mut head)?;
    }

    if size <= QUICK_HASH_WINDOW_BYTES as u64 {
        return Ok(quick_hash_bytes(size, mtime_ns, &head, &head));
    }

    let tail_offset = size - QUICK_HASH_WINDOW_BYTES as u64;
    file.seek(SeekFrom::Start(tail_offset))?;
    let mut tail = vec![0u8; QUICK_HASH_WINDOW_BYTES];
    file.read_exact(&mut tail)?;

    Ok(quick_hash_bytes(size, mtime_ns, &head, &tail))
}

/// Pure `xxh3_128` quick-hash computation from explicit size, mtime (ns), head, and tail slices.
pub fn quick_hash_bytes(size: u64, mtime_ns: i128, head: &[u8], tail: &[u8]) -> [u8; 16] {
    let mut hasher = Xxh3::new();
    hasher.update(&size.to_le_bytes());
    hasher.update(&mtime_ns.to_le_bytes());
    hasher.update(head);
    hasher.update(tail);
    hasher.digest128().to_be_bytes()
}

/// Computes the full-file streaming 128-bit `xxh3_128` content hash.
pub fn content_hash(path: &Path) -> Result<[u8; 16], UvError> {
    let mut file = File::open(path)?;
    content_hash_reader(&mut file)
}

/// Streams bytes from any reader into a 128-bit `xxh3_128` digest.
pub fn content_hash_reader<R: Read>(reader: &mut R) -> Result<[u8; 16], UvError> {
    let mut hasher = Xxh3::new();
    let mut buf = [0u8; QUICK_HASH_WINDOW_BYTES];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.digest128().to_be_bytes())
}

/// Computes `xxh3_128` directly from an in-memory byte slice.
pub fn content_hash_bytes(bytes: &[u8]) -> [u8; 16] {
    let mut hasher = Xxh3::new();
    hasher.update(bytes);
    hasher.digest128().to_be_bytes()
}

/// Computes the hex-encoded cache key `xxh3_128(content_hash || variant || ts_ms)`.
pub fn cache_key_hex(
    content_hash: &[u8; 16],
    variant: ThumbVariant,
    ts_ms: Option<TsMs>,
) -> String {
    let variant_tag: &[u8] = match variant {
        ThumbVariant::Thumb256 => b"thumb256",
        ThumbVariant::Thumb1024 => b"thumb1024",
        ThumbVariant::Keyframe => b"keyframe",
        ThumbVariant::Poster => b"poster",
    };

    let mut hasher = Xxh3::new();
    hasher.update(content_hash);
    hasher.update(variant_tag);
    if let Some(ts) = ts_ms {
        hasher.update(&ts.to_le_bytes());
    }
    hex::encode(hasher.digest128().to_be_bytes())
}

/// Formats a 128-bit hash as lowercase 32-character hex.
pub fn hash_to_hex(hash: &[u8; 16]) -> String {
    hex::encode(hash)
}

/// Computes a 64-bit DCT perceptual hash (`pHash`) from an image file on disk.
pub fn phash_file(path: &Path) -> Result<u64, UvError> {
    let reader = image::ImageReader::open(path)?
        .with_guessed_format()
        .map_err(|e| UvError::Media(format!("failed to detect image format: {e}")))?;
    let img = reader
        .decode()
        .map_err(|e| UvError::Media(format!("failed to decode image {}: {e}", path.display())))?;
    Ok(phash_from_dynamic(&img))
}

/// Computes a 64-bit DCT perceptual hash (`pHash`) from a [`uv_core::RgbaImage`].
pub fn phash_from_rgba(img: &RgbaImage) -> Result<u64, UvError> {
    let buf =
        image::RgbaImage::from_raw(img.width, img.height, img.data.clone()).ok_or_else(|| {
            UvError::InvalidInput(format!(
                "invalid RGBA buffer length {} for {}x{}",
                img.data.len(),
                img.width,
                img.height
            ))
        })?;
    let dyn_img = DynamicImage::ImageRgba8(buf);
    Ok(phash_from_dynamic(&dyn_img))
}

/// Computes a 64-bit DCT perceptual hash (`pHash`) from a [`image::DynamicImage`].
pub fn phash_from_dynamic(img: &DynamicImage) -> u64 {
    let luma = img.to_luma8();
    phash_from_luma8(&luma)
}

/// Computes a 64-bit DCT perceptual hash (`pHash`) from a grayscale buffer, returned as `i64` for SQLite storage.
pub fn phash_i64(img: &DynamicImage) -> i64 {
    phash_from_dynamic(img) as i64
}

/// Computes a 64-bit DCT perceptual hash (`pHash`) from an 8-bit grayscale image.
///
/// The image is resized to `32x32`, transformed via a separable 2D Type-II DCT,
/// and the 63 low-frequency AC coefficients of the top-left `8x8` block are
/// thresholded against their median.
pub fn phash_from_luma8(luma: &GrayImage) -> u64 {
    if luma.width() == 0 || luma.height() == 0 {
        return 0;
    }

    let small = image::imageops::resize(
        luma,
        PHASH_DCT_SIZE as u32,
        PHASH_DCT_SIZE as u32,
        FilterType::Triangle,
    );

    let cos_table = dct_cos_table();
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;

    // 1D DCT along rows for the first PHASH_LOW_FREQ horizontal frequencies.
    let mut row_dct = [[0.0_f64; PHASH_LOW_FREQ]; PHASH_DCT_SIZE];
    for (y, row) in row_dct.iter_mut().enumerate() {
        for (u, cell) in row.iter_mut().enumerate() {
            let cu = if u == 0 { inv_sqrt2 } else { 1.0 };
            let mut sum = 0.0_f64;
            for (x, &cos_ux) in cos_table[u].iter().enumerate() {
                let px = f64::from(small.get_pixel(x as u32, y as u32).0[0]);
                sum += px * cos_ux;
            }
            *cell = cu * sum;
        }
    }

    // 1D DCT along columns for the top-left 8x8 block, skipping DC (0, 0).
    let mut ac = [0.0_f64; 63];
    let mut idx = 0usize;
    let mut max_abs = 0.0_f64;

    for (v, cos_v) in cos_table.iter().enumerate() {
        let cv = if v == 0 { inv_sqrt2 } else { 1.0 };
        for u in 0..PHASH_LOW_FREQ {
            if u == 0 && v == 0 {
                continue;
            }
            let mut sum = 0.0_f64;
            for (y, row) in row_dct.iter().enumerate() {
                sum += row[u] * cos_v[y];
            }
            let coeff = cv * sum;
            max_abs = max_abs.max(coeff.abs());
            ac[idx] = coeff;
            idx += 1;
        }
    }

    // Flat/uniform images have zero AC energy; avoid hashing floating-point noise.
    if max_abs < 1e-6 {
        return 0;
    }

    let mut sorted = ac;
    sorted.sort_by(f64::total_cmp);
    let median = sorted[sorted.len() / 2];

    let mut hash = 0_u64;
    for (bit, &coeff) in ac.iter().enumerate() {
        if coeff > median {
            hash |= 1_u64 << bit;
        }
    }
    hash
}

/// Computes the Hamming distance between two 64-bit perceptual hashes (`POPCNT`).
pub const fn hamming_distance(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

/// Computes the Hamming distance between two SQLite `INTEGER` (`i64`) perceptual hashes.
pub const fn hamming_distance_i64(a: i64, b: i64) -> u32 {
    ((a ^ b) as u64).count_ones()
}

fn dct_cos_table() -> &'static [[f64; PHASH_DCT_SIZE]; PHASH_LOW_FREQ] {
    static TABLE: OnceLock<[[f64; PHASH_DCT_SIZE]; PHASH_LOW_FREQ]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [[0.0_f64; PHASH_DCT_SIZE]; PHASH_LOW_FREQ];
        let denom = (2 * PHASH_DCT_SIZE) as f64;
        for (u, row) in t.iter_mut().enumerate() {
            for (x, cell) in row.iter_mut().enumerate() {
                let angle = std::f64::consts::PI * ((2 * x + 1) as f64) * (u as f64) / denom;
                *cell = angle.cos();
            }
        }
        t
    })
}

fn system_time_to_nanos(ts: std::time::SystemTime) -> i128 {
    match ts.duration_since(UNIX_EPOCH) {
        Ok(d) => d.as_nanos() as i128,
        Err(err) => -(err.duration().as_nanos() as i128),
    }
}
