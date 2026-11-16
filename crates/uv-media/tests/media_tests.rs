use std::fs::{self, File};
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use exif::experimental::Writer as ExifWriter;
use exif::{Field, In, Rational, Tag, Value};
use image::{DynamicImage, ImageFormat, Rgb, RgbImage, Rgba, RgbaImage as ImgRgba};
use uv_core::{
    AssetKind, CancelToken, MediaProbe, PixelFormat, SceneDetector, SceneOptions, ThumbRequest,
    ThumbVariant, Thumbnailer, UvError, VideoDecoder,
};
use uv_media::{
    DEFAULT_AUDIO_SAMPLE_RATE_HZ, DefaultMediaProbe, DefaultThumbnailer, FfmpegSceneDetector,
    FfmpegVideoDecoder, MemoryVideoDecoder, MemoryVideoSession, QUICK_HASH_WINDOW_BYTES,
    VideoDecoderConfig, aspect_ratio, build_scene_spans, cache_key_hex, compute_dominant_color,
    content_addressed_rel_path, content_hash, content_hash_bytes, content_hash_reader,
    hamming_distance, hamming_distance_i64, hash_to_hex, parse_showinfo_pts_ms, phash_file,
    phash_from_dynamic, phash_from_rgba, phash_i64, quick_hash, quick_hash_bytes,
};

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(1);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("uv_media_test_{prefix}_{pid}_{id}"));
        fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }

    fn file(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn has_ffmpeg_and_ffprobe() -> bool {
    let probe = DefaultMediaProbe::new();
    let dec = FfmpegVideoDecoder::new();
    probe.ffprobe_path().is_some() && dec.ffmpeg_path().is_some()
}

fn generate_test_mp4_with_ffmpeg(out_path: &Path) -> bool {
    let dec = FfmpegVideoDecoder::new();
    let Some(ffmpeg) = dec.ffmpeg_path() else {
        return false;
    };
    let status = Command::new(ffmpeg)
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=1.2:size=320x240:rate=15",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1.2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
        ])
        .arg(out_path)
        .status();
    matches!(status, Ok(s) if s.success() && out_path.is_file())
}

fn make_gradient_pattern(width: u32, height: u32, brightness_delta: i16) -> DynamicImage {
    let mut img = RgbImage::new(width, height);
    for y in 0..height {
        for x in 0..width {
            let fx = f64::from(x) / f64::from(width.max(1));
            let fy = f64::from(y) / f64::from(height.max(1));
            let dx = fx - 0.38;
            let dy = fy - 0.42;
            let r_dist = (dx * dx + dy * dy).sqrt();
            // Rich non-separable 2D pattern (radial + diagonal + mixed harmonics)
            let pattern = (r_dist * 10.0).cos() * 24.0
                + ((fx * 2.3 + fy * 1.7) * std::f64::consts::PI).sin() * 26.0
                + ((fx * 4.1 - fy * 3.3) * std::f64::consts::PI).cos() * 18.0
                + (fx * 0.5 - fy * 0.4) * 40.0;
            let base = (128.0 + pattern + f64::from(brightness_delta)).clamp(0.0, 255.0) as u8;
            let r = base;
            let g = (f64::from(base) * 0.78 + fx * 35.0).clamp(0.0, 255.0) as u8;
            let b = (f64::from(base) * 0.62 + fy * 45.0).clamp(0.0, 255.0) as u8;
            img.put_pixel(x, y, Rgb([r, g, b]));
        }
    }
    DynamicImage::ImageRgb8(img)
}

fn make_checkerboard(width: u32, height: u32, cell: u32) -> DynamicImage {
    let mut img = RgbImage::new(width, height);
    for y in 0..height {
        for x in 0..width {
            let v = if ((x / cell) + (y / cell)).is_multiple_of(2) {
                235
            } else {
                20
            };
            img.put_pixel(x, y, Rgb([v, v, v]));
        }
    }
    DynamicImage::ImageRgb8(img)
}

fn build_jpeg_with_exif(width: u32, height: u32, orientation: u16) -> Vec<u8> {
    let img = make_gradient_pattern(width, height, 0);
    let mut jpeg_bytes = Vec::new();
    img.to_rgb8()
        .write_to(&mut Cursor::new(&mut jpeg_bytes), ImageFormat::Jpeg)
        .expect("encode base jpeg");
    assert!(jpeg_bytes.starts_with(&[0xFF, 0xD8]));

    let f_orientation = Field {
        tag: Tag::Orientation,
        ifd_num: In::PRIMARY,
        value: Value::Short(vec![orientation]),
    };
    let f_make = Field {
        tag: Tag::Make,
        ifd_num: In::PRIMARY,
        value: Value::Ascii(vec![b"Sony".to_vec()]),
    };
    let f_model = Field {
        tag: Tag::Model,
        ifd_num: In::PRIMARY,
        value: Value::Ascii(vec![b"ILCE-7M4".to_vec()]),
    };
    let f_lens = Field {
        tag: Tag::LensModel,
        ifd_num: In::PRIMARY,
        value: Value::Ascii(vec![b"FE 35mm F1.4 GM".to_vec()]),
    };
    let f_dt = Field {
        tag: Tag::DateTimeOriginal,
        ifd_num: In::PRIMARY,
        value: Value::Ascii(vec![b"2024:06:15 14:30:00".to_vec()]),
    };
    let f_tz = Field {
        tag: Tag::OffsetTimeOriginal,
        ifd_num: In::PRIMARY,
        value: Value::Ascii(vec![b"-03:00".to_vec()]),
    };
    let f_iso = Field {
        tag: Tag::PhotographicSensitivity,
        ifd_num: In::PRIMARY,
        value: Value::Short(vec![400]),
    };
    let f_fnum = Field {
        tag: Tag::FNumber,
        ifd_num: In::PRIMARY,
        value: Value::Rational(vec![Rational { num: 14, denom: 10 }]),
    };
    let f_exp = Field {
        tag: Tag::ExposureTime,
        ifd_num: In::PRIMARY,
        value: Value::Rational(vec![Rational { num: 1, denom: 250 }]),
    };
    let f_focal = Field {
        tag: Tag::FocalLength,
        ifd_num: In::PRIMARY,
        value: Value::Rational(vec![Rational { num: 35, denom: 1 }]),
    };
    let f_lat_ref = Field {
        tag: Tag::GPSLatitudeRef,
        ifd_num: In::PRIMARY,
        value: Value::Ascii(vec![b"S".to_vec()]),
    };
    let f_lat = Field {
        tag: Tag::GPSLatitude,
        ifd_num: In::PRIMARY,
        value: Value::Rational(vec![
            Rational { num: 23, denom: 1 },
            Rational { num: 33, denom: 1 },
            Rational { num: 0, denom: 1 },
        ]),
    };
    let f_lon_ref = Field {
        tag: Tag::GPSLongitudeRef,
        ifd_num: In::PRIMARY,
        value: Value::Ascii(vec![b"W".to_vec()]),
    };
    let f_lon = Field {
        tag: Tag::GPSLongitude,
        ifd_num: In::PRIMARY,
        value: Value::Rational(vec![
            Rational { num: 46, denom: 1 },
            Rational { num: 38, denom: 1 },
            Rational { num: 0, denom: 1 },
        ]),
    };
    let f_alt_ref = Field {
        tag: Tag::GPSAltitudeRef,
        ifd_num: In::PRIMARY,
        value: Value::Byte(vec![0]),
    };
    let f_alt = Field {
        tag: Tag::GPSAltitude,
        ifd_num: In::PRIMARY,
        value: Value::Rational(vec![Rational { num: 760, denom: 1 }]),
    };

    let mut writer = ExifWriter::new();
    for f in [
        &f_orientation,
        &f_make,
        &f_model,
        &f_lens,
        &f_dt,
        &f_tz,
        &f_iso,
        &f_fnum,
        &f_exp,
        &f_focal,
        &f_lat_ref,
        &f_lat,
        &f_lon_ref,
        &f_lon,
        &f_alt_ref,
        &f_alt,
    ] {
        writer.push_field(f);
    }

    let mut tiff_buf = Cursor::new(Vec::new());
    writer
        .write(&mut tiff_buf, false)
        .expect("write exif block");
    let tiff = tiff_buf.into_inner();

    let app1_payload_len = 2 + 6 + tiff.len();
    let mut out = Vec::with_capacity(jpeg_bytes.len() + app1_payload_len + 2);
    out.extend_from_slice(&jpeg_bytes[..2]); // SOI
    out.extend_from_slice(&[0xFF, 0xE1]); // APP1 marker
    out.extend_from_slice(&(app1_payload_len as u16).to_be_bytes());
    out.extend_from_slice(b"Exif\0\0");
    out.extend_from_slice(&tiff);
    out.extend_from_slice(&jpeg_bytes[2..]);
    out
}

fn build_minimal_wav_16k_mono(duration_ms: u32) -> Vec<u8> {
    let sample_rate: u32 = 16_000;
    let channels: u16 = 1;
    let bits_per_sample: u16 = 16;
    let num_samples = (sample_rate as u64 * u64::from(duration_ms) / 1000) as usize;
    let data_len = (num_samples * 2) as u32;
    let byte_rate = sample_rate * u32::from(channels) * u32::from(bits_per_sample / 8);
    let block_align = channels * (bits_per_sample / 8);

    let mut buf = Vec::with_capacity(44 + data_len as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36 + data_len).to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16_u32.to_le_bytes());
    buf.extend_from_slice(&1_u16.to_le_bytes()); // PCM
    buf.extend_from_slice(&channels.to_le_bytes());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&block_align.to_le_bytes());
    buf.extend_from_slice(&bits_per_sample.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_len.to_le_bytes());
    buf.resize(44 + data_len as usize, 0);
    buf
}

fn mp4_box(tag: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let size = (8 + payload.len()) as u32;
    let mut out = Vec::with_capacity(size as usize);
    out.extend_from_slice(&size.to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(payload);
    out
}

fn build_minimal_mp4(width: u32, height: u32, duration_ms: u32, fps: u32) -> Vec<u8> {
    let mut ftyp_payload = Vec::new();
    ftyp_payload.extend_from_slice(b"isom");
    ftyp_payload.extend_from_slice(&512_u32.to_be_bytes());
    ftyp_payload.extend_from_slice(b"isomiso2avc1mp41");
    let ftyp = mp4_box(b"ftyp", &ftyp_payload);

    // mvhd (version 0, 100 bytes payload)
    let timescale = 1000_u32;
    let mut mvhd_payload = vec![0_u8; 96];
    mvhd_payload[12..16].copy_from_slice(&timescale.to_be_bytes());
    mvhd_payload[16..20].copy_from_slice(&duration_ms.to_be_bytes());
    let mvhd = mp4_box(b"mvhd", &mvhd_payload);

    // Video trak
    let mut tkhd_v = vec![0_u8; 84];
    tkhd_v[3] = 3;
    tkhd_v[12..16].copy_from_slice(&1_u32.to_be_bytes());
    // identity matrix at offset 40..76
    tkhd_v[40..44].copy_from_slice(&0x0001_0000_i32.to_be_bytes());
    tkhd_v[56..60].copy_from_slice(&0x0001_0000_i32.to_be_bytes());
    tkhd_v[72..76].copy_from_slice(&0x4000_0000_i32.to_be_bytes());
    tkhd_v[76..80].copy_from_slice(&(width << 16).to_be_bytes());
    tkhd_v[80..84].copy_from_slice(&(height << 16).to_be_bytes());
    let tkhd_v_box = mp4_box(b"tkhd", &tkhd_v);

    let mut mdhd_v = vec![0_u8; 24];
    let v_timescale = 90_000_u32;
    mdhd_v[12..16].copy_from_slice(&v_timescale.to_be_bytes());
    let mdhd_v_box = mp4_box(b"mdhd", &mdhd_v);

    let mut hdlr_v = vec![0_u8; 24];
    hdlr_v[8..12].copy_from_slice(b"vide");
    let hdlr_v_box = mp4_box(b"hdlr", &hdlr_v);

    let mut stsd_v = vec![0_u8; 16];
    stsd_v[4..8].copy_from_slice(&1_u32.to_be_bytes());
    stsd_v[8..12].copy_from_slice(&8_u32.to_be_bytes());
    stsd_v[12..16].copy_from_slice(b"avc1");
    let stsd_v_box = mp4_box(b"stsd", &stsd_v);

    let mut stts_v = vec![0_u8; 16];
    stts_v[4..8].copy_from_slice(&1_u32.to_be_bytes());
    stts_v[8..12].copy_from_slice(&((duration_ms * fps / 1000).max(1)).to_be_bytes());
    stts_v[12..16].copy_from_slice(&(v_timescale / fps.max(1)).to_be_bytes());
    let stts_v_box = mp4_box(b"stts", &stts_v);

    let mut stbl_v_payload = Vec::new();
    stbl_v_payload.extend_from_slice(&stsd_v_box);
    stbl_v_payload.extend_from_slice(&stts_v_box);
    let minf_v = mp4_box(b"minf", &mp4_box(b"stbl", &stbl_v_payload));
    let mut mdia_v_payload = Vec::new();
    mdia_v_payload.extend_from_slice(&mdhd_v_box);
    mdia_v_payload.extend_from_slice(&hdlr_v_box);
    mdia_v_payload.extend_from_slice(&minf_v);
    let mdia_v = mp4_box(b"mdia", &mdia_v_payload);
    let mut trak_v_payload = Vec::new();
    trak_v_payload.extend_from_slice(&tkhd_v_box);
    trak_v_payload.extend_from_slice(&mdia_v);
    let trak_v = mp4_box(b"trak", &trak_v_payload);

    // Audio trak
    let mut hdlr_a = vec![0_u8; 24];
    hdlr_a[8..12].copy_from_slice(b"soun");
    let hdlr_a_box = mp4_box(b"hdlr", &hdlr_a);
    let mut stsd_a = vec![0_u8; 16];
    stsd_a[4..8].copy_from_slice(&1_u32.to_be_bytes());
    stsd_a[8..12].copy_from_slice(&8_u32.to_be_bytes());
    stsd_a[12..16].copy_from_slice(b"mp4a");
    let minf_a = mp4_box(b"minf", &mp4_box(b"stbl", &mp4_box(b"stsd", &stsd_a)));
    let mut mdia_a_payload = Vec::new();
    mdia_a_payload.extend_from_slice(&hdlr_a_box);
    mdia_a_payload.extend_from_slice(&minf_a);
    let trak_a = mp4_box(b"trak", &mp4_box(b"mdia", &mdia_a_payload));

    let mut moov_payload = Vec::new();
    moov_payload.extend_from_slice(&mvhd);
    moov_payload.extend_from_slice(&trak_v);
    moov_payload.extend_from_slice(&trak_a);
    let moov = mp4_box(b"moov", &moov_payload);

    let mut out = Vec::new();
    out.extend_from_slice(&ftyp);
    out.extend_from_slice(&moov);
    out
}

#[test]
fn test_quick_hash_and_content_hash() {
    let dir = TempDir::new("hash");

    // Small file <= 64 KiB
    let small_path = dir.file("small.bin");
    fs::write(&small_path, b"hello ultravision").unwrap();
    let q1 = quick_hash(&small_path).unwrap();
    let q2 = quick_hash(&small_path).unwrap();
    assert_eq!(q1, q2);

    let c1 = content_hash(&small_path).unwrap();
    assert_eq!(c1, content_hash_bytes(b"hello ultravision"));
    assert_eq!(
        c1,
        content_hash_reader(&mut File::open(&small_path).unwrap()).unwrap()
    );

    // Large file > 2 * 64 KiB: middle byte changes content_hash while pure quick_hash_bytes
    // depends only on size, mtime, head 64KiB, and tail 64KiB.
    let large_path = dir.file("large.bin");
    let total_size = QUICK_HASH_WINDOW_BYTES * 3;
    let mut buf = vec![0xAA_u8; total_size];
    buf[10] = 0x11;
    buf[total_size - 10] = 0x22;
    fs::write(&large_path, &buf).unwrap();

    let q_large_a = quick_hash(&large_path).unwrap();
    let c_large_a = content_hash(&large_path).unwrap();

    // Mutate only a middle byte without touching head/tail windows.
    let mut buf_mid = buf.clone();
    buf_mid[QUICK_HASH_WINDOW_BYTES + 123] = 0x99;
    let q_pure_a = quick_hash_bytes(
        buf.len() as u64,
        1_700_000_000,
        &buf[..QUICK_HASH_WINDOW_BYTES],
        &buf[total_size - QUICK_HASH_WINDOW_BYTES..],
    );
    let q_pure_mid = quick_hash_bytes(
        buf_mid.len() as u64,
        1_700_000_000,
        &buf_mid[..QUICK_HASH_WINDOW_BYTES],
        &buf_mid[total_size - QUICK_HASH_WINDOW_BYTES..],
    );
    assert_eq!(q_pure_a, q_pure_mid);
    // Changing mtime changes quick_hash_bytes.
    let q_pure_mtime = quick_hash_bytes(
        buf.len() as u64,
        1_700_000_001,
        &buf[..QUICK_HASH_WINDOW_BYTES],
        &buf[total_size - QUICK_HASH_WINDOW_BYTES..],
    );
    assert_ne!(q_pure_a, q_pure_mtime);

    // Mutating head or tail changes both quick_hash and content_hash.
    buf_mid[total_size - 10] = 0x33;
    fs::write(&large_path, &buf_mid).unwrap();
    let q_large_b = quick_hash(&large_path).unwrap();
    let c_large_b = content_hash(&large_path).unwrap();
    assert_ne!(q_large_a, q_large_b);
    assert_ne!(c_large_a, c_large_b);

    // Cache key derivation
    let k256 = cache_key_hex(&c_large_a, ThumbVariant::Thumb256, None);
    let k1024 = cache_key_hex(&c_large_a, ThumbVariant::Thumb1024, None);
    let kframe0 = cache_key_hex(&c_large_a, ThumbVariant::Keyframe, Some(0));
    let kframe500 = cache_key_hex(&c_large_a, ThumbVariant::Keyframe, Some(500));
    assert_eq!(k256.len(), 32);
    assert_ne!(k256, k1024);
    assert_ne!(kframe0, kframe500);
}

#[test]
fn test_phash_similarity_and_hamming_distance() {
    let dir = TempDir::new("phash");
    let base = make_gradient_pattern(256, 256, 0);
    let base_path = dir.file("base.png");
    base.save(&base_path).unwrap();

    let h_base = phash_from_dynamic(&base);
    let h_file = phash_file(&base_path).unwrap();
    assert_eq!(h_base, h_file);
    assert_eq!(hamming_distance(h_base, h_file), 0);
    assert_eq!(hamming_distance_i64(phash_i64(&base), h_file as i64), 0);

    // Brightness-shifted variant -> distance <= 4
    let bright = make_gradient_pattern(256, 256, 30);
    let h_bright = phash_from_dynamic(&bright);
    let d_bright = hamming_distance(h_base, h_bright);
    assert!(
        d_bright <= 4,
        "brightness-shifted phash distance too high: {d_bright}"
    );

    // Resized variant -> distance <= 4
    let resized = base.resize_exact(128, 128, image::imageops::FilterType::Triangle);
    let h_resized = phash_from_dynamic(&resized);
    let d_resized = hamming_distance(h_base, h_resized);
    assert!(
        d_resized <= 4,
        "resized phash distance too high: {d_resized}"
    );

    // JPEG re-compressed variant -> distance <= 4
    let jpg_path = dir.file("recompressed.jpg");
    base.to_rgb8()
        .save_with_format(&jpg_path, ImageFormat::Jpeg)
        .unwrap();
    let h_jpg = phash_file(&jpg_path).unwrap();
    let d_jpg = hamming_distance(h_base, h_jpg);
    assert!(d_jpg <= 4, "jpeg phash distance too high: {d_jpg}");

    // Distinct image -> high Hamming distance
    let checker = make_checkerboard(256, 256, 16);
    let h_checker = phash_from_dynamic(&checker);
    let d_diff = hamming_distance(h_base, h_checker);
    assert!(
        d_diff > 8,
        "distinct image phash distance unexpectedly small: {d_diff}"
    );

    // Solid color image -> deterministic 0
    let solid = DynamicImage::ImageRgba8(ImgRgba::from_pixel(64, 64, Rgba([120, 40, 200, 255])));
    let uv_solid = uv_core::RgbaImage {
        width: 64,
        height: 64,
        data: solid.to_rgba8().into_raw(),
    };
    assert_eq!(phash_from_dynamic(&solid), 0);
    assert_eq!(phash_from_rgba(&uv_solid).unwrap(), 0);
}

#[test]
fn test_probe_and_exif_extraction_photo_wav_mp4() {
    let dir = TempDir::new("probe");
    let probe = DefaultMediaProbe::with_ffprobe(None);

    // 1. JPEG with EXIF
    let jpg_path = dir.file("photo_exif.jpg");
    fs::write(&jpg_path, build_jpeg_with_exif(400, 200, 6)).unwrap();

    let info = probe.probe(&jpg_path).unwrap();
    assert_eq!(info.kind, Some(AssetKind::Photo));
    assert_eq!(info.mime.as_deref(), Some("image/jpeg"));
    assert_eq!(info.width, Some(400));
    assert_eq!(info.height, Some(200));
    assert_eq!(info.orientation, Some(6));
    assert_eq!(info.rotation, Some(90));
    assert_eq!(info.has_audio, Some(false));
    assert_eq!(info.camera_make.as_deref(), Some("Sony"));
    assert_eq!(info.camera_model.as_deref(), Some("ILCE-7M4"));
    assert_eq!(info.lens.as_deref(), Some("FE 35mm F1.4 GM"));
    assert_eq!(info.iso, Some(400));
    assert!((info.f_number.unwrap() - 1.4).abs() < 0.01);
    assert_eq!(info.exposure.as_deref(), Some("1/250"));
    assert!((info.focal_len.unwrap() - 35.0).abs() < 0.01);
    assert!((info.gps_lat.unwrap() - (-23.55)).abs() < 1e-5);
    assert!((info.gps_lon.unwrap() - (-46.6333333)).abs() < 1e-4);
    assert!((info.gps_alt.unwrap() - 760.0).abs() < 1e-5);
    // 2024-06-15 14:30:00 -03:00 == 2024-06-15T17:30:00Z == 1718472600_000 ms
    assert_eq!(info.captured_at_ms, Some(1_718_472_600_000));

    // 2. Native WAV probe
    let wav_path = dir.file("tone.wav");
    fs::write(&wav_path, build_minimal_wav_16k_mono(500)).unwrap();
    let wav_info = probe.probe(&wav_path).unwrap();
    assert_eq!(wav_info.kind, Some(AssetKind::Audio));
    assert_eq!(wav_info.mime.as_deref(), Some("audio/wav"));
    assert_eq!(wav_info.duration_ms, Some(500));
    assert_eq!(wav_info.has_audio, Some(true));
    assert_eq!(wav_info.codec_audio.as_deref(), Some("pcm_s16le"));

    // 3. Native MP4 probe
    let mp4_path = dir.file("clip.mp4");
    fs::write(&mp4_path, build_minimal_mp4(1280, 720, 2000, 30)).unwrap();
    let mp4_info = probe.probe(&mp4_path).unwrap();
    assert_eq!(mp4_info.kind, Some(AssetKind::Video));
    assert_eq!(mp4_info.mime.as_deref(), Some("video/mp4"));
    assert_eq!(mp4_info.width, Some(1280));
    assert_eq!(mp4_info.height, Some(720));
    assert_eq!(mp4_info.duration_ms, Some(2000));
    assert_eq!(mp4_info.has_audio, Some(true));
    assert_eq!(mp4_info.codec_video.as_deref(), Some("h264"));
    assert_eq!(mp4_info.codec_audio.as_deref(), Some("aac"));
    assert!((mp4_info.fps.unwrap() - 30.0).abs() < 0.01);
}

#[test]
fn test_thumbnailer_256_1024_dominant_color_and_orientation() {
    let dir = TempDir::new("thumb");
    let thumb_engine = DefaultThumbnailer::with_ffmpeg(None);

    // Create 1600x1200 image with 85%+ vibrant teal (#14B4AA) and white corners
    let mut img = ImgRgba::from_pixel(1600, 1200, Rgba([20, 180, 170, 255]));
    for y in 0..200 {
        for x in 0..200 {
            img.put_pixel(x, y, Rgba([255, 255, 255, 255]));
        }
    }
    let src_path = dir.file("teal.png");
    DynamicImage::ImageRgba8(img).save(&src_path).unwrap();

    let chash = content_hash(&src_path).unwrap();
    let hex_hash = hash_to_hex(&chash);
    let rel_256 = content_addressed_rel_path(&chash, ThumbVariant::Thumb256, None, "webp");
    let rel_1024 = content_addressed_rel_path(&chash, ThumbVariant::Thumb1024, None, "webp");
    assert_eq!(
        rel_256,
        PathBuf::from(&hex_hash[0..2])
            .join(&hex_hash[2..4])
            .join(format!("{hex_hash}_256.webp"))
    );
    assert_eq!(
        rel_1024,
        PathBuf::from(&hex_hash[0..2])
            .join(&hex_hash[2..4])
            .join(format!("{hex_hash}_1024.webp"))
    );

    let out_256 = dir.path.join(&rel_256);
    let details_256 = thumb_engine
        .generate_with_details(
            &src_path,
            ThumbRequest {
                variant: ThumbVariant::Thumb256,
                max_edge_px: 256,
                ts_ms: None,
                out_path: out_256.clone(),
            },
        )
        .unwrap();
    assert_eq!(details_256.result.width, 256);
    assert_eq!(details_256.result.height, 192);
    assert!(details_256.result.bytes > 0);
    assert_eq!(
        details_256.result.dominant_color.as_deref(),
        Some("#14B4AA")
    );
    assert!((details_256.aspect_ratio - (4.0 / 3.0)).abs() < 0.01);
    let decoded_256 = image::open(&out_256).unwrap();
    assert_eq!((decoded_256.width(), decoded_256.height()), (256, 192));

    let out_1024 = dir.path.join(&rel_1024);
    let res_1024 = thumb_engine
        .thumbnail(
            &src_path,
            ThumbRequest {
                variant: ThumbVariant::Thumb1024,
                max_edge_px: 1024,
                ts_ms: None,
                out_path: out_1024.clone(),
            },
        )
        .unwrap();
    assert_eq!(res_1024.width, 1024);
    assert_eq!(res_1024.height, 768);
    assert!(out_1024.is_file());

    // EXIF orientation=6 (400x200 rotated 90 deg -> 200x400 -> 128x256 at max_edge 256)
    let rotated_jpg = dir.file("rotated.jpg");
    fs::write(&rotated_jpg, build_jpeg_with_exif(400, 200, 6)).unwrap();
    let rotated_out = dir.file("rotated_256.png");
    let rotated_res = thumb_engine
        .thumbnail(
            &rotated_jpg,
            ThumbRequest {
                variant: ThumbVariant::Thumb256,
                max_edge_px: 256,
                ts_ms: None,
                out_path: rotated_out,
            },
        )
        .unwrap();
    assert_eq!((rotated_res.width, rotated_res.height), (128, 256));

    // Small image is not upscaled
    let tiny = DynamicImage::ImageRgba8(ImgRgba::from_pixel(100, 50, Rgba([200, 40, 40, 255])));
    let tiny_path = dir.file("tiny.png");
    tiny.save(&tiny_path).unwrap();
    let tiny_res = thumb_engine
        .thumbnail(
            &tiny_path,
            ThumbRequest {
                variant: ThumbVariant::Thumb256,
                max_edge_px: 256,
                ts_ms: None,
                out_path: dir.file("tiny_256.webp"),
            },
        )
        .unwrap();
    assert_eq!((tiny_res.width, tiny_res.height), (100, 50));
    assert_eq!(tiny_res.dominant_color.as_deref(), Some("#C82828"));
    assert_eq!(aspect_ratio(100, 50), Some(2.0));
    assert_eq!(compute_dominant_color(&[]), None);
}

#[test]
fn test_scene_detection_and_memory_video_session() {
    // 1. Scene span builder & showinfo parser
    let stderr_sample = "\
[Parsed_showinfo_1 @ 000001] n:   0 pts:  45000 pts_time:1.500   pos:1234\n\
[Parsed_showinfo_1 @ 000001] n:   1 pts:  60000 pts_time:2.000   pos:2345\n\
[Parsed_showinfo_1 @ 000001] n:   2 pts: 300000 pts_time:10.000  pos:3456\n";
    let cuts = parse_showinfo_pts_ms(stderr_sample);
    assert_eq!(cuts, vec![1500, 2000, 10_000]);

    let opts = SceneOptions {
        threshold: 0.35,
        min_scene_ms: 1500,
        max_scene_ms: Some(5000),
    };
    let spans = build_scene_spans(&cuts, 12_500, &opts);
    // 2000ms cut is skipped because 2000 - 1500 < 1500;
    // 1500..10000 (8500ms) is split at max_scene_ms=5000 into 1500..6500 and 6500..10000.
    assert_eq!(spans.len(), 4);
    assert_eq!(
        (spans[0].seq, spans[0].start_ms, spans[0].end_ms),
        (0, 0, 1500)
    );
    assert_eq!(
        (spans[1].seq, spans[1].start_ms, spans[1].end_ms),
        (1, 1500, 6500)
    );
    assert_eq!(
        (spans[2].seq, spans[2].start_ms, spans[2].end_ms),
        (2, 6500, 10_000)
    );
    assert_eq!(
        (spans[3].seq, spans[3].start_ms, spans[3].end_ms),
        (3, 10_000, 12_500)
    );
    assert_eq!(spans[0].keyframe_ts_ms, 750);

    // 2. SceneDetector cancellation & native fallback
    let dir = TempDir::new("video");
    let mp4_path = dir.file("synthetic.mp4");
    fs::write(&mp4_path, build_minimal_mp4(640, 480, 7000, 30)).unwrap();

    let detector = FfmpegSceneDetector::with_binaries(None, None);
    let cancel = CancelToken::new();
    let fallback_scenes = detector.detect(&mp4_path, &opts, &cancel).unwrap();
    assert_eq!(fallback_scenes.len(), 2); // 0..5000, 5000..7000

    cancel.cancel();
    assert!(matches!(
        detector.detect(&mp4_path, &opts, &cancel),
        Err(UvError::Cancelled)
    ));

    // 3. MemoryVideoSession seek, frame-step, and audio slice
    let session_tpl =
        MemoryVideoSession::synthetic(64, 48, 10.0, 1000, PixelFormat::Rgba8, true).unwrap();
    let decoder = MemoryVideoDecoder::new(session_tpl);
    let mut session = decoder.open(&mp4_path).unwrap();
    assert_eq!(session.duration_ms(), 1000);

    let f0 = session.next_frame().unwrap().unwrap();
    assert_eq!(f0.ts_ms, 0);
    assert_eq!((f0.width, f0.height), (64, 48));
    assert_eq!(f0.data[1], 0);

    let f1 = session.next_frame().unwrap().unwrap();
    assert_eq!(f1.ts_ms, 100);
    assert_eq!(f1.data[1], 1);

    // Seek forward to 500ms -> frame index 5
    session.seek(500).unwrap();
    let f5 = session.next_frame().unwrap().unwrap();
    assert_eq!(f5.ts_ms, 500);
    assert_eq!(f5.data[1], 5);

    // Seek backward to 200ms -> frame index 2
    session.seek(200).unwrap();
    let f2 = session.next_frame().unwrap().unwrap();
    assert_eq!(f2.ts_ms, 200);
    assert_eq!(f2.data[1], 2);

    // Seek past end reaches EOF cleanly
    session.seek(2000).unwrap();
    assert!(session.next_frame().unwrap().is_none());

    // Audio slice 100..350ms -> 0.25s * 16000Hz = 4000 samples
    let audio = session.audio_samples(100..350).unwrap();
    assert_eq!(audio.sample_rate_hz, DEFAULT_AUDIO_SAMPLE_RATE_HZ);
    assert_eq!(audio.samples.len(), 4000);

    // Invalid audio range rejected
    assert!(matches!(
        session.audio_samples(std::ops::Range {
            start: 400,
            end: 200
        }),
        Err(UvError::InvalidInput(_))
    ));

    // 4. FfmpegVideoDecoder CLI args & fallback open without ffmpeg binary
    let fallback_decoder = FfmpegVideoDecoder::with_config(VideoDecoderConfig {
        ffmpeg_path: None,
        ffprobe_path: None,
        prefer_hwaccel_d3d11va: true,
        output_format: PixelFormat::Nv12,
    });
    assert!(fallback_decoder.is_hwaccel_preferred());
    let args = fallback_decoder.build_ffmpeg_decode_args(&mp4_path, 500, true);
    assert!(args.windows(2).any(|w| w == ["-hwaccel", "d3d11va"]));
    assert!(args.windows(2).any(|w| w == ["-pix_fmt", "nv12"]));

    let mut fallback_session = fallback_decoder.open(&mp4_path).unwrap();
    assert_eq!(fallback_session.duration_ms(), 7000);
    let fb_frame = fallback_session.next_frame().unwrap().unwrap();
    assert_eq!(fb_frame.format, PixelFormat::Nv12);
}

#[test]
fn test_ffmpeg_sidecar_end_to_end_when_installed() {
    if !has_ffmpeg_and_ffprobe() {
        return;
    }

    let dir = TempDir::new("ffmpeg_e2e");
    let mp4_path = dir.file("e2e_clip.mp4");
    if !generate_test_mp4_with_ffmpeg(&mp4_path) {
        return;
    }

    // Probe with ffprobe AND native parser
    let ffprobe_res = DefaultMediaProbe::new().probe(&mp4_path).unwrap();
    assert_eq!(ffprobe_res.kind, Some(AssetKind::Video));
    assert_eq!(ffprobe_res.width, Some(320));
    assert_eq!(ffprobe_res.height, Some(240));
    assert_eq!(ffprobe_res.has_audio, Some(true));
    assert!(ffprobe_res.duration_ms.unwrap_or(0) >= 1000);

    let native_res = DefaultMediaProbe::with_ffprobe(None)
        .probe(&mp4_path)
        .unwrap();
    assert_eq!(native_res.kind, Some(AssetKind::Video));
    assert_eq!(native_res.width, Some(320));
    assert_eq!(native_res.height, Some(240));
    assert_eq!(native_res.has_audio, Some(true));

    // Thumbnailer video keyframe extraction
    let thumb_out = dir.file("keyframe_256.webp");
    let thumb_res = DefaultThumbnailer::new()
        .thumbnail(
            &mp4_path,
            ThumbRequest {
                variant: ThumbVariant::Keyframe,
                max_edge_px: 256,
                ts_ms: Some(400),
                out_path: thumb_out.clone(),
            },
        )
        .unwrap();
    assert_eq!((thumb_res.width, thumb_res.height), (256, 192));
    assert!(thumb_res.dominant_color.is_some());
    assert!(thumb_out.is_file());

    // Scene detection
    let spans = FfmpegSceneDetector::new()
        .detect(&mp4_path, &SceneOptions::default(), &CancelToken::new())
        .unwrap();
    assert!(!spans.is_empty());

    // VideoDecoder (with d3d11va preference + automatic fallback if unsupported on clip)
    let mut session = FfmpegVideoDecoder::new().open(&mp4_path).unwrap();
    let f0 = session.next_frame().unwrap().unwrap();
    assert_eq!((f0.width, f0.height), (320, 240));
    assert_eq!(f0.format, PixelFormat::Rgba8);

    session.seek(500).unwrap();
    let f_seek = session.next_frame().unwrap().unwrap();
    assert!(f_seek.ts_ms >= 500);

    let audio = session.audio_samples(0..500).unwrap();
    assert_eq!(audio.sample_rate_hz, DEFAULT_AUDIO_SAMPLE_RATE_HZ);
    assert!(audio.samples.len() >= 7000);
}

fn generate_small_test_mp4(out_path: &Path) -> bool {
    let dec = FfmpegVideoDecoder::new();
    let Some(ffmpeg) = dec.ffmpeg_path() else {
        return false;
    };
    let status = Command::new(ffmpeg)
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=32x32:rate=10:duration=2",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "10",
            "-g",
            "1",
            "-keyint_min",
            "1",
            "-pix_fmt",
            "yuv420p",
        ])
        .arg(out_path)
        .status();
    matches!(status, Ok(s) if s.success() && out_path.is_file())
}

/// F3.13: d3d11va cannot decode very small streams and hands back an uninitialized surface while
/// FFmpeg exits 0. Every seek then returned that same surface, so all video keyframes of such a
/// clip looked identical. The decoder cross-checks hardware against software decode and must fall
/// back to software, returning the real, distinct frames.
#[test]
fn small_stream_hardware_garbage_falls_back_to_software() {
    if !has_ffmpeg_and_ffprobe() {
        return;
    }
    let dir = TempDir::new("small_stream");
    let mp4_path = dir.file("small_clip.mp4");
    if !generate_small_test_mp4(&mp4_path) {
        return;
    }

    let mut session = FfmpegVideoDecoder::new().open(&mp4_path).unwrap();
    let mut frames: Vec<Vec<u8>> = Vec::new();
    for ts in [100_i64, 700, 1_300, 1_900] {
        session.seek(ts).unwrap();
        let frame = session.next_frame().unwrap().unwrap();
        assert_eq!((frame.width, frame.height), (32, 32));
        frames.push(frame.data.to_vec());
    }
    for (idx, frame) in frames.iter().enumerate().skip(1) {
        assert_ne!(
            *frame, frames[0],
            "seek #{idx} returned the same frame as the first seek: hardware decode output was \
             accepted without validating it"
        );
    }
}

/// Builds a 4 s clip with four structurally distinct one-second segments (four different FFmpeg
/// test sources) so keyframe extraction can prove it returned the right frame for each timestamp.
fn generate_segmented_test_mp4(out_path: &Path) -> bool {
    let dec = FfmpegVideoDecoder::new();
    let Some(ffmpeg) = dec.ffmpeg_path() else {
        return false;
    };
    let status = Command::new(ffmpeg)
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=s=64x64:r=10:d=1",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=64x64:r=10:d=1",
            "-f",
            "lavfi",
            "-i",
            "smptebars=s=64x64:r=10:d=1",
            "-f",
            "lavfi",
            "-i",
            "rgbtestsrc=s=64x64:r=10:d=1",
            "-filter_complex",
            "[0:v][1:v][2:v][3:v]concat=n=4:v=1:a=0[v]",
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "10",
            "-g",
            "1",
            "-keyint_min",
            "1",
            "-pix_fmt",
            "yuv420p",
        ])
        .arg(out_path)
        .status();
    matches!(status, Ok(s) if s.success() && out_path.is_file())
}

fn frame_rgba_bytes(frame: &uv_core::FrameRef<'_>) -> Vec<u8> {
    let row = frame.width as usize * 4;
    let mut out = Vec::with_capacity(row * frame.height as usize);
    for y in 0..frame.height as usize {
        out.extend_from_slice(&frame.data[y * frame.stride..y * frame.stride + row]);
    }
    out
}

/// F4.3: all planned keyframes must come from one FFmpeg invocation, in order and at the right
/// timestamps, with distinct perceptual hashes.
#[test]
fn extract_frames_at_batches_all_keyframes_in_one_pass() {
    if !has_ffmpeg_and_ffprobe() {
        return;
    }
    let dir = TempDir::new("batch_extract");
    let mp4_path = dir.file("segments.mp4");
    if !generate_segmented_test_mp4(&mp4_path) {
        return;
    }

    // Software-only, so the spawn counter measures the batching instead of a hardware fallback.
    let decoder = FfmpegVideoDecoder::with_config(VideoDecoderConfig {
        prefer_hwaccel_d3d11va: false,
        ..VideoDecoderConfig::default()
    });
    let timestamps = [500_i64, 1_500, 2_500, 3_500];

    let batch_start = std::time::Instant::now();
    let before = decoder.extraction_spawn_count();
    let frames = decoder.extract_frames_at(&mp4_path, &timestamps).unwrap();
    let batch_elapsed = batch_start.elapsed();
    let spawns = decoder.extraction_spawn_count() - before;
    assert_eq!(
        spawns, 1,
        "extract_frames_at must decode every timestamp in a single ffmpeg invocation"
    );

    assert_eq!(frames.len(), timestamps.len());
    let mut hashes = Vec::with_capacity(frames.len());
    for (idx, frame) in frames.iter().enumerate() {
        let frame = frame
            .as_ref()
            .unwrap_or_else(|| panic!("no frame extracted for timestamp #{}", timestamps[idx]));
        assert_eq!((frame.width, frame.height), (64, 64));
        hashes.push(phash_from_rgba(frame).unwrap());
    }

    for i in 0..hashes.len() {
        for j in (i + 1)..hashes.len() {
            assert_ne!(
                hashes[i], hashes[j],
                "frames #{i} and #{j} must be perceptually distinct"
            );
        }
    }

    // The batched frame for each timestamp must be exactly the frame the per-seek path decodes.
    let mut session = decoder.open(&mp4_path).unwrap();
    for (idx, ts) in timestamps.iter().enumerate() {
        session.seek(*ts).unwrap();
        let seeked = session
            .next_frame()
            .unwrap()
            .unwrap_or_else(|| panic!("seek path found no frame at {ts} ms"));
        let expected = frame_rgba_bytes(&seeked);
        let actual = &frames[idx].as_ref().unwrap().data;
        assert_eq!(
            actual, &expected,
            "batched frame #{idx} does not match the frame decoded at {ts} ms"
        );
    }

    // Measurement: one batched pass versus one pass per timestamp.
    let per_call_decoder = FfmpegVideoDecoder::with_config(VideoDecoderConfig {
        prefer_hwaccel_d3d11va: false,
        ..VideoDecoderConfig::default()
    });
    let per_call_start = std::time::Instant::now();
    for ts in timestamps {
        let single = per_call_decoder
            .extract_frames_at(&mp4_path, &[ts])
            .unwrap();
        assert!(single[0].is_some(), "single-pass extraction for {ts} ms");
    }
    let per_call_elapsed = per_call_start.elapsed();
    assert_eq!(
        per_call_decoder.extraction_spawn_count(),
        timestamps.len() as u64,
        "the comparison baseline must spawn one process per timestamp"
    );
    println!(
        "F4.3: 1 batched pass = {batch_elapsed:?}; {} single passes = {per_call_elapsed:?}",
        timestamps.len()
    );
}

/// A timestamp past the end of the clip has no frame and must map to `None` instead of silently
/// returning the last frame.
#[test]
fn extract_frames_at_past_duration_returns_none() {
    if !has_ffmpeg_and_ffprobe() {
        return;
    }
    let dir = TempDir::new("batch_past_end");
    let mp4_path = dir.file("segments.mp4");
    if !generate_segmented_test_mp4(&mp4_path) {
        return;
    }

    let decoder = FfmpegVideoDecoder::with_config(VideoDecoderConfig {
        prefer_hwaccel_d3d11va: false,
        ..VideoDecoderConfig::default()
    });
    let frames = decoder
        .extract_frames_at(&mp4_path, &[500_i64, 9_000])
        .unwrap();
    assert_eq!(frames.len(), 2);
    assert!(frames[0].is_some());
    assert!(
        frames[1].is_none(),
        "timestamp 9000 ms is past the ~4 s clip and must yield None"
    );
}

/// F3.13 regression for the batched path: very small streams are the ones where d3d11va has been
/// observed to hand back an uninitialized surface while exiting 0. The batched extraction must
/// cross-check hardware against software decode, retry in software when they disagree, and always
/// return the real, distinct frames.
#[test]
fn extract_frames_at_small_stream_falls_back_to_software() {
    if !has_ffmpeg_and_ffprobe() {
        return;
    }
    let dir = TempDir::new("batch_small_stream");
    let mp4_path = dir.file("small_clip.mp4");
    if !generate_small_test_mp4(&mp4_path) {
        return;
    }

    let decoder = FfmpegVideoDecoder::new();
    let timestamps = [100_i64, 700, 1_300, 1_900];
    let frames = decoder.extract_frames_at(&mp4_path, &timestamps).unwrap();
    assert_eq!(frames.len(), timestamps.len());
    let spawns = decoder.extraction_spawn_count();
    println!("F4.3 small-stream: {spawns} extraction pass(es) (2 = hardware then software retry)");
    assert!(
        spawns <= 2,
        "extraction must retry in software at most once, spawned {spawns} passes"
    );

    let mut hashes = Vec::with_capacity(frames.len());
    for (idx, frame) in frames.iter().enumerate() {
        let frame = frame
            .as_ref()
            .unwrap_or_else(|| panic!("no frame extracted for timestamp #{}", timestamps[idx]));
        assert_eq!((frame.width, frame.height), (32, 32));
        hashes.push(phash_from_rgba(frame).unwrap());
    }
    for (idx, hash) in hashes.iter().enumerate().skip(1) {
        assert_ne!(
            *hash, hashes[0],
            "frame #{idx} matches the first frame: hardware decode garbage was accepted"
        );
    }
}
