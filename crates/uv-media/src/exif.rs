use std::fs::File;
use std::io::{BufReader, Cursor, Read, Seek};
use std::path::Path;

use exif::{Exif, In, Reader, Tag, Value};
use uv_core::{MediaInfo, UvError};

/// Extracted EXIF metadata fields normalized into UltraVision's domain types.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExifMetadata {
    pub orientation: Option<u16>,
    pub rotation: Option<i16>,
    pub captured_at_ms: Option<i64>,
    pub gps_lat: Option<f64>,
    pub gps_lon: Option<f64>,
    pub gps_alt: Option<f64>,
    pub camera_make: Option<String>,
    pub camera_model: Option<String>,
    pub lens: Option<String>,
    pub iso: Option<u32>,
    pub f_number: Option<f32>,
    pub exposure: Option<String>,
    pub focal_len: Option<f32>,
}

/// Extracts EXIF metadata from an image file on disk.
///
/// Returns `Ok(None)` when the container does not contain EXIF data.
pub fn extract_exif_from_file(path: &Path) -> Result<Option<ExifMetadata>, UvError> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    extract_exif_from_reader(&mut reader)
}

/// Extracts EXIF metadata from an in-memory container slice (JPEG/TIFF/PNG/WebP/HEIF).
pub fn extract_exif_from_bytes(bytes: &[u8]) -> Result<Option<ExifMetadata>, UvError> {
    let mut cursor = Cursor::new(bytes);
    extract_exif_from_reader(&mut cursor)
}

/// Extracts EXIF metadata from any seekable reader.
pub fn extract_exif_from_reader<R: Read + Seek>(
    reader: &mut R,
) -> Result<Option<ExifMetadata>, UvError> {
    let mut buf_reader = BufReader::new(reader);
    match Reader::new().read_from_container(&mut buf_reader) {
        Ok(exif) => Ok(Some(parse_exif(&exif))),
        Err(exif::Error::Io(io_err)) => Err(UvError::Io(io_err)),
        Err(_) => Ok(None),
    }
}

/// Parses a decoded [`exif::Exif`] container into [`ExifMetadata`].
pub fn parse_exif(exif: &Exif) -> ExifMetadata {
    let orientation = get_uint(exif, Tag::Orientation).and_then(|v| {
        if (1..=8).contains(&v) {
            Some(v as u16)
        } else {
            None
        }
    });
    let rotation = orientation.and_then(orientation_to_rotation);

    let captured_at_ms = parse_capture_datetime(exif);
    let (gps_lat, gps_lon, gps_alt) = parse_gps(exif);

    let camera_make = get_ascii(exif, Tag::Make);
    let camera_model = get_ascii(exif, Tag::Model);
    let lens = get_ascii(exif, Tag::LensModel);

    let iso = get_uint(exif, Tag::PhotographicSensitivity)
        .or_else(|| get_uint(exif, Tag::ISOSpeed))
        .or_else(|| get_uint(exif, Tag::StandardOutputSensitivity));

    let f_number = get_rational_f64(exif, Tag::FNumber).map(|v| v as f32);
    let exposure = format_exposure(exif);
    let focal_len = get_rational_f64(exif, Tag::FocalLength)
        .or_else(|| get_uint(exif, Tag::FocalLengthIn35mmFilm).map(f64::from))
        .map(|v| v as f32);

    ExifMetadata {
        orientation,
        rotation,
        captured_at_ms,
        gps_lat,
        gps_lon,
        gps_alt,
        camera_make,
        camera_model,
        lens,
        iso,
        f_number,
        exposure,
        focal_len,
    }
}

/// Merges extracted [`ExifMetadata`] into a [`uv_core::MediaInfo`] struct.
pub fn apply_exif_to_media_info(exif: &ExifMetadata, info: &mut MediaInfo) {
    if exif.orientation.is_some() {
        info.orientation = exif.orientation;
    }
    if exif.rotation.is_some() {
        info.rotation = exif.rotation;
    }
    if exif.captured_at_ms.is_some() {
        info.captured_at_ms = exif.captured_at_ms;
    }
    if exif.gps_lat.is_some() {
        info.gps_lat = exif.gps_lat;
    }
    if exif.gps_lon.is_some() {
        info.gps_lon = exif.gps_lon;
    }
    if exif.gps_alt.is_some() {
        info.gps_alt = exif.gps_alt;
    }
    if exif.camera_make.is_some() {
        info.camera_make = exif.camera_make.clone();
    }
    if exif.camera_model.is_some() {
        info.camera_model = exif.camera_model.clone();
    }
    if exif.lens.is_some() {
        info.lens = exif.lens.clone();
    }
    if exif.iso.is_some() {
        info.iso = exif.iso;
    }
    if exif.f_number.is_some() {
        info.f_number = exif.f_number;
    }
    if exif.exposure.is_some() {
        info.exposure = exif.exposure.clone();
    }
    if exif.focal_len.is_some() {
        info.focal_len = exif.focal_len;
    }
}

/// Maps EXIF orientation (`1..=8`) to clockwise rotation degrees (`0 | 90 | 180 | 270`).
pub const fn orientation_to_rotation(orientation: u16) -> Option<i16> {
    match orientation {
        1 | 2 => Some(0),
        3 | 4 => Some(180),
        5 | 6 => Some(90),
        7 | 8 => Some(270),
        _ => None,
    }
}

fn get_uint(exif: &Exif, tag: Tag) -> Option<u32> {
    exif.get_field(tag, In::PRIMARY)
        .and_then(|f| f.value.get_uint(0))
}

fn get_ascii(exif: &Exif, tag: Tag) -> Option<String> {
    let field = exif.get_field(tag, In::PRIMARY)?;
    match &field.value {
        Value::Ascii(items) => items.first().and_then(|bytes| {
            let s = String::from_utf8_lossy(bytes)
                .trim_matches('\0')
                .trim()
                .to_owned();
            if s.is_empty() { None } else { Some(s) }
        }),
        _ => None,
    }
}

fn get_rational_f64(exif: &Exif, tag: Tag) -> Option<f64> {
    let field = exif.get_field(tag, In::PRIMARY)?;
    match &field.value {
        Value::Rational(v) if !v.is_empty() && v[0].denom != 0 => Some(v[0].to_f64()),
        Value::SRational(v) if !v.is_empty() && v[0].denom != 0 => Some(v[0].to_f64()),
        _ => None,
    }
}

fn format_exposure(exif: &Exif) -> Option<String> {
    let field = exif.get_field(Tag::ExposureTime, In::PRIMARY)?;
    match &field.value {
        Value::Rational(v) if !v.is_empty() && v[0].denom != 0 && v[0].num > 0 => {
            let num = v[0].num;
            let den = v[0].denom;
            let g = gcd_u32(num, den);
            let n = num / g;
            let d = den / g;
            if n < d {
                Some(format!("{n}/{d}"))
            } else if n.is_multiple_of(d) {
                Some(format!("{}s", n / d))
            } else {
                Some(format!("{:.2}s", f64::from(n) / f64::from(d)))
            }
        }
        _ => None,
    }
}

fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

fn parse_gps(exif: &Exif) -> (Option<f64>, Option<f64>, Option<f64>) {
    let lat = parse_gps_coord(exif, Tag::GPSLatitude, Tag::GPSLatitudeRef, b'S');
    let lon = parse_gps_coord(exif, Tag::GPSLongitude, Tag::GPSLongitudeRef, b'W');
    let alt = get_rational_f64(exif, Tag::GPSAltitude).map(|val| {
        let below_sea = get_uint(exif, Tag::GPSAltitudeRef) == Some(1);
        if below_sea { -val } else { val }
    });
    (lat, lon, alt)
}

fn parse_gps_coord(exif: &Exif, coord_tag: Tag, ref_tag: Tag, neg_char: u8) -> Option<f64> {
    let field = exif.get_field(coord_tag, In::PRIMARY)?;
    let rationals = match &field.value {
        Value::Rational(v) if v.len() >= 3 => v,
        _ => return None,
    };
    if rationals[0].denom == 0 || rationals[1].denom == 0 || rationals[2].denom == 0 {
        return None;
    }
    let deg = rationals[0].to_f64();
    let min = rationals[1].to_f64();
    let sec = rationals[2].to_f64();
    let decimal = deg + min / 60.0 + sec / 3600.0;
    if !decimal.is_finite() {
        return None;
    }

    let neg = get_ascii(exif, ref_tag)
        .and_then(|s| s.bytes().next())
        .is_some_and(|b| b.to_ascii_uppercase() == neg_char);

    Some(if neg { -decimal } else { decimal })
}

fn parse_capture_datetime(exif: &Exif) -> Option<i64> {
    let (dt_str, offset_tag) = if let Some(s) = get_ascii(exif, Tag::DateTimeOriginal) {
        (s, Some(Tag::OffsetTimeOriginal))
    } else if let Some(s) = get_ascii(exif, Tag::DateTimeDigitized) {
        (s, Some(Tag::OffsetTimeDigitized))
    } else {
        let s = get_ascii(exif, Tag::DateTime)?;
        (s, Some(Tag::OffsetTime))
    };

    let offset_sec = offset_tag
        .and_then(|t| get_ascii(exif, t))
        .and_then(|o| parse_tz_offset_seconds(&o))
        .unwrap_or(0);

    parse_exif_datetime_ms(&dt_str, offset_sec)
}

/// Parses EXIF datetime `"YYYY:MM:DD HH:MM:SS"` (or ISO-8601) into Unix epoch milliseconds.
pub fn parse_exif_datetime_ms(raw: &str, tz_offset_seconds: i64) -> Option<i64> {
    let s = raw.trim();
    if s.len() < 19 {
        return None;
    }
    let bytes = s.as_bytes();
    let year: i64 = s.get(0..4)?.parse().ok()?;
    let month: i64 = s.get(5..7)?.parse().ok()?;
    let day: i64 = s.get(8..10)?.parse().ok()?;
    let hour: i64 = s.get(11..13)?.parse().ok()?;
    let min: i64 = s.get(14..16)?.parse().ok()?;
    let sec: i64 = s.get(17..19)?.parse().ok()?;

    if !(1..=12).contains(&month)
        || !(1..=31).contains(&day)
        || !(0..=23).contains(&hour)
        || !(0..=59).contains(&min)
        || !(0..=59).contains(&sec)
    {
        return None;
    }

    // Optional inline offset if string is ISO-8601 like "2024-06-15T14:30:00-03:00" or "...Z"
    let inline_offset = if bytes.len() > 19 {
        let rest = &s[19..];
        let rest_trimmed = rest.trim_start_matches(|c: char| c == '.' || c.is_ascii_digit());
        parse_tz_offset_seconds(rest_trimmed)
    } else {
        None
    };

    let effective_offset = inline_offset.unwrap_or(tz_offset_seconds);
    let days = days_from_civil(year, month, day);
    let utc_secs = days * 86_400 + hour * 3_600 + min * 60 + sec - effective_offset;
    Some(utc_secs * 1_000)
}

fn parse_tz_offset_seconds(raw: &str) -> Option<i64> {
    let s = raw.trim();
    if s.eq_ignore_ascii_case("Z") {
        return Some(0);
    }
    let (sign, rest) = if let Some(r) = s.strip_prefix('+') {
        (1_i64, r)
    } else {
        let r = s.strip_prefix('-')?;
        (-1_i64, r)
    };

    let clean: String = rest.chars().filter(|&c| c != ':').collect();
    if clean.len() < 4 {
        return None;
    }
    let hh: i64 = clean.get(0..2)?.parse().ok()?;
    let mm: i64 = clean.get(2..4)?.parse().ok()?;
    if hh > 23 || mm > 59 {
        return None;
    }
    Some(sign * (hh * 3_600 + mm * 60))
}

/// Howard Hinnant's civil-from-days inverse: days since 1970-01-01.
const fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = y - if m <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}
