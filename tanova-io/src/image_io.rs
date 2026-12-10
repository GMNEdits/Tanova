//! Shared EXR and still-image I/O for Read, Write, and the disk cache.

use std::fs::{self, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use image::{DynamicImage, ImageBuffer, ImageFormat, ImageReader};
use tanova_kernel::{MemoryGovernor, NodeError};
use tanova_render::{
    BBox, Channel, ChannelPlane, EdgeMode, Format, Raster2D, TILE_PIXELS, TILE_SIZE, TileBuffer,
};

use crate::exr::{self, ExrWriteOptions};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaFormat {
    Exr,
    Png,
    Jpeg,
    Tiff,
}

impl MediaFormat {
    pub fn from_path(path: &Path) -> Option<Self> {
        match path.extension()?.to_str()?.to_ascii_lowercase().as_str() {
            "exr" => Some(Self::Exr),
            "png" => Some(Self::Png),
            "jpg" | "jpeg" => Some(Self::Jpeg),
            "tif" | "tiff" => Some(Self::Tiff),
            _ => None,
        }
    }
}

pub fn is_supported_media_file(path: &Path) -> bool {
    MediaFormat::from_path(path).is_some()
}

/// Loads stills without changing their transfer function. Read owns colorspace conversion.
pub fn load_image(path: &str, governor: Option<&MemoryGovernor>) -> Result<Raster2D, NodeError> {
    let error = |detail: &dyn std::fmt::Display| {
        NodeError::ExecutionFailed(format!("Read image {path}: {detail}"))
    };
    let label = match MediaFormat::from_path(Path::new(path)) {
        Some(MediaFormat::Exr) => return exr::load_exr(path, governor),
        Some(MediaFormat::Png) => "PNG",
        Some(MediaFormat::Jpeg) => "JPEG",
        Some(MediaFormat::Tiff) => "TIFF",
        None if exr::is_valid_exr_header(Path::new(path)) => return exr::load_exr(path, governor),
        None => return Err(error(&"unsupported image format")),
    };

    let decoded = ImageReader::open(path)
        .and_then(ImageReader::with_guessed_format)
        .map_err(|err| error(&err))?
        .decode()
        .map_err(|err| error(&err))?;
    let width = decoded.width();
    let height = decoded.height();
    match decoded {
        DynamicImage::ImageLuma16(_)
        | DynamicImage::ImageLumaA16(_)
        | DynamicImage::ImageRgb16(_)
        | DynamicImage::ImageRgba16(_) => {
            let pixels = decoded.into_rgba16();
            raster_from_pixels(label, width, height, governor, |x, y| {
                pixels.get_pixel(x, y).0.map(|v| f32::from(v) / 65535.0)
            })
        }
        DynamicImage::ImageRgb32F(_) | DynamicImage::ImageRgba32F(_) => {
            let pixels = decoded.into_rgba32f();
            raster_from_pixels(label, width, height, governor, |x, y| {
                pixels.get_pixel(x, y).0
            })
        }
        _ => {
            let pixels = decoded.into_rgba8();
            raster_from_pixels(label, width, height, governor, |x, y| {
                pixels.get_pixel(x, y).0.map(|v| f32::from(v) / 255.0)
            })
        }
    }
}

fn raster_from_pixels(
    label: &str,
    width: u32,
    height: u32,
    governor: Option<&MemoryGovernor>,
    pixel: impl Fn(u32, u32) -> [f32; 4],
) -> Result<Raster2D, NodeError> {
    let (Ok(right), Ok(top)) = (i32::try_from(width), i32::try_from(height)) else {
        return Err(NodeError::ExecutionFailed(
            "Image dimensions exceed raster bounds".into(),
        ));
    };
    let bounds = BBox::new(0, 0, right, top);
    let mut raster = Raster2D::new(
        Format::new(label, width, height, 1.0),
        bounds,
        EdgeMode::BlackOutside,
    );
    let mut planes: [ChannelPlane; 4] = std::array::from_fn(|_| ChannelPlane::new());
    for coord in bounds.tile_coords() {
        let mut samples = [(); 4].map(|_| Vec::with_capacity(TILE_PIXELS));
        let (origin_x, origin_y) = coord.origin_world();
        for local_y in 0..TILE_SIZE {
            // Edge padding repeats the last pixel so a uniform partial tile can
            // collapse too. The raster bounds still mask out-of-image samples.
            let y = (origin_y as u32 + local_y).min(height - 1);
            for local_x in 0..TILE_SIZE {
                let x = (origin_x as u32 + local_x).min(width - 1);
                for (channel, value) in samples.iter_mut().zip(pixel(x, height - 1 - y)) {
                    channel.push(value);
                }
            }
        }
        for (plane, channel) in planes.iter_mut().zip(samples) {
            plane.insert(
                coord,
                std::sync::Arc::new(TileBuffer::from_vec_or_uniform(channel, governor)?),
            );
        }
    }
    for (channel, plane) in [
        Channel::RgbaRed,
        Channel::RgbaGreen,
        Channel::RgbaBlue,
        Channel::RgbaAlpha,
    ]
    .into_iter()
    .zip(planes)
    {
        raster.insert_channel(channel, plane);
    }
    Ok(raster)
}

static NEXT_IMAGE_TEMP: AtomicU64 = AtomicU64::new(0);

/// Writes EXR, RGBA8 PNG, RGB8 JPEG, or RGBA16 TIFF according to the output suffix.
pub fn write_image_to_path(
    path: &Path,
    raster: &Raster2D,
    channels_mode: &str,
) -> Result<(), NodeError> {
    write_image_to_path_with_exr_options(path, raster, channels_mode, ExrWriteOptions::default())
}

/// Writes a native still or an EXR with the supplied EXR-only options.
pub fn write_image_to_path_with_exr_options(
    path: &Path,
    raster: &Raster2D,
    channels_mode: &str,
    exr_options: ExrWriteOptions,
) -> Result<(), NodeError> {
    let format = match MediaFormat::from_path(path) {
        Some(MediaFormat::Png) => ImageFormat::Png,
        Some(MediaFormat::Jpeg) => ImageFormat::Jpeg,
        Some(MediaFormat::Tiff) => ImageFormat::Tiff,
        Some(MediaFormat::Exr) | None => {
            return exr::write_exr_with_options(path, raster, channels_mode, exr_options);
        }
    };

    let error = |detail: &dyn std::fmt::Display| {
        NodeError::ExecutionFailed(format!("Write image {}: {detail}", path.display()))
    };
    if let Some(parent) = path.parent().filter(|dir| !dir.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|err| error(&err))?;
    }
    exr::check_free_disk_space(path, 1024 * 1024)?;

    let bounds = raster.format.to_bbox();
    let width = bounds.width().max(1) as u32;
    let height = bounds.height().max(1) as u32;
    let pixel = |x: u32, y: u32| {
        raster
            .sample_rgba(bounds.min_x + x as i32, bounds.max_y - 1 - y as i32)
            .map(|v| {
                if v.is_finite() {
                    v.clamp(0.0, 1.0)
                } else {
                    0.0
                }
            })
    };
    let data = if format == ImageFormat::Tiff {
        DynamicImage::ImageRgba16(ImageBuffer::from_fn(width, height, |x, y| {
            image::Rgba(pixel(x, y).map(|v| (v * 65535.0).round() as u16))
        }))
    } else if format == ImageFormat::Jpeg {
        DynamicImage::ImageRgb8(ImageBuffer::from_fn(width, height, |x, y| {
            let [r, g, b, _] = pixel(x, y).map(|v| (v * 255.0).round() as u8);
            image::Rgb([r, g, b])
        }))
    } else {
        DynamicImage::ImageRgba8(ImageBuffer::from_fn(width, height, |x, y| {
            image::Rgba(pixel(x, y).map(|v| (v * 255.0).round() as u8))
        }))
    };

    let serial = NEXT_IMAGE_TEMP.fetch_add(1, Ordering::Relaxed);
    let temp = path.with_file_name(format!(
        ".tanova_img_tmp_{}_{serial}.tmp",
        std::process::id()
    ));
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)
        .map_err(|err| error(&err))?;
    let result = (|| {
        let mut writer = BufWriter::new(file);
        data.write_to(&mut writer, format)
            .map_err(|err| error(&err))?;
        writer.flush().map_err(|err| error(&err))?;
        writer.get_ref().sync_all().map_err(|err| error(&err))?;
        drop(writer);
        fs::rename(&temp, path).map_err(|err| error(&err))
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

/// Checks EXR resumability or verifies a still's readable, nonempty dimensions.
pub fn is_resumable_image(path: &Path) -> bool {
    if matches!(MediaFormat::from_path(path), Some(MediaFormat::Exr) | None) {
        return exr::is_resumable_exr(path);
    }
    path.metadata()
        .is_ok_and(|meta| meta.is_file() && meta.len() > 0)
        && ImageReader::open(path)
            .ok()
            .and_then(|reader| reader.with_guessed_format().ok())
            .and_then(|reader| reader.into_dimensions().ok())
            .is_some_and(|(width, height)| width > 0 && height > 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestDir(std::path::PathBuf);

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn png_jpeg_and_16bit_tiff_round_trip_with_y_inversion_and_resume_validation() {
        let serial = NEXT_IMAGE_TEMP.fetch_add(1, Ordering::Relaxed);
        let dir = TestDir(
            std::env::temp_dir().join(format!("tanova-still-{}-{serial}", std::process::id())),
        );
        fs::create_dir_all(&dir.0).expect("fixture directory");
        let governor = MemoryGovernor::new(8 * 1024 * 1024);
        let top = [0.81234, 0.81234, 0.81234, 0.5];
        let bottom = [0.12345, 0.12345, 0.12345, 0.25];
        let raster = raster_from_pixels(
            "test",
            16,
            16,
            None,
            |_, y| {
                if y < 8 { top } else { bottom }
            },
        )
        .expect("fixture pixels");

        for (extension, format, tolerance) in [
            ("png", ImageFormat::Png, 0.5 / 255.0 + 1e-6),
            ("jpg", ImageFormat::Jpeg, 0.025),
            ("tif", ImageFormat::Tiff, 0.5 / 65535.0 + 1e-6),
        ] {
            let path = dir.0.join(format!("plate.{extension}"));
            write_image_to_path(&path, &raster, "rgba").expect("write still");
            write_image_to_path(&path, &raster, "rgba").expect("replace still");
            assert!(is_resumable_image(&path));

            let reader = ImageReader::open(&path)
                .expect("open still")
                .with_guessed_format()
                .expect("guess format");
            assert_eq!(reader.format(), Some(format));
            let encoded = reader.decode().expect("decode still");
            let encoded_top = encoded.to_rgba32f().get_pixel(8, 3).0;
            assert!((encoded_top[0] - top[0]).abs() <= tolerance);
            if format == ImageFormat::Jpeg {
                assert_eq!(encoded.color(), image::ColorType::Rgb8);
            }
            if format == ImageFormat::Tiff {
                assert_eq!(encoded.color(), image::ColorType::Rgba16);
            }

            let key = path.to_string_lossy();
            let loaded = load_image(&key, Some(&governor)).expect("read governed still");
            for (y, mut expected) in [(3, bottom), (12, top)] {
                if format == ImageFormat::Jpeg {
                    expected[3] = 1.0;
                }
                for (actual, wanted) in loaded.sample_rgba(8, y).into_iter().zip(expected) {
                    assert!(
                        (actual - wanted).abs() <= tolerance,
                        "{extension}: {actual} vs {wanted}"
                    );
                }
            }
            assert!(governor.allocated_bytes() > 0);
            drop(loaded);
            assert_eq!(governor.allocated_bytes(), 0);

            let tight = MemoryGovernor::new(TILE_PIXELS * std::mem::size_of::<f32>());
            assert!(matches!(
                load_image(&key, Some(&tight)),
                Err(NodeError::MemoryExceeded { .. })
            ));
            assert_eq!(tight.allocated_bytes(), 0);

            for invalid in [
                &fs::read(&path).expect("read encoded bytes")[..4],
                b"corrupt".as_slice(),
            ] {
                fs::write(&path, invalid).expect("write malformed still");
                assert!(!is_resumable_image(&path));
            }
        }

        let path = dir.0.join("sixteen.PNG");
        let pixel = image::Rgba([12345u16, 12345, 12345, 45001]);
        DynamicImage::ImageRgba16(ImageBuffer::from_pixel(3, 3, pixel))
            .save_with_format(&path, ImageFormat::Png)
            .expect("write 16-bit fixture");
        let raster = load_image(&path.to_string_lossy(), Some(&governor)).expect("read 16-bit PNG");
        assert_eq!(
            raster.sample_rgba(1, 1),
            pixel.0.map(|v| f32::from(v) / 65535.0)
        );
        assert_eq!(
            raster.estimated_bytes(),
            0,
            "uniform partial tiles should be free"
        );
        assert_eq!(governor.allocated_bytes(), 0);
        let float = dir.0.join("float.tiff");
        let pixel = image::Rgba([-0.25, 1.5, 0.12345678, 0.5]);
        DynamicImage::ImageRgba32F(ImageBuffer::from_pixel(1, 1, pixel))
            .save_with_format(&float, ImageFormat::Tiff)
            .expect("write float TIFF fixture");
        let (sender, events) = crossbeam_channel::unbounded();
        let cache = crate::DiskCache::new(sender);
        let key = float.to_string_lossy().into_owned();
        cache.get_or_load(key.clone(), Some(governor.clone()));
        events
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("disk worker completes");
        let crate::CacheStatus::Ready(raster) = cache.status(&key) else {
            panic!("float TIFF should load through the default disk cache");
        };
        assert_eq!(raster.sample_rgba(0, 0), pixel.0);
        assert_eq!(cache.cached_bytes(), 0);
        assert!(fs::read_dir(&dir.0).expect("list fixtures").all(|entry| {
            entry
                .expect("entry")
                .path()
                .extension()
                .is_some_and(|suffix| suffix != "tmp")
        }));
    }
}
