use crate::{Image, TextureFormatPixelInfo};
use bevy_asset::RenderAssetUsages;
use image::{DynamicImage, ImageBuffer};
use thiserror::Error;
use wgpu_types::{Extent3d, TextureDimension, TextureFormat};

impl Image {
    /// Fits an oversized image within `base_size * 4 / bytes_per_pixel` on each axis.
    /// Block-compressed textures are already GPU-ready and have no per-pixel stride.
    #[cfg(feature = "reduce_image_sizes")]
    #[doc(hidden)]
    pub fn resize_for_load(self, base_size: u32) -> Self {
        if self.is_compressed() {
            return self;
        }

        let original = Self {
            data: None,
            texture_descriptor: self.texture_descriptor.clone(),
            sampler: self.sampler.clone(),
            texture_view_descriptor: self.texture_view_descriptor.clone(),
            asset_usage: self.asset_usage,
            transfer_priority: self.transfer_priority,
        };
        let dynamic = match self.try_into_dynamic() {
            Ok(image) => image,
            Err(err) => {
                let image = err.image();
                tracing::warn!("failed to resize {:?}", image.texture_descriptor.format);
                return image;
            }
        };
        let limit = base_size.saturating_mul(4) / u32::from(dynamic.color().bytes_per_pixel());
        let resized = dynamic.resize(limit, limit, image::imageops::FilterType::CatmullRom);
        let mut image = Self::from_dynamic(
            resized,
            original.texture_descriptor.format.is_srgb(),
            original.asset_usage,
        );
        image.texture_descriptor.usage = original.texture_descriptor.usage;
        image.texture_descriptor.view_formats = original.texture_descriptor.view_formats;
        Self {
            data: image.data,
            texture_descriptor: image.texture_descriptor,
            ..original
        }
    }

    /// Converts a [`DynamicImage`] to an [`Image`].
    pub fn from_dynamic(
        dyn_img: DynamicImage,
        is_srgb: bool,
        asset_usage: RenderAssetUsages,
    ) -> Image {
        use bytemuck::cast_slice;
        let width;
        let height;

        let data: Vec<u8>;
        let format: TextureFormat;

        match dyn_img {
            DynamicImage::ImageLuma8(image) => {
                let i = DynamicImage::ImageLuma8(image).into_rgba8();
                width = i.width();
                height = i.height();
                format = if is_srgb {
                    TextureFormat::Rgba8UnormSrgb
                } else {
                    TextureFormat::Rgba8Unorm
                };

                data = i.into_raw();
            }
            DynamicImage::ImageLumaA8(image) => {
                let i = DynamicImage::ImageLumaA8(image).into_rgba8();
                width = i.width();
                height = i.height();
                format = if is_srgb {
                    TextureFormat::Rgba8UnormSrgb
                } else {
                    TextureFormat::Rgba8Unorm
                };

                data = i.into_raw();
            }
            DynamicImage::ImageRgb8(image) => {
                let i = DynamicImage::ImageRgb8(image).into_rgba8();
                width = i.width();
                height = i.height();
                format = if is_srgb {
                    TextureFormat::Rgba8UnormSrgb
                } else {
                    TextureFormat::Rgba8Unorm
                };

                data = i.into_raw();
            }
            DynamicImage::ImageRgba8(image) => {
                width = image.width();
                height = image.height();
                format = if is_srgb {
                    TextureFormat::Rgba8UnormSrgb
                } else {
                    TextureFormat::Rgba8Unorm
                };

                data = image.into_raw();
            }
            DynamicImage::ImageLuma16(image) => {
                width = image.width();
                height = image.height();
                format = TextureFormat::R16Uint;

                let raw_data = image.into_raw();

                data = cast_slice(&raw_data).to_owned();
            }
            DynamicImage::ImageLumaA16(image) => {
                width = image.width();
                height = image.height();
                format = TextureFormat::Rg16Uint;

                let raw_data = image.into_raw();

                data = cast_slice(&raw_data).to_owned();
            }
            DynamicImage::ImageRgb16(image) => {
                let i = DynamicImage::ImageRgb16(image).into_rgba16();
                width = i.width();
                height = i.height();
                format = TextureFormat::Rgba16Unorm;

                let raw_data = i.into_raw();

                data = cast_slice(&raw_data).to_owned();
            }
            DynamicImage::ImageRgba16(image) => {
                width = image.width();
                height = image.height();
                format = TextureFormat::Rgba16Unorm;

                let raw_data = image.into_raw();

                data = cast_slice(&raw_data).to_owned();
            }
            DynamicImage::ImageRgb32F(image) => {
                width = image.width();
                height = image.height();
                format = TextureFormat::Rgba32Float;

                let mut local_data =
                    Vec::with_capacity(width as usize * height as usize * format.pixel_size());

                for pixel in image.into_raw().chunks_exact(3) {
                    // TODO: use the array_chunks method once stabilized
                    // https://github.com/rust-lang/rust/issues/74985
                    let r = pixel[0];
                    let g = pixel[1];
                    let b = pixel[2];
                    let a = 1f32;

                    local_data.extend_from_slice(&r.to_le_bytes());
                    local_data.extend_from_slice(&g.to_le_bytes());
                    local_data.extend_from_slice(&b.to_le_bytes());
                    local_data.extend_from_slice(&a.to_le_bytes());
                }

                data = local_data;
            }
            DynamicImage::ImageRgba32F(image) => {
                width = image.width();
                height = image.height();
                format = TextureFormat::Rgba32Float;

                let raw_data = image.into_raw();

                data = cast_slice(&raw_data).to_owned();
            }
            // DynamicImage is now non exhaustive, catch future variants and convert them
            _ => {
                let image = dyn_img.into_rgba8();
                width = image.width();
                height = image.height();
                format = TextureFormat::Rgba8UnormSrgb;

                data = image.into_raw();
            }
        }

        Image::new(
            Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            data,
            format,
            asset_usage,
        )
    }

    /// Convert a [`Image`] to a [`DynamicImage`]. Useful for editing image
    /// data. Not all [`TextureFormat`] are covered, therefore it will return an
    /// error if the format is unsupported. Supported formats are:
    /// - `TextureFormat::R8Unorm`
    /// - `TextureFormat::Rg8Unorm`
    /// - `TextureFormat::Rgba8UnormSrgb`
    /// - `TextureFormat::Bgra8UnormSrgb`
    ///
    /// To convert [`Image`] to a different format see: [`Image::convert`].
    pub fn try_into_dynamic(self) -> Result<DynamicImage, IntoDynamicImageError> {
        let width = self.width();
        let height = self.height();
        let Some(data) = self.data else {
            return Err(IntoDynamicImageError::UninitializedImage(self));
        };
        Ok(match self.texture_descriptor.format {
            TextureFormat::R8Unorm => {
                DynamicImage::ImageLuma8(ImageBuffer::from_raw(width, height, data).unwrap())
            }
            TextureFormat::Rg8Unorm => {
                DynamicImage::ImageLumaA8(ImageBuffer::from_raw(width, height, data).unwrap())
            }
            TextureFormat::Rgba8UnormSrgb => {
                DynamicImage::ImageRgba8(ImageBuffer::from_raw(width, height, data).unwrap())
            }
            // This format is commonly used as the format for the swapchain texture
            // This conversion is added here to support screenshots
            TextureFormat::Bgra8UnormSrgb | TextureFormat::Bgra8Unorm => DynamicImage::ImageRgba8(
                ImageBuffer::from_raw(width, height, {
                    let mut data = data;
                    for bgra in data.chunks_exact_mut(4) {
                        bgra.swap(0, 2);
                    }
                    data
                })
                .unwrap(),
            ),
            // Throw and error if conversion isn't supported
            texture_format => {
                return Err(IntoDynamicImageError::UnsupportedFormat(
                    texture_format,
                    Self {
                        data: Some(data),
                        ..self
                    },
                ))
            }
        })
    }
}

/// Errors that occur while converting an [`Image`] into a [`DynamicImage`]
#[non_exhaustive]
#[derive(Error, Debug)]
pub enum IntoDynamicImageError {
    /// Conversion into dynamic image not supported for source format.
    #[error("Conversion into dynamic image not supported for {0:?}.")]
    UnsupportedFormat(TextureFormat, Image),

    /// Encountered an unknown error during conversion.
    #[error("Failed to convert into {0:?}.")]
    UnknownConversionError(TextureFormat, Image),

    /// Tried to convert an image that has no texture data
    #[error("Image has no texture data")]
    UninitializedImage(Image),
}

impl IntoDynamicImageError {
    pub fn image(self) -> Image {
        match self {
            IntoDynamicImageError::UnsupportedFormat(_, image)
            | IntoDynamicImageError::UnknownConversionError(_, image)
            | IntoDynamicImageError::UninitializedImage(image) => image,
        }
    }
}

#[cfg(test)]
mod test {
    use image::{GenericImage, Rgba};

    use super::*;

    #[cfg(feature = "reduce_image_sizes")]
    #[test]
    fn resizing_pixels_keeps_aspect_ratio_and_asset_usage() {
        let image = Image::from_dynamic(
            DynamicImage::new_rgba8(8, 4),
            true,
            RenderAssetUsages::RENDER_WORLD,
        );
        let resized = image.resize_for_load(4);
        assert_eq!((resized.width(), resized.height()), (4, 2));
        assert_eq!(resized.asset_usage, RenderAssetUsages::RENDER_WORLD);
        assert_eq!(
            resized.texture_descriptor.format,
            TextureFormat::Rgba8UnormSrgb
        );
    }

    #[test]
    fn two_way_conversion() {
        // Check to see if color is preserved through an rgba8 conversion and back.
        let mut initial = DynamicImage::new_rgba8(1, 1);
        initial.put_pixel(0, 0, Rgba::from([132, 3, 7, 200]));

        let image = Image::from_dynamic(initial.clone(), true, RenderAssetUsages::RENDER_WORLD);

        // NOTE: Fails if `is_srgb = false` or the dynamic image is of the type rgb8.
        assert_eq!(initial, image.try_into_dynamic().unwrap());
    }
}
