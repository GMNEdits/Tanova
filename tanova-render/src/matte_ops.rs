//! Tile-local morphology and edge filtering with cross-tile aprons.

use std::collections::VecDeque;
use std::sync::Arc;

use tanova_kernel::{MemoryGovernor, NodeError, ProxyScale};

use crate::coords::{BBox, EdgeMode, TILE_PIXELS, TILE_SIZE, TileCoord, TileRange};
use crate::ops::mask_value;
use crate::pool::parallel_map_ordered;
use crate::tile::{Channel, ChannelPlane, Raster2D, TileBuffer, extract_padded_tile};

const SIDE: usize = TILE_SIZE as usize;
const RGBA: [Channel; 4] = [
    Channel::RgbaRed,
    Channel::RgbaGreen,
    Channel::RgbaBlue,
    Channel::RgbaAlpha,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ErodeMode {
    #[default]
    Filter,
    Box,
    Gaussian,
}

impl ErodeMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Filter => "filter",
            Self::Box => "box",
            Self::Gaussian => "gaussian",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        [Self::Filter, Self::Box, Self::Gaussian]
            .into_iter()
            .find(|mode| name.eq_ignore_ascii_case(mode.as_str()))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ErodeChannels {
    #[default]
    Alpha,
    Rgba,
}

impl ErodeChannels {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Alpha => "alpha",
            Self::Rgba => "rgba",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        [Self::Alpha, Self::Rgba]
            .into_iter()
            .find(|channels| name.eq_ignore_ascii_case(channels.as_str()))
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ErodeParams {
    pub mode: ErodeMode,
    pub channels: ErodeChannels,
    pub size: f32,
    pub mix: f32,
    pub proxy_scale: ProxyScale,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EdgeBlurChannels {
    #[default]
    Rgba,
    Rgb,
    Alpha,
}

impl EdgeBlurChannels {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Rgba => "rgba",
            Self::Rgb => "rgb",
            Self::Alpha => "alpha",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        [Self::Rgba, Self::Rgb, Self::Alpha]
            .into_iter()
            .find(|channels| name.eq_ignore_ascii_case(channels.as_str()))
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EdgeBlurParams {
    pub size: f32,
    pub edge_width: f32,
    pub edge_mult: f32,
    pub channels: EdgeBlurChannels,
    pub mix: f32,
    pub proxy_scale: ProxyScale,
}

/// Filters selected channels in the input bounds. Negative sizes choke and
/// positive sizes expand, using a clamped halo across tile seams.
pub fn erode_raster(
    input: &Raster2D,
    mask: Option<&Raster2D>,
    params: &ErodeParams,
    governor: Option<&MemoryGovernor>,
) -> Result<Raster2D, NodeError> {
    let size = finite(params.size).clamp(-50.0, 50.0) * ProxyScale::sanitized(params.proxy_scale.0);
    let mix = unit(params.mix);
    let radius = size.abs();
    if mix == 0.0 || radius < 1e-3 {
        return Ok(input.clone());
    }

    let erode = size < 0.0;
    let (filter, remap) = match params.mode {
        ErodeMode::Filter => (TileFilter::morphology(radius, erode), Remap::Identity),
        mode => {
            // Below one pixel, blend the soft result back toward the original
            // instead of thresholding a convolution already blended to zero.
            let filter = TileFilter::new(radius.max(1.0), |r| {
                PassKind::Weighted(match mode {
                    ErodeMode::Box => vec![1.0 / (2 * r + 1) as f32; r],
                    _ => gaussian_weights(r, (radius / 2.5).max(1e-5)),
                })
            });
            (
                filter,
                Remap::Soft {
                    erode,
                    amount: radius.min(1.0),
                },
            )
        }
    };
    let channels = match params.channels {
        ErodeChannels::Alpha => &RGBA[3..],
        ErodeChannels::Rgba => &RGBA[..],
    };
    render_planes(input, channels, |tile, targets| {
        let bounds = input.bbox.intersection(&tile.to_bbox());
        let Some(blend) = tile_blend(tile, bounds, mask, mix, None) else {
            return Ok(original_tiles(targets, tile));
        };
        filter_planes(targets, tile, input.bbox, &filter, remap, &blend, governor)
    })
}

/// Blurs only where the input alpha changes within the edge-width halo.
pub fn edge_blur_raster(
    input: &Raster2D,
    mask: Option<&Raster2D>,
    params: &EdgeBlurParams,
    governor: Option<&MemoryGovernor>,
) -> Result<Raster2D, NodeError> {
    let scale = ProxyScale::sanitized(params.proxy_scale.0);
    let size = finite(params.size).clamp(0.0, 100.0) * scale;
    let width = finite(params.edge_width).clamp(0.0, 50.0) * scale;
    let mult = finite(params.edge_mult).clamp(0.0, 5.0);
    let mix = unit(params.mix);
    if mix == 0.0 || size < 0.1 || width < 1e-3 || mult == 0.0 {
        return Ok(input.clone());
    }
    let Some(alpha) = input.channel(&Channel::RgbaAlpha) else {
        // An absent alpha plane is fully opaque within the clamped input.
        return Ok(input.clone());
    };

    let dilate = TileFilter::morphology(width, false);
    let erode = TileFilter::morphology(width, true);
    let blur = TileFilter::new(size.ceil(), |radius| {
        PassKind::Weighted(gaussian_weights(radius, (size / 3.0).max(1e-5)))
    });
    let channels = match params.channels {
        EdgeBlurChannels::Rgba => &RGBA[..],
        EdgeBlurChannels::Rgb => &RGBA[..3],
        EdgeBlurChannels::Alpha => &RGBA[3..],
    };
    render_planes(input, channels, |tile, targets| {
        let bounds = input.bbox.intersection(&tile.to_bbox());
        if mask.is_some_and(|mask| bounds.intersection(&mask.bbox).is_empty())
            || uniform_apron(alpha, tile, input.bbox, dilate.apron).is_some()
        {
            return Ok(original_tiles(targets, tile));
        }
        let padded = gather(alpha, tile, input.bbox, dilate.apron);
        if let Some((&first, rest)) = padded.split_first()
            && rest.iter().all(|&value| value == first)
        {
            return Ok(original_tiles(targets, tile));
        }
        let mut edge = dilate.apply(&padded);
        for (edge, minimum) in edge.iter_mut().zip(erode.apply(&padded)) {
            *edge = (((f64::from(*edge) - f64::from(minimum)) * f64::from(mult)).clamp(0.0, 1.0))
                as f32;
        }
        if edge.iter().all(|&value| value <= 1e-6) {
            return Ok(original_tiles(targets, tile));
        }
        let Some(blend) = tile_blend(tile, bounds, mask, mix, Some(edge)) else {
            return Ok(original_tiles(targets, tile));
        };
        filter_planes(
            targets,
            tile,
            input.bbox,
            &blur,
            Remap::Identity,
            &blend,
            governor,
        )
    })
}

fn finite(value: f32) -> f32 {
    if value.is_finite() { value } else { 0.0 }
}

fn unit(value: f32) -> f32 {
    finite(value).clamp(0.0, 1.0)
}

fn lerp(from: f32, to: f32, weight: f32) -> f32 {
    // Finite HDR endpoints may differ by more than f32::MAX.
    if weight == 0.0 || from == to {
        return from;
    }
    if weight == 1.0 {
        return to;
    }
    let from = f64::from(from);
    (from + (f64::from(to) - from) * f64::from(weight)) as f32
}

#[derive(Clone, Copy)]
enum Remap {
    Identity,
    Soft { erode: bool, amount: f32 },
}

impl Remap {
    fn apply(&self, original: f32, filtered: f32, alpha: bool) -> f32 {
        let Self::Soft { erode, amount } = *self else {
            return filtered;
        };
        if original == filtered {
            return original;
        }
        let value = if alpha {
            let offset = if erode { 1.0 } else { 0.0 };
            (2.0 * filtered - offset).clamp(0.0, 1.0)
        } else if erode {
            // RGB has no matte threshold. Blend toward the darker envelope
            // for a choke and the brighter envelope for an expansion.
            original.min(filtered)
        } else {
            original.max(filtered)
        };
        lerp(original, value, amount)
    }
}

enum Blend {
    Uniform(f32),
    PerPixel(Vec<f32>),
}

impl Blend {
    fn at(&self, index: usize) -> f32 {
        match self {
            Self::Uniform(value) => *value,
            Self::PerPixel(values) => values[index],
        }
    }
}

fn tile_blend(
    tile: TileCoord,
    bounds: BBox,
    mask: Option<&Raster2D>,
    mix: f32,
    edge: Option<Vec<f32>>,
) -> Option<Blend> {
    if mask.is_some_and(|mask| bounds.intersection(&mask.bbox).is_empty()) {
        return None;
    }
    if mask.is_none() && edge.is_none() {
        return Some(Blend::Uniform(mix));
    }
    let mut weights = edge.unwrap_or_else(|| vec![1.0; TILE_PIXELS]);
    let (x, y) = tile.origin_world();
    let mut active = false;
    for (index, weight) in weights.iter_mut().enumerate() {
        let x = x.saturating_add((index % SIDE) as i32);
        let y = y.saturating_add((index / SIDE) as i32);
        *weight *= if bounds.contains(x, y) {
            mix * unit(mask_value(mask, x, y))
        } else {
            0.0
        };
        active |= *weight > 0.0;
    }
    active.then_some(Blend::PerPixel(weights))
}

type Targets<'a> = [(&'a Channel, &'a ChannelPlane)];
type TileOutputs = [Option<Arc<TileBuffer>>; 4];

fn render_planes(
    input: &Raster2D,
    channels: &[Channel],
    compute: impl Fn(TileCoord, &Targets<'_>) -> Result<TileOutputs, NodeError> + Sync,
) -> Result<Raster2D, NodeError> {
    let targets: Vec<_> = channels
        .iter()
        .filter_map(|channel| Some((channel, input.channel(channel)?)))
        .collect();
    if targets.is_empty() {
        return Ok(input.clone());
    }

    let tiles = input.bbox.tile_coords();
    let results = parallel_map_ordered(&tiles, |tile| compute(*tile, &targets))?;
    let mut output = Raster2D::new(input.format.clone(), input.bbox, input.edge_mode);
    for (channel, plane) in &input.channels {
        if !channels.contains(channel) {
            output.insert_channel(channel.clone(), plane.clone());
        }
    }
    let mut planes: [ChannelPlane; 4] = std::array::from_fn(|_| ChannelPlane::new());
    for (tile, buffers) in tiles.into_iter().zip(results) {
        for (plane, buffer) in planes.iter_mut().zip(buffers) {
            if let Some(buffer) = buffer {
                plane.insert(tile, buffer);
            }
        }
    }
    for ((channel, _), plane) in targets.into_iter().zip(planes) {
        output.insert_channel(channel.clone(), plane);
    }
    Ok(output)
}

fn original_tiles(targets: &Targets<'_>, tile: TileCoord) -> TileOutputs {
    let mut output = [const { None }; 4];
    for (slot, (_, plane)) in output.iter_mut().zip(targets) {
        *slot = plane.get(&tile).cloned();
    }
    output
}

fn filter_planes(
    targets: &Targets<'_>,
    tile: TileCoord,
    bbox: BBox,
    filter: &TileFilter,
    remap: Remap,
    blend: &Blend,
    governor: Option<&MemoryGovernor>,
) -> Result<TileOutputs, NodeError> {
    let mut output = [const { None }; 4];
    for (slot, &(channel, plane)) in output.iter_mut().zip(targets) {
        let alpha = *channel == Channel::RgbaAlpha;
        if let Some(value) = uniform_apron(plane, tile, bbox, filter.apron) {
            let normalized = if alpha { unit(value) } else { finite(value) };
            *slot = if normalized == value {
                plane.get(&tile).cloned()
            } else {
                Some(Arc::new(TileBuffer::new_uniform(normalized)))
            };
            continue;
        }
        let padded = gather(plane, tile, bbox, filter.apron);
        let stride = SIDE + 2 * filter.apron;
        let mut values = filter.apply(&padded);
        let mut unchanged = true;
        for (index, value) in values.iter_mut().enumerate() {
            let source = (index / SIDE + filter.apron) * stride + index % SIDE + filter.apron;
            let original = padded[source];
            let weight = blend.at(index);
            let processed = remap.apply(original, *value, alpha);
            let blended = lerp(original, processed, weight);
            *value = if alpha && weight > 0.0 {
                unit(blended)
            } else {
                blended
            };
            unchanged &= *value == original;
        }
        *slot = if unchanged
            && plane.get(&tile).is_some_and(|tile| {
                // Gather sanitized nonfinite input, so compare before sharing.
                tile.is_uniform().is_some_and(|value| value.is_finite())
                    || tile
                        .as_dense_slice()
                        .is_some_and(|samples| samples.iter().all(|v| v.is_finite()))
            }) {
            plane.get(&tile).cloned()
        } else {
            Some(Arc::new(TileBuffer::from_vec_or_uniform(values, governor)?))
        };
    }
    Ok(output)
}

fn uniform_apron(plane: &ChannelPlane, tile: TileCoord, bbox: BBox, radius: usize) -> Option<f32> {
    let mut tiles = TileRange::from_bbox(bbox.intersection(&tile.to_bbox().pad(radius as i32)));
    let value = |tile| match plane.get(&tile) {
        Some(buffer) => buffer.is_uniform(),
        None => Some(0.0),
    };
    let first = value(tiles.next()?)?;
    tiles
        .all(|tile| value(tile) == Some(first))
        .then_some(first)
}

fn gather(plane: &ChannelPlane, tile: TileCoord, bbox: BBox, apron: usize) -> Vec<f32> {
    let mut padded = extract_padded_tile(plane, tile, apron as u32, bbox, EdgeMode::ClampToEdge);
    for value in &mut padded {
        *value = finite(*value);
    }
    padded
}

enum PassKind {
    Min,
    Max,
    Weighted(Vec<f32>),
}

struct TileFilter {
    apron: usize,
    lower: PassKind,
    upper: Option<(PassKind, f32)>,
}

impl TileFilter {
    fn new(radius: f32, pass: impl Fn(usize) -> PassKind) -> Self {
        let lower = radius.floor() as usize;
        let apron = radius.ceil() as usize;
        let frac = radius - lower as f32;
        Self {
            apron,
            lower: pass(lower),
            upper: (lower != apron).then(|| (pass(apron), frac)),
        }
    }

    fn morphology(radius: f32, erode: bool) -> Self {
        Self::new(
            radius,
            |_| if erode { PassKind::Min } else { PassKind::Max },
        )
    }

    fn apply(&self, padded: &[f32]) -> Vec<f32> {
        let floor = self.apron - usize::from(self.upper.is_some());
        let mut values = self.pass(padded, floor, &self.lower);
        if let Some((upper, frac)) = &self.upper {
            for (value, upper) in values.iter_mut().zip(self.pass(padded, self.apron, upper)) {
                *value = lerp(*value, upper, *frac);
            }
        }
        values
    }

    fn pass(&self, padded: &[f32], radius: usize, pass: &PassKind) -> Vec<f32> {
        match pass {
            PassKind::Min => morph_passes(padded, self.apron, radius, f32::min),
            PassKind::Max => morph_passes(padded, self.apron, radius, f32::max),
            PassKind::Weighted(weights) => weighted_passes(padded, self.apron, weights),
        }
    }
}

fn morph_passes(
    padded: &[f32],
    apron: usize,
    radius: usize,
    compare: impl Fn(f32, f32) -> f32,
) -> Vec<f32> {
    let stride = SIDE + 2 * apron;
    let start = apron - radius;
    if radius == 0 {
        return padded
            .chunks_exact(stride)
            .skip(apron)
            .take(SIDE)
            .flat_map(|row| row[apron..apron + SIDE].iter().copied())
            .collect();
    }
    let rows = SIDE + 2 * radius;
    let window = 2 * radius + 1;
    let mut candidates = VecDeque::with_capacity(window);
    let mut horizontal = vec![0.0; SIDE * rows];
    for (row, out) in padded
        .chunks_exact(stride)
        .skip(start)
        .zip(horizontal.chunks_exact_mut(SIDE))
    {
        extrema_line(
            row[start..start + rows].iter().copied(),
            out.iter_mut(),
            window,
            &compare,
            &mut candidates,
        );
    }
    let mut values = vec![0.0; TILE_PIXELS];
    for x in 0..SIDE {
        extrema_line(
            horizontal[x..].iter().step_by(SIDE).copied(),
            values[x..].iter_mut().step_by(SIDE),
            window,
            &compare,
            &mut candidates,
        );
    }
    values
}

// A monotonic deque makes each one-dimensional min/max pass linear in its
// samples, even at the largest radius. Reuse the queue between lines.
fn extrema_line<'a>(
    samples: impl Iterator<Item = f32>,
    mut output: impl Iterator<Item = &'a mut f32>,
    window: usize,
    compare: impl Fn(f32, f32) -> f32,
    candidates: &mut VecDeque<(usize, f32)>,
) {
    candidates.clear();
    for (index, value) in samples.enumerate() {
        if index >= window
            && candidates
                .front()
                .is_some_and(|&(position, _)| position <= index - window)
        {
            candidates.pop_front();
        }
        while candidates
            .back()
            .is_some_and(|&(_, sample)| compare(sample, value) == value)
        {
            candidates.pop_back();
        }
        candidates.push_back((index, value));
        if index + 1 >= window
            && let (Some(out), Some(&(_, extreme))) = (output.next(), candidates.front())
        {
            *out = extreme;
        }
    }
}

fn gaussian_weights(radius: usize, sigma: f32) -> Vec<f32> {
    let mut weights: Vec<_> = (1..=radius)
        .map(|offset| (-0.5 * (offset as f32 / sigma).powi(2)).exp())
        .collect();
    let norm = 1.0 + 2.0 * weights.iter().sum::<f32>();
    for weight in &mut weights {
        *weight /= norm;
    }
    weights
}

fn weighted_passes(padded: &[f32], apron: usize, weights: &[f32]) -> Vec<f32> {
    let radius = weights.len();
    let stride = SIDE + 2 * apron;
    let start = apron - radius;
    let mut horizontal = vec![0.0; SIDE * (SIDE + 2 * radius)];

    // Rare extreme HDR tiles use headroom for the center differences, then
    // restore their scale. Typical tiles stay on the direct f32 path.
    let scaled = padded
        .iter()
        .any(|v| v.abs() > f32::MAX / 8.0)
        .then(|| padded.iter().map(|value| value * 0.125).collect::<Vec<_>>());
    let padded = scaled.as_deref().unwrap_or(padded);
    for (row, out) in padded
        .chunks_exact(stride)
        .skip(start)
        .zip(horizontal.chunks_exact_mut(SIDE))
    {
        let center = &row[apron..apron + SIDE];
        out.copy_from_slice(center);
        for (index, &weight) in weights.iter().enumerate() {
            let offset = index + 1;
            accumulate(
                out,
                center,
                &row[apron - offset..],
                &row[apron + offset..],
                weight,
            );
        }
    }
    let mut values = vec![0.0; TILE_PIXELS];
    for (y, out) in values.chunks_exact_mut(SIDE).enumerate() {
        let center = (y + radius) * SIDE;
        out.copy_from_slice(&horizontal[center..center + SIDE]);
        for (index, &weight) in weights.iter().enumerate() {
            let offset = (index + 1) * SIDE;
            accumulate(
                out,
                &horizontal[center..center + SIDE],
                &horizontal[center - offset..],
                &horizontal[center + offset..],
                weight,
            );
        }
    }
    if scaled.is_some() {
        let limit = f64::from(f32::MAX);
        for value in &mut values {
            *value = (f64::from(*value) * 8.0).clamp(-limit, limit) as f32;
        }
    }
    values
}

fn accumulate(out: &mut [f32], center: &[f32], left: &[f32], right: &[f32], weight: f32) {
    for (((value, &center), &left), &right) in out.iter_mut().zip(center).zip(left).zip(right) {
        *value += weight * ((left - center) + (right - center));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Format, TILE_BYTES};

    fn raster(bounds: BBox) -> Raster2D {
        Raster2D::new(
            Format::new("test", bounds.width() as u32, bounds.height() as u32, 1.0),
            bounds,
            EdgeMode::BlackOutside,
        )
    }

    fn add_plane(image: &mut Raster2D, channel: Channel, pixel: impl Fn(i32, i32) -> f32) {
        let mut plane = ChannelPlane::new();
        for tile in image.bbox.tile_coords() {
            let (x0, y0) = tile.origin_world();
            let mut data = Vec::with_capacity(TILE_PIXELS);
            for y in 0..TILE_SIZE as i32 {
                for x in 0..TILE_SIZE as i32 {
                    data.push(pixel(x0 + x, y0 + y));
                }
            }
            let buffer = TileBuffer::from_vec_or_uniform(data, None).expect("fixture tile");
            plane.insert(tile, Arc::new(buffer));
        }
        image.insert_channel(channel, plane);
    }

    fn tile_handle(image: &Raster2D, channel: Channel, x: i32) -> &Arc<TileBuffer> {
        image
            .channel(&channel)
            .expect("plane")
            .get(&TileCoord::new(x, 0))
            .expect("tile")
    }

    fn erode(mode: ErodeMode, size: f32) -> ErodeParams {
        ErodeParams {
            mode,
            channels: ErodeChannels::Alpha,
            size,
            mix: 1.0,
            proxy_scale: ProxyScale(1.0),
        }
    }

    fn edge_blur(channels: EdgeBlurChannels) -> EdgeBlurParams {
        EdgeBlurParams {
            size: 4.0,
            edge_width: 2.0,
            edge_mult: 1.0,
            channels,
            mix: 1.0,
            proxy_scale: ProxyScale(1.0),
        }
    }

    #[test]
    fn erode_filter_box_and_gaussian_shrink_and_expand_seam_free_across_256_tile_boundary() {
        let mut input = raster(BBox::new(0, 0, 520, 48));
        add_plane(&mut input, Channel::RgbaAlpha, |x, y| {
            f32::from((240..272).contains(&x) && (8..40).contains(&y))
        });
        add_plane(&mut input, Channel::RgbaRed, |x, _| (x % 3) as f32);
        add_plane(&mut input, Channel::DepthZ, |x, _| x as f32);
        let alpha = |image: &Raster2D, x, y| image.sample(&Channel::RgbaAlpha, x, y);
        let governor = MemoryGovernor::new(16 * TILE_BYTES);

        let mut uniform = raster(input.bbox);
        add_plane(&mut uniform, Channel::RgbaAlpha, |_, _| 1.0);
        let no_dense_tiles = MemoryGovernor::new(0);
        for mode in [ErodeMode::Filter, ErodeMode::Box, ErodeMode::Gaussian] {
            assert_eq!(
                ErodeMode::from_name(&mode.as_str().to_uppercase()),
                Some(mode)
            );
            for radius in [0.75, 1.5, 2.0] {
                let shrink = erode_raster(&input, None, &erode(mode, -radius), Some(&governor))
                    .expect("choke");
                let grow = erode_raster(&input, None, &erode(mode, radius), Some(&governor))
                    .expect("expand");

                assert!(alpha(&shrink, 255, 8) < 1.0, "{mode:?} choke at {radius}");
                assert!(alpha(&grow, 255, 7) > 0.0, "{mode:?} expand at {radius}");
                for y in [4, 7, 8, 9, 20, 39, 40, 43] {
                    for image in [&shrink, &grow] {
                        assert_eq!(
                            alpha(image, 255, y),
                            alpha(image, 256, y),
                            "{mode:?} seam at {y}"
                        );
                        assert_eq!(alpha(image, 256, 20), 1.0);
                        assert_eq!(alpha(image, 256, 4), 0.0);
                        for channel in [Channel::RgbaRed, Channel::DepthZ] {
                            assert!(Arc::ptr_eq(
                                tile_handle(&input, channel.clone(), 1),
                                tile_handle(image, channel, 1)
                            ));
                        }
                    }
                }
                if mode == ErodeMode::Filter && radius == 1.5 {
                    assert_eq!(alpha(&shrink, 255, 9), 0.5);
                    assert_eq!(alpha(&grow, 256, 6), 0.5);
                }
            }
            let output = erode_raster(&uniform, None, &erode(mode, -2.0), Some(&no_dense_tiles))
                .expect("uniform apron needs no dense allocation");
            assert_eq!(alpha(&output, 256, 20), 1.0);
            assert!(Arc::ptr_eq(
                tile_handle(&uniform, Channel::RgbaAlpha, 1),
                tile_handle(&output, Channel::RgbaAlpha, 1)
            ));
        }
        assert_eq!(no_dense_tiles.allocated_bytes(), 0);
        assert_eq!(governor.allocated_bytes(), 0);
    }

    #[test]
    fn edge_blur_softens_alpha_border_while_preserving_sharp_interior_and_aovs() {
        let mut input = raster(BBox::new(0, 0, 1024, 128));
        let inside = |x, y| (280..376).contains(&x) && (16..112).contains(&y);
        add_plane(&mut input, Channel::RgbaAlpha, |x, y| {
            f32::from(inside(x, y))
        });
        add_plane(&mut input, Channel::RgbaRed, |x, y| {
            if inside(x, y) {
                ((x + y) % 2 + 1) as f32
            } else {
                0.0
            }
        });
        add_plane(&mut input, Channel::DepthZ, |x, y| (x + y) as f32);
        let governor = MemoryGovernor::new(8 * TILE_BYTES);
        let output = edge_blur_raster(
            &input,
            None,
            &edge_blur(EdgeBlurChannels::Rgba),
            Some(&governor),
        )
        .expect("edge blur");
        let [red, _, _, alpha] = output.sample_rgba(280, 64);
        assert!(alpha > 0.0 && alpha < 1.0);
        assert_ne!(red, input.sample_rgba(280, 64)[0]);
        for x in 300..350 {
            for y in 30..100 {
                assert_eq!(output.sample_rgba(x, y), input.sample_rgba(x, y));
            }
        }
        assert!(Arc::ptr_eq(
            tile_handle(&input, Channel::DepthZ, 1),
            tile_handle(&output, Channel::DepthZ, 1)
        ));
        for channel in [Channel::RgbaRed, Channel::RgbaAlpha] {
            assert!(Arc::ptr_eq(
                tile_handle(&input, channel.clone(), 3),
                tile_handle(&output, channel, 3)
            ));
        }
        let rgb = edge_blur_raster(
            &input,
            None,
            &edge_blur(EdgeBlurChannels::Rgb),
            Some(&governor),
        )
        .expect("RGB edges");
        assert!(Arc::ptr_eq(
            tile_handle(&input, Channel::RgbaAlpha, 1),
            tile_handle(&rgb, Channel::RgbaAlpha, 1)
        ));
        assert_eq!(rgb.sample_rgba(280, 64)[0], red);

        let alpha_only = edge_blur_raster(
            &input,
            None,
            &edge_blur(EdgeBlurChannels::Alpha),
            Some(&governor),
        )
        .expect("alpha edges");
        assert!(Arc::ptr_eq(
            tile_handle(&input, Channel::RgbaRed, 1),
            tile_handle(&alpha_only, Channel::RgbaRed, 1)
        ));
        assert_eq!(alpha_only.sample_rgba(280, 64)[3], alpha);

        let no_dense_tiles = MemoryGovernor::new(0);
        for coverage in [0.0, 1.0] {
            add_plane(&mut input, Channel::RgbaAlpha, |_, _| coverage);
            let flat = edge_blur_raster(
                &input,
                None,
                &edge_blur(EdgeBlurChannels::Rgba),
                Some(&no_dense_tiles),
            )
            .expect("flat alpha skips blur even on textured RGB");
            for channel in [Channel::RgbaRed, Channel::RgbaAlpha] {
                assert!(Arc::ptr_eq(
                    tile_handle(&input, channel.clone(), 1),
                    tile_handle(&flat, channel, 1)
                ));
            }
        }
        assert_eq!(no_dense_tiles.allocated_bytes(), 0);
        drop((output, rgb, alpha_only));
        assert_eq!(governor.allocated_bytes(), 0);
    }

    #[test]
    fn matte_ops_respect_mix_mask_proxy_scale_and_hdr_finiteness() {
        let mut input = raster(BBox::new(0, 0, 272, 16));
        add_plane(&mut input, Channel::RgbaAlpha, |x, _| f32::from(x < 256));
        add_plane(&mut input, Channel::RgbaRed, |x, _| {
            if x % 2 == 0 { f32::MAX } else { -f32::MAX }
        });
        add_plane(&mut input, Channel::RgbaGreen, |x, _| {
            if x == 256 { f32::NAN } else { -1200.0 }
        });
        add_plane(&mut input, Channel::RgbaBlue, |x, _| {
            if x == 257 { f32::INFINITY } else { 80.0 }
        });
        let mut mask = raster(BBox::new(256, 0, 258, 16));
        add_plane(&mut mask, Channel::RgbaRed, |_, _| 0.5);
        let governor = MemoryGovernor::new(32 * TILE_BYTES);

        let params = erode(ErodeMode::Filter, 4.0);
        let full = erode_raster(&input, None, &params, Some(&governor)).expect("full size");
        assert_eq!(full.sample_rgba(259, 7)[3], 1.0);
        let proxy = ErodeParams {
            proxy_scale: ProxyScale(0.5),
            ..params
        };
        let half = erode_raster(&input, None, &proxy, Some(&governor)).expect("proxy");
        assert_eq!(half.sample_rgba(257, 7)[3], 1.0);
        assert_eq!(half.sample_rgba(259, 7)[3], 0.0);
        let mixed = erode_raster(
            &input,
            Some(&mask),
            &ErodeParams { mix: 0.5, ..params },
            Some(&governor),
        )
        .expect("masked erode");
        assert_eq!(mixed.sample_rgba(257, 7)[3], 0.25);
        assert_eq!(mixed.sample_rgba(258, 7)[3], 0.0);
        drop((full, half, mixed));

        let blur = edge_blur(EdgeBlurChannels::Alpha);
        let unmasked = edge_blur_raster(&input, None, &blur, Some(&governor)).expect("edge");
        let masked = edge_blur_raster(
            &input,
            Some(&mask),
            &EdgeBlurParams { mix: 0.5, ..blur },
            Some(&governor),
        )
        .expect("masked edge");
        assert!(unmasked.sample_rgba(256, 7)[3] > 0.0);
        assert_eq!(
            masked.sample_rgba(256, 7)[3],
            unmasked.sample_rgba(256, 7)[3] * 0.25
        );
        assert_eq!(masked.sample_rgba(255, 7)[3], 1.0);
        drop((unmasked, masked));

        let verify_hdr = |output: &Raster2D| {
            for x in 0..272 {
                let [r, g, b, a] = output.sample_rgba(x, 7);
                assert!(r.is_finite() && g.is_finite() && b.is_finite());
                assert!((0.0..=1.0).contains(&a));
            }
            assert!(output.sample_rgba(100, 7)[2] > 1.0);
            assert!(output.sample_rgba(100, 7)[1] < 0.0);
        };
        for mode in [ErodeMode::Filter, ErodeMode::Box, ErodeMode::Gaussian] {
            for size in [-1.5, 1.5] {
                let params = ErodeParams {
                    channels: ErodeChannels::Rgba,
                    ..erode(mode, size)
                };
                let output =
                    erode_raster(&input, None, &params, Some(&governor)).expect("HDR erode");
                verify_hdr(&output);
            }
        }
        // The nonfinite inputs lie in active edge pixels and are sanitized.
        let output = edge_blur_raster(
            &input,
            None,
            &edge_blur(EdgeBlurChannels::Rgba),
            Some(&governor),
        )
        .expect("HDR edge blur");
        verify_hdr(&output);
        drop(output);
        assert_eq!(governor.allocated_bytes(), 0);

        let tight = MemoryGovernor::new(TILE_BYTES);
        assert!(matches!(
            erode_raster(
                &input,
                None,
                &ErodeParams {
                    channels: ErodeChannels::Rgba,
                    ..erode(ErodeMode::Gaussian, 2.0)
                },
                Some(&tight),
            ),
            Err(NodeError::MemoryExceeded { .. })
        ));
        assert_eq!(tight.allocated_bytes(), 0);

        let bypass = erode_raster(
            &input,
            None,
            &ErodeParams {
                mix: f32::NAN,
                ..params
            },
            Some(&tight),
        )
        .expect("nonfinite mix bypasses");
        assert!(Arc::ptr_eq(
            tile_handle(&input, Channel::RgbaRed, 0),
            tile_handle(&bypass, Channel::RgbaRed, 0)
        ));
        assert_eq!(tight.allocated_bytes(), 0);
    }
}
