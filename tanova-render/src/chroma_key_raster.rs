//! `ChromaKey`: screen-color keying with despill, matte cleanup, and multiple
//! output views.
//!
//! The pixel math lives here; [`tanova-nodes::chroma_key`] maps knobs to
//! [`ChromaKeyParams`] and streams padded tiles through the engine.
//! Non-RGBA AOV planes on the input pass through by `Arc` clone.

use std::sync::Arc;

use tanova_kernel::{MemoryGovernor, NodeError, ProxyScale};

use crate::coords::{BBox, EdgeMode, TILE_PIXELS, TILE_SIZE, TileCoord, TileRange};
use crate::pool::parallel_map_ordered;
use crate::tile::{Channel, ChannelPlane, Raster2D, TileBuffer, try_extract_padded_tile};

/// Output view of the chroma keyer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChromaKeyView {
    /// Final premultiplied (or unpremultiplied) foreground over black.
    Final,
    /// Binary status: 0.0 / 0.5 / 1.0 with alpha 1.0.
    Status,
    /// Refined and masked alpha matte in all channels.
    Alpha,
    /// Despilled RGB with alpha 1.0.
    Despilled,
    /// Unmodified input.
    Source,
}

/// Mask blending mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChromaMaskMode {
    /// Keep inside matte: alpha *= mask.
    KeepInside,
    /// Cut inside matte: alpha *= (1 - mask).
    CutInside,
    /// Holdout: alpha = max(alpha, mask).
    Holdout,
}

/// Parameters for the chroma key matte computation.
#[derive(Debug, Clone)]
pub struct ChromaKeyParams {
    /// Scene-linear screen color (RGB).
    pub screen_color: [f32; 3],
    /// Screen gain multiplier (0.1..=3.0).
    pub screen_gain: f32,
    /// Screen balance between the two non-primary channels (0.0..=1.0).
    pub screen_balance: f32,
    /// Clip black threshold (0.0..=1.0).
    pub clip_black: f32,
    /// Clip white threshold (0.0..=1.0).
    pub clip_white: f32,
    /// Dilate/erode radius in pixels (-10.0..=10.0).
    pub dilate: f32,
    /// Softness / Gaussian blur radius in pixels (0.0..=32.0).
    pub softness: f32,
    /// Despill amount (0.0..=1.5).
    pub despill: f32,
    /// Despill bias toward one of the non-primary channels (0.0..=1.0).
    pub despill_bias: f32,
    /// Premultiply RGB by alpha.
    pub premultiply: bool,
    /// Output view mode.
    pub view: ChromaKeyView,
    /// Mask blending mode.
    pub mask_mode: ChromaMaskMode,
    /// Proxy scale for dilate/softness.
    pub proxy_scale: f32,
}

impl Default for ChromaKeyParams {
    fn default() -> Self {
        Self {
            screen_color: [0.05, 0.70, 0.15],
            screen_gain: 1.0,
            screen_balance: 0.5,
            clip_black: 0.0,
            clip_white: 1.0,
            dilate: 0.0,
            softness: 0.0,
            despill: 1.0,
            despill_bias: 0.5,
            premultiply: true,
            view: ChromaKeyView::Final,
            mask_mode: ChromaMaskMode::CutInside,
            proxy_scale: 1.0,
        }
    }
}
const RGBA: [Channel; 4] = [
    Channel::RgbaRed,
    Channel::RgbaGreen,
    Channel::RgbaBlue,
    Channel::RgbaAlpha,
];
const SIDE: usize = TILE_SIZE as usize;

fn finite(value: f32) -> f32 {
    if value.is_finite() { value } else { 0.0 }
}

struct Keyer {
    params: ChromaKeyParams,
    primary: usize,
    other: [usize; 2],
    strength: f32,
    valid_screen: bool,
    despilled_screen: [f32; 3],
}

impl Keyer {
    fn new(params: &ChromaKeyParams) -> Self {
        let screen = params.screen_color.map(|value| finite(value).max(0.0));
        let [r, g, b] = screen;
        let (primary, other) = if g >= r && g >= b {
            (1, [0, 2])
        } else if b >= r && b > g {
            (2, [0, 1])
        } else {
            (0, [1, 2])
        };
        let params = ChromaKeyParams {
            screen_gain: finite(params.screen_gain).clamp(0.0, 3.0),
            screen_balance: finite(params.screen_balance).clamp(0.0, 1.0),
            clip_black: finite(params.clip_black).clamp(0.0, 1.0),
            clip_white: finite(params.clip_white).clamp(0.0, 1.0),
            despill: finite(params.despill).clamp(0.0, 1.5),
            despill_bias: finite(params.despill_bias).clamp(0.0, 1.0),
            ..*params
        };
        let [o1, o2] = other;
        let balance = params.screen_balance;
        let strength = screen[primary] - (balance * screen[o1] + (1.0 - balance) * screen[o2]);
        let mut keyer = Self {
            params,
            primary,
            other,
            strength,
            valid_screen: strength > 1e-4 && strength.is_finite(),
            despilled_screen: [0.0; 3],
        };
        if keyer.valid_screen {
            keyer.despilled_screen = keyer.despill(screen);
        }
        keyer
    }

    fn coverage(&self, [r, g, b, a]: [f32; 4]) -> f32 {
        if !self.valid_screen || a == 0.0 {
            return a;
        }
        let rgb = [r, g, b];
        let [o1, o2] = self.other;
        let balance = self.params.screen_balance;
        let excess = rgb[self.primary] - (balance * rgb[o1] + (1.0 - balance) * rgb[o2]);
        let gain = self.params.screen_gain;
        let raw = if gain == 0.0 {
            1.0
        } else {
            (1.0 - (excess / self.strength) * gain).clamp(0.0, 1.0)
        };
        let black = self.params.clip_black;
        let white = self.params.clip_white;
        let clipped = if white > black + 1e-5 {
            ((raw - black) / (white - black)).clamp(0.0, 1.0)
        } else if raw >= black {
            1.0
        } else {
            0.0
        };
        (clipped * a).clamp(0.0, 1.0)
    }

    fn despill(&self, mut rgb: [f32; 3]) -> [f32; 3] {
        let amount = self.params.despill;
        if self.valid_screen && amount > 0.0 {
            let [o1, o2] = self.other;
            let bias = self.params.despill_bias;
            let p = rgb[self.primary];
            let limit = bias * rgb[o1] + (1.0 - bias) * rgb[o2];
            rgb[self.primary] = (p - (p - limit).max(0.0) * amount).max(0.0);
        }
        rgb
    }

    fn output(&self, [r, g, b, a]: [f32; 4], raw: f32, matte: f32, mask: Option<f32>) -> [f32; 4] {
        let alpha = match (mask, self.params.mask_mode) {
            (Some(m), ChromaMaskMode::KeepInside) => matte * m,
            (Some(m), ChromaMaskMode::CutInside) => matte * (1.0 - m),
            (Some(m), ChromaMaskMode::Holdout) => matte.max(m),
            (None, _) => matte,
        };
        match self.params.view {
            ChromaKeyView::Final => {
                let rescue = if self.params.mask_mode == ChromaMaskMode::Holdout && alpha > matte {
                    (alpha - matte).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                if alpha <= 1e-5 && rescue == 0.0 {
                    return [0.0, 0.0, 0.0, alpha];
                }
                let mut rgb = self.despill([r, g, b]);
                if self.valid_screen {
                    let background = 1.0 - raw;
                    for (value, screen) in rgb.iter_mut().zip(self.despilled_screen) {
                        *value = (*value - background * screen).max(0.0);
                    }
                }
                let atten = if alpha <= 1e-5 {
                    0.0
                } else if raw <= 1e-5 {
                    alpha
                } else {
                    (alpha / raw).min(1.0)
                };
                let denom = if self.params.premultiply {
                    1.0
                } else {
                    alpha.max(0.05)
                };
                let mut rgb = rgb.map(|value| value * atten);
                if rescue > 0.0 {
                    for (value, source) in rgb.iter_mut().zip([r, g, b]) {
                        *value += rescue * source;
                    }
                }
                let [r, g, b] = rgb.map(|value| (value / denom).clamp(-f32::MAX, f32::MAX));
                [r, g, b, alpha]
            }
            ChromaKeyView::Status => {
                let status = if alpha <= 0.001 {
                    0.0
                } else if alpha >= 0.999 {
                    1.0
                } else {
                    0.5
                };
                [status, status, status, 1.0]
            }
            ChromaKeyView::Alpha => [alpha; 4],
            ChromaKeyView::Despilled => {
                let [r, g, b] = self.despill([r, g, b]);
                [r, g, b, 1.0]
            }
            ChromaKeyView::Source => [r, g, b, a],
        }
    }
}

#[derive(Clone, Copy)]
enum Samples<'a> {
    Uniform(f32),
    Dense(&'a [f32]),
}

impl<'a> Samples<'a> {
    fn new(tile: Option<&'a Arc<TileBuffer>>, default: f32) -> Result<Self, NodeError> {
        match tile {
            Some(tile) => {
                if let Some(data) = tile.try_as_dense_slice()? {
                    Ok(Self::Dense(data))
                } else {
                    Ok(Self::Uniform(tile.is_uniform().unwrap_or(default)))
                }
            }
            None => Ok(Self::Uniform(default)),
        }
    }

    fn at(self, index: usize) -> f32 {
        match self {
            Self::Uniform(value) => value,
            Self::Dense(values) => values[index],
        }
    }

    fn uniform(self) -> Option<f32> {
        match self {
            Self::Uniform(value) => Some(value),
            Self::Dense(_) => None,
        }
    }
}

struct Plate<'a> {
    channels: [Option<&'a ChannelPlane>; 4],
}

impl<'a> Plate<'a> {
    fn new(input: &'a Raster2D) -> Self {
        Self {
            channels: RGBA.map(|channel| input.channel(&channel)),
        }
    }

    fn tile(&self, tile: TileCoord) -> Result<[Samples<'a>; 4], NodeError> {
        let mut out = [Samples::Uniform(0.0); 4];
        for (i, plane) in self.channels.iter().enumerate() {
            let default = if i == 3 && plane.is_none() { 1.0 } else { 0.0 };
            out[i] = Samples::new(plane.and_then(|plane| plane.get(&tile)), default)?;
        }
        Ok(out)
    }
}

fn pixel(samples: [Samples<'_>; 4], i: usize) -> [f32; 4] {
    let [r, g, b, a] = samples.map(|channel| finite(channel.at(i)));
    [r, g, b, a.clamp(0.0, 1.0)]
}

fn uniform(values: &[f32]) -> Option<f32> {
    let (&first, rest) = values.split_first()?;
    rest.iter().all(|&value| value == first).then_some(first)
}

fn collapse(values: Vec<f32>, governor: Option<&MemoryGovernor>) -> Result<TileBuffer, NodeError> {
    match uniform(&values) {
        Some(value) => Ok(TileBuffer::new_uniform(value)),
        None => TileBuffer::from_vec(values, governor),
    }
}

fn raw_tile(
    samples: [Samples<'_>; 4],
    keyer: &Keyer,
    governor: Option<&MemoryGovernor>,
) -> Result<TileBuffer, NodeError> {
    if samples.iter().all(|channel| channel.uniform().is_some()) {
        return Ok(TileBuffer::new_uniform(keyer.coverage(pixel(samples, 0))));
    }
    let values = (0..TILE_PIXELS)
        .map(|i| keyer.coverage(pixel(samples, i)))
        .collect();
    collapse(values, governor)
}

#[derive(Clone, Copy)]
struct Mattes<'a> {
    raw: &'a ChannelPlane,
    refined: &'a ChannelPlane,
}

impl Mattes<'_> {
    fn tile(&self, tile: TileCoord) -> Result<(Samples<'_>, Samples<'_>), NodeError> {
        Ok((
            Samples::new(self.raw.get(&tile), 0.0)?,
            Samples::new(self.refined.get(&tile), 0.0)?,
        ))
    }
}

enum MaskTile<'a> {
    Absent,
    Uniform(f32),
    Sample(&'a Raster2D),
}

impl<'a> MaskTile<'a> {
    fn new(mask: Option<&'a Raster2D>, tile: TileCoord, bounds: BBox) -> Result<Self, NodeError> {
        let Some(mask) = mask else {
            return Ok(Self::Absent);
        };
        let overlap = bounds.intersection(&mask.bbox);
        if overlap.is_empty() {
            return Ok(Self::Uniform(0.0));
        }
        if overlap == bounds {
            let plane = mask.channel(&Channel::RgbaAlpha);
            let sample = Samples::new(
                plane.and_then(|p| p.get(&tile)),
                if plane.is_none() { 1.0 } else { 0.0 },
            )?;
            if let Some(value) = sample.uniform() {
                return Ok(Self::Uniform(finite(value).clamp(0.0, 1.0)));
            }
        }
        Ok(Self::Sample(mask))
    }

    fn at(&self, x: i32, y: i32) -> Result<Option<f32>, NodeError> {
        match self {
            Self::Absent => Ok(None),
            Self::Uniform(value) => Ok(Some(*value)),
            Self::Sample(mask) if mask.bbox.contains(x, y) => {
                Ok(Some(finite(mask.try_sample_rgba(x, y)?[3]).clamp(0.0, 1.0)))
            }
            Self::Sample(_) => Ok(Some(0.0)),
        }
    }
}

struct Output<'a> {
    plate: Plate<'a>,
    bbox: BBox,
    mask: Option<&'a Raster2D>,
    keyer: &'a Keyer,
    mattes: Option<Mattes<'a>>,
    governor: Option<&'a MemoryGovernor>,
}

impl Output<'_> {
    fn tile(&self, tile: TileCoord) -> Result<[TileBuffer; 4], NodeError> {
        let input = self.plate.tile(tile)?;
        let bounds = self.bbox.intersection(&tile.to_bbox());
        let mask = MaskTile::new(self.mask, tile, bounds)?;
        let mattes = self
            .mattes
            .as_ref()
            .map(|mattes| mattes.tile(tile))
            .transpose()?;
        let at = |i, x, y| -> Result<[f32; 4], NodeError> {
            let rgba = pixel(input, i);
            let (raw, matte) = mattes.map_or_else(
                || -> Result<(f32, f32), NodeError> {
                    let raw = self.keyer.coverage(rgba);
                    Ok((raw, raw))
                },
                |(raw, matte)| Ok((raw.at(i), matte.at(i))),
            )?;
            let mask_value = mask.at(x, y)?;
            Ok(self.keyer.output(rgba, raw, matte, mask_value))
        };
        if input.iter().all(|channel| channel.uniform().is_some())
            && mattes
                .as_ref()
                .is_none_or(|(raw, matte)| raw.uniform().is_some() && matte.uniform().is_some())
            && !matches!(mask, MaskTile::Sample(_))
        {
            return Ok(at(0, bounds.min_x, bounds.min_y)?.map(TileBuffer::new_uniform));
        }

        let (ox, oy) = tile.origin_world();
        let first_index = (bounds.min_y - oy) as usize * SIDE + (bounds.min_x - ox) as usize;
        let [r, g, b, a] = at(first_index, bounds.min_x, bounds.min_y)?;
        let mut red = vec![r; TILE_PIXELS];
        let mut green = vec![g; TILE_PIXELS];
        let mut blue = vec![b; TILE_PIXELS];
        let mut alpha = vec![a; TILE_PIXELS];
        for y in bounds.min_y..bounds.max_y {
            let row = (y - oy) as usize * SIDE;
            for x in bounds.min_x..bounds.max_x {
                let i = row + (x - ox) as usize;
                [red[i], green[i], blue[i], alpha[i]] = at(i, x, y)?;
            }
        }
        Ok([
            collapse(red, self.governor)?,
            collapse(green, self.governor)?,
            collapse(blue, self.governor)?,
            collapse(alpha, self.governor)?,
        ])
    }
}

fn map_plane(
    tiles: &[TileCoord],
    evaluate: impl Fn(TileCoord) -> Result<TileBuffer, NodeError> + Sync,
) -> Result<ChannelPlane, NodeError> {
    let buffers = parallel_map_ordered(tiles, |tile| evaluate(*tile))?;
    let mut plane = ChannelPlane::new();
    for (&tile, buffer) in tiles.iter().zip(buffers) {
        plane.insert(tile, Arc::new(buffer));
    }
    Ok(plane)
}

// Every clamped sample lies in this intersection. If the intersecting
// tiles share a constant, neither an apron allocation nor a filter is needed.
fn uniform_apron(plane: &ChannelPlane, tile: TileCoord, bbox: BBox, radius: usize) -> Option<f32> {
    let bounds = bbox.intersection(&tile.to_bbox().pad(radius as i32));
    let mut tiles = TileRange::from_bbox(bounds);
    let first = plane.get(&tiles.next()?)?.is_uniform()?;
    tiles
        .all(|tile| plane.get(&tile).and_then(|tile| tile.is_uniform()) == Some(first))
        .then_some(first)
}

fn morph_passes(padded: &[f32], apron: usize, radius: usize, erode: bool) -> Vec<f32> {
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
    let compare = if erode { f32::min } else { f32::max };
    let mut horizontal = vec![0.0; SIDE * (SIDE + 2 * radius)];
    for (row, out) in padded
        .chunks_exact(stride)
        .skip(start)
        .zip(horizontal.chunks_exact_mut(SIDE))
    {
        for (window, value) in row[start..].windows(2 * radius + 1).zip(out) {
            *value = window[1..].iter().copied().fold(window[0], compare);
        }
    }
    let mut output = horizontal[..TILE_PIXELS].to_vec();
    for (y, out) in output.chunks_exact_mut(SIDE).enumerate() {
        for row in horizontal[y * SIDE..]
            .chunks_exact(SIDE)
            .skip(1)
            .take(2 * radius)
        {
            for (value, &sample) in out.iter_mut().zip(row) {
                *value = compare(*value, sample);
            }
        }
    }
    output
}

fn morph_tile(
    plane: &ChannelPlane,
    tile: TileCoord,
    bbox: BBox,
    dilate: f32,
    governor: Option<&MemoryGovernor>,
) -> Result<TileBuffer, NodeError> {
    let radius = dilate.abs();
    let lo = radius.floor() as usize;
    let hi = radius.ceil() as usize;
    let frac = radius - lo as f32;
    if let Some(value) = uniform_apron(plane, tile, bbox, hi) {
        return Ok(TileBuffer::new_uniform(value));
    }
    let padded = try_extract_padded_tile(plane, tile, hi as u32, bbox, EdgeMode::ClampToEdge)?;
    if let Some(value) = uniform(&padded) {
        return Ok(TileBuffer::new_uniform(value));
    }
    let erode = dilate < 0.0;
    let mut values = morph_passes(&padded, hi, lo, erode);
    if frac > 1e-4 && lo != hi {
        let upper = morph_passes(&padded, hi, hi, erode);
        for (value, upper) in values.iter_mut().zip(upper) {
            *value += (upper - *value) * frac;
        }
    }
    collapse(values, governor)
}

fn gaussian_weights(size: f32, radius: usize) -> Vec<f32> {
    let sigma = (size / 3.0).max(1e-5);
    let mut weights: Vec<_> = (1..=radius)
        .map(|offset| (-0.5 * (offset as f32 / sigma).powi(2)).exp())
        .collect();
    let total = 1.0 + 2.0 * weights.iter().sum::<f32>();
    for weight in &mut weights {
        *weight /= total;
    }
    weights
}

fn soften_tile(
    plane: &ChannelPlane,
    tile: TileCoord,
    bbox: BBox,
    weights: &[f32],
    governor: Option<&MemoryGovernor>,
) -> Result<TileBuffer, NodeError> {
    let radius = weights.len();
    if let Some(value) = uniform_apron(plane, tile, bbox, radius) {
        return Ok(TileBuffer::new_uniform(value));
    }
    let padded = try_extract_padded_tile(plane, tile, radius as u32, bbox, EdgeMode::ClampToEdge)?;
    if let Some(value) = uniform(&padded) {
        return Ok(TileBuffer::new_uniform(value));
    }

    let stride = SIDE + 2 * radius;
    let mut horizontal = vec![0.0; stride * SIDE];
    // Accumulate weighted differences from the center so constant coverage
    // remains exact, including constant regions within a nonuniform tile.
    for (row, out) in padded
        .chunks_exact(stride)
        .zip(horizontal.chunks_exact_mut(SIDE))
    {
        let center = &row[radius..radius + SIDE];
        out.copy_from_slice(center);
        for (i, &weight) in weights.iter().enumerate() {
            let offset = i + 1;
            let left = &row[radius - offset..];
            let right = &row[radius + offset..];
            for (((value, &c), &l), &r) in out.iter_mut().zip(center).zip(left).zip(right) {
                *value += weight * ((l - c) + (r - c));
            }
        }
    }

    let mut values = vec![0.0; TILE_PIXELS];
    for (y, out) in values.chunks_exact_mut(SIDE).enumerate() {
        let center = &horizontal[(y + radius) * SIDE..][..SIDE];
        out.copy_from_slice(center);
        for (i, &weight) in weights.iter().enumerate() {
            let offset = i + 1;
            let below = &horizontal[(y + radius - offset) * SIDE..];
            let above = &horizontal[(y + radius + offset) * SIDE..];
            for (((value, &c), &b), &a) in out.iter_mut().zip(center).zip(below).zip(above) {
                *value += weight * ((b - c) + (a - c));
            }
        }
        for value in out {
            *value = value.clamp(0.0, 1.0);
        }
    }
    collapse(values, governor)
}

/// Keys one RGBA raster and shares non-RGBA planes with the source.
pub fn rasterize_chroma_key(
    input: &Raster2D,
    mask: Option<&Raster2D>,
    params: &ChromaKeyParams,
    governor: Option<&MemoryGovernor>,
) -> Result<Raster2D, NodeError> {
    if params.view == ChromaKeyView::Source {
        return Ok(input.clone());
    }

    let scale = ProxyScale::sanitized(params.proxy_scale);
    let dilate = finite(params.dilate).clamp(-10.0, 10.0) * scale;
    let softness = finite(params.softness).clamp(0.0, 32.0) * scale;
    let bbox = input.bbox;
    let tiles = bbox.tile_coords();
    let keyer = Keyer::new(params);
    let plate = Plate::new(input);

    let raw = if dilate.abs() >= 1e-3 || softness > 0.1 {
        Some(map_plane(&tiles, |tile| {
            raw_tile(plate.tile(tile)?, &keyer, governor)
        })?)
    } else {
        None
    };
    let morphed = match &raw {
        Some(raw) if dilate.abs() >= 1e-3 => Some(map_plane(&tiles, |tile| {
            morph_tile(raw, tile, bbox, dilate, governor)
        })?),
        _ => None,
    };
    let before_soft = morphed.as_ref().or(raw.as_ref());
    let softened = match before_soft {
        Some(plane) if softness > 0.1 => {
            let weights = gaussian_weights(softness, softness.ceil() as usize);
            Some(map_plane(&tiles, |tile| {
                soften_tile(plane, tile, bbox, &weights, governor)
            })?)
        }
        _ => None,
    };
    let mattes = raw
        .as_ref()
        .zip(softened.as_ref().or(before_soft))
        .map(|(raw, refined)| Mattes { raw, refined });
    let output = Output {
        plate,
        bbox,
        mask,
        keyer: &keyer,
        mattes,
        governor,
    };
    let buffers = parallel_map_ordered(&tiles, |tile| output.tile(*tile))?;

    let mut result = input.clone();
    result.edge_mode = EdgeMode::BlackOutside;
    let mut planes = RGBA.map(|_| ChannelPlane::new());
    for (tile, buffers) in tiles.into_iter().zip(buffers) {
        for (plane, buffer) in planes.iter_mut().zip(buffers) {
            plane.insert(tile, Arc::new(buffer));
        }
    }
    for (channel, plane) in RGBA.into_iter().zip(planes) {
        result.insert_channel(channel, plane);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Format;
    use crate::tile::GpuResidentRgba;

    const SCREEN: [f32; 3] = [0.05, 0.70, 0.15];
    const GREEN: [f32; 4] = [SCREEN[0], SCREEN[1], SCREEN[2], 1.0];

    fn raster(bbox: BBox, value: [f32; 4]) -> Raster2D {
        let mut result = Raster2D::new(
            Format::new("test", bbox.width() as u32, bbox.height() as u32, 1.0),
            bbox,
            EdgeMode::ClampToEdge,
        );
        for (channel, value) in RGBA.into_iter().zip(value) {
            let mut plane = ChannelPlane::new();
            for tile in bbox.tile_coords() {
                plane.insert(tile, Arc::new(TileBuffer::new_uniform(value)));
            }
            result.insert_channel(channel, plane);
        }
        result
    }

    fn set_rgba(plate: &mut Raster2D, x: i32, y: i32, rgba: [f32; 4]) {
        for (channel, value) in RGBA.into_iter().zip(rgba) {
            plate.set_pixel(channel, x, y, value, None).expect("pixel");
        }
    }

    fn keyed(input: &Raster2D, mask: Option<&Raster2D>, params: &ChromaKeyParams) -> Raster2D {
        rasterize_chroma_key(input, mask, params, None).expect("keyer")
    }

    fn close(actual: [f32; 4], expected: [f32; 4], tolerance: f32) {
        for (actual, expected) in actual.into_iter().zip(expected) {
            assert!(
                (actual - expected).abs() <= tolerance,
                "{actual} vs {expected}"
            );
        }
    }

    #[test]
    fn chromakey_exact_half_white_hair_half_black_hair_and_hotspot_zero_halo() {
        let bounds = BBox::new(0, 0, 4, 1);
        let mut plate = raster(bounds, GREEN);
        for (x, rgb) in [
            SCREEN.map(|v| 0.5 + 0.5 * v),
            SCREEN.map(|v| 0.5 * v),
            SCREEN.map(|v| 1.3 * v),
        ]
        .into_iter()
        .enumerate()
        {
            set_rgba(&mut plate, x as i32, 0, [rgb[0], rgb[1], rgb[2], 1.0]);
        }
        let params = ChromaKeyParams::default();
        let result = keyed(&plate, None, &params);
        close(result.sample_rgba(0, 0), [0.5; 4], 0.02);
        close(result.sample_rgba(1, 0), [0.0, 0.0, 0.0, 0.5], 0.02);
        assert_eq!(result.sample_rgba(2, 0), [0.0; 4]);
        assert_eq!(result.sample_rgba(3, 0), [0.0; 4]);

        for screen in [[0.12, 0.05, 0.7], [0.7, 0.12, 0.05]] {
            let [r, g, b] = screen;
            let plate = raster(bounds, [r, g, b, 1.0]);
            let result = keyed(
                &plate,
                None,
                &ChromaKeyParams {
                    screen_color: screen,
                    ..params
                },
            );
            assert_eq!(result.sample_rgba(0, 0), [0.0; 4]);
        }
    }

    #[test]
    fn chromakey_softness_and_fractional_dilate_seam_free_across_256_tile_boundary() {
        let bounds = BBox::new(0, 0, 300, 300);
        let white = raster(bounds, [1.0; 4]);
        let params = ChromaKeyParams {
            softness: 2.0,
            ..ChromaKeyParams::default()
        };
        let opaque = keyed(&white, None, &params);
        for (x, y) in [(255, 255), (256, 256), (0, 0), (299, 299)] {
            assert_eq!(opaque.sample_rgba(x, y), [1.0; 4]);
        }
        assert_eq!(opaque.sample_rgba(300, 256), [0.0; 4]);

        let mut plate = white;
        // An L-shaped edge crosses both tile axes, leaving their junction opaque.
        for y in 0..300 {
            for x in 0..300 {
                if x < 240 || y < 240 {
                    set_rgba(&mut plate, x, y, GREEN);
                }
            }
        }
        let alpha = |dilate| keyed(&plate, None, &ChromaKeyParams { dilate, ..params });
        let lo = alpha(-1.0);
        let mid = alpha(-1.5);
        let hi = alpha(-2.0);
        for (x, y) in [(241, 255), (241, 256), (255, 241), (256, 241)] {
            let a = mid.sample_rgba(x, y)[3];
            assert!(hi.sample_rgba(x, y)[3] < a && a < lo.sample_rgba(x, y)[3]);
        }
        assert_eq!(mid.sample_rgba(241, 255), mid.sample_rgba(241, 256));
        assert_eq!(mid.sample_rgba(255, 241), mid.sample_rgba(256, 241));
        assert_eq!(mid.sample_rgba(255, 255)[3], 1.0);
        assert_eq!(mid.sample_rgba(256, 256)[3], 1.0);
    }

    #[test]
    fn chromakey_mask_keep_inside_cut_inside_and_holdout_with_offset_bbox() {
        let mut plate = raster(BBox::new(0, 0, 6, 1), [1.0; 4]);
        set_rgba(&mut plate, 3, 0, GREEN);
        let white_mask = raster(BBox::new(2, 0, 4, 1), [1.0; 4]);
        // An RGB-only mask is opaque within its bounds under sample_rgba.
        let rgb_mask = Raster2D::new(
            white_mask.format.clone(),
            white_mask.bbox,
            EdgeMode::ClampToEdge,
        );
        let params = ChromaKeyParams {
            softness: 2.0,
            ..ChromaKeyParams::default()
        };
        let cut = keyed(&plate, Some(&white_mask), &params);
        assert_eq!(cut.sample_rgba(2, 0), [0.0; 4]);
        let keep = keyed(
            &plate,
            Some(&rgb_mask),
            &ChromaKeyParams {
                mask_mode: ChromaMaskMode::KeepInside,
                ..params
            },
        );
        let empty_mask = raster(plate.bbox, [0.0; 4]);
        let empty_cut = keyed(&plate, Some(&empty_mask), &params);
        let no_mask = keyed(&plate, None, &params);
        for x in 0..6 {
            assert_eq!(empty_cut.sample_rgba(x, 0), no_mask.sample_rgba(x, 0));
        }
        assert_eq!(keep.sample_rgba(1, 0), [0.0; 4]);
        assert_eq!(keep.sample_rgba(2, 0), no_mask.sample_rgba(2, 0));
        let holdout = keyed(
            &plate,
            Some(&white_mask),
            &ChromaKeyParams {
                mask_mode: ChromaMaskMode::Holdout,
                ..params
            },
        );
        assert!(no_mask.sample_rgba(3, 0)[3] < 1.0);
        assert_eq!(holdout.sample_rgba(3, 0)[3], 1.0);
        assert_eq!(holdout.sample_rgba(1, 0), no_mask.sample_rgba(1, 0));
    }

    #[test]
    fn chromakey_holdout_restores_source_rgb_for_uniform_and_dense_tiles() {
        let bounds = BBox::new(0, 0, 4, 1);
        let params = ChromaKeyParams {
            mask_mode: ChromaMaskMode::Holdout,
            ..ChromaKeyParams::default()
        };
        let mut plate = raster(bounds, GREEN);
        let mut mask = raster(bounds, [1.0; 4]);
        assert_eq!(keyed(&plate, Some(&mask), &params).sample_rgba(0, 0), GREEN);

        let red = [1.0, 0.0, 0.0, 1.0];
        set_rgba(&mut plate, 2, 0, red);
        set_rgba(&mut mask, 1, 0, [0.5; 4]);
        set_rgba(&mut mask, 3, 0, [0.0; 4]);
        let held = keyed(&plate, Some(&mask), &params);
        assert_eq!(held.sample_rgba(0, 0), GREEN);
        assert_eq!(held.sample_rgba(1, 0), [0.025, 0.35, 0.075, 0.5]);
        assert_eq!(held.sample_rgba(2, 0), red);
        assert_eq!(held.sample_rgba(3, 0), [0.0; 4]);
    }

    #[test]
    fn chromakey_transparent_input_neutral_screen_nan_inf_and_hdr_safety() {
        let bounds = BBox::new(0, 0, 4, 1);
        let mut plate = raster(bounds, [0.0; 4]);
        let foreground = [0.1, 0.8, 0.2, 1.0];
        for (x, pixel) in [
            foreground,
            [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN],
            [2.5, 2.5, 2.5, 1.0],
        ]
        .into_iter()
        .enumerate()
        {
            set_rgba(&mut plate, x as i32 + 1, 0, pixel);
        }
        let params = ChromaKeyParams::default();
        let result = keyed(&plate, None, &params);
        assert_eq!(result.sample_rgba(0, 0), [0.0; 4]);
        assert_eq!(result.sample_rgba(3, 0), [2.5, 2.5, 2.5, 1.0]);
        let neutral = keyed(
            &plate,
            None,
            &ChromaKeyParams {
                screen_color: [0.5; 3],
                ..params
            },
        );
        assert_eq!(neutral.sample_rgba(1, 0), foreground);
        for view in [ChromaKeyView::Final, ChromaKeyView::Despilled] {
            let result = keyed(
                &plate,
                None,
                &ChromaKeyParams {
                    view,
                    dilate: f32::INFINITY,
                    softness: f32::NAN,
                    proxy_scale: f32::INFINITY,
                    clip_black: 0.8,
                    clip_white: 0.2,
                    ..params
                },
            );
            for x in 0..4 {
                assert!(result.sample_rgba(x, 0).into_iter().all(f32::is_finite));
            }
        }
    }

    #[test]
    fn chromakey_refinement_attenuates_without_recomputing_screen_weight() {
        let keyer = Keyer::new(&ChromaKeyParams::default());
        let [r, g, b] = SCREEN.map(|v| 0.5 + 0.5 * v);
        let pixel = [r, g, b, 1.0];
        let raw = keyer.coverage(pixel);
        close(keyer.output(pixel, raw, 0.25, None), [0.25; 4], 1e-5);
        close(
            keyer.output(pixel, raw, 0.75, None),
            [0.5, 0.5, 0.5, 0.75],
            1e-5,
        );

        let straight = Keyer::new(&ChromaKeyParams {
            premultiply: false,
            ..keyer.params
        });
        for alpha in [0.0, 0.00009, 0.00011, 0.05] {
            let expected = 0.5 * (alpha / raw) / 0.05;
            close(
                straight.output(pixel, raw, alpha, None),
                [expected, expected, expected, alpha],
                1e-5,
            );
        }
    }

    #[test]
    fn chromakey_uniform_output_has_no_governor_cost() {
        let plate = raster(BBox::new(0, 0, 300, 300), GREEN);
        let governor = MemoryGovernor::new(0);
        for (dilate, softness) in [(0.0, 0.0), (-1.5, 2.0)] {
            let params = ChromaKeyParams {
                dilate,
                softness,
                ..ChromaKeyParams::default()
            };
            let output =
                rasterize_chroma_key(&plate, None, &params, Some(&governor)).expect("uniform");
            assert_eq!(output.sample_rgba(255, 256), [0.0; 4]);
            assert_eq!(governor.allocated_bytes(), 0);
            for channel in RGBA {
                assert!(
                    output
                        .channel(&channel)
                        .expect("channel")
                        .iter()
                        .all(|(_, tile)| tile.is_uniform() == Some(0.0))
                );
            }
        }
    }

    const SKIN: [f32; 3] = [0.72, 0.48, 0.36];
    const BLUE_SCREEN: [f32; 3] = [0.05, 0.15, 0.70];
    const RED_SCREEN: [f32; 3] = [0.70, 0.10, 0.08];

    fn mix(background: [f32; 3], foreground: [f32; 3], coverage: f32) -> [f32; 4] {
        let rgb: [f32; 3] = std::array::from_fn(|channel| {
            background[channel] * (1.0 - coverage) + foreground[channel] * coverage
        });
        [rgb[0], rgb[1], rgb[2], 1.0]
    }

    #[test]
    fn chromakey_calibrated_green_blue_and_red_gradient_ramps_are_monotonic() {
        // Warm skin is intrinsically red-dominant, so it cannot reach a full
        // matte against a red screen (its excess stays positive). The red
        // calibration uses the channel-swapped cool tone to exercise the red
        // primary's full 0 -> 1 ramp instead.
        let screens = [
            (SCREEN, SKIN),
            (BLUE_SCREEN, SKIN),
            (RED_SCREEN, [0.36, 0.48, 0.72]),
        ];
        for (screen, foreground) in screens {
            let bounds = BBox::new(0, 0, 5, 1);
            let mut plate = raster(bounds, [0.0; 4]);
            for (x, coverage) in [0.0_f32, 0.25, 0.5, 0.75, 1.0].into_iter().enumerate() {
                set_rgba(&mut plate, x as i32, 0, mix(screen, foreground, coverage));
            }
            let params = ChromaKeyParams {
                screen_color: screen,
                ..ChromaKeyParams::default()
            };
            let output = keyed(&plate, None, &params);
            let mut previous = -1.0_f32;
            for x in 0..5 {
                let rgba = output.sample_rgba(x, 0);
                assert!(
                    rgba.iter().all(|value| value.is_finite()),
                    "non-finite ramp pixel on {screen:?} at x={x}: {rgba:?}"
                );
                assert!(
                    rgba[3] + 1e-6 >= previous,
                    "alpha must not decrease on {screen:?}: x={x}, {rgba:?}"
                );
                previous = rgba[3];
            }
            assert!(
                output.sample_rgba(0, 0)[3] <= 1e-6,
                "pure screen must key to zero alpha on {screen:?}"
            );
            assert!(
                output.sample_rgba(4, 0)[3] >= 1.0 - 1e-6,
                "pure foreground must key to full alpha on {screen:?}"
            );
        }

        // Premultiplied feathered green edge: the despilled, screen-subtracted
        // RGB must carry no residual green halo.
        let bounds = BBox::new(0, 0, 1, 1);
        let plate = raster(bounds, mix(SCREEN, SKIN, 0.5));
        let output = keyed(&plate, None, &ChromaKeyParams::default());
        let [red, green, blue, alpha] = output.sample_rgba(0, 0);
        assert!(
            (0.05..0.95).contains(&alpha),
            "expected a feathered matte at 0.5 coverage, got {alpha}"
        );
        assert!(
            green <= red.max(blue) + 0.02,
            "green screen halo survived at half coverage: {red} {green} {blue}"
        );
    }

    #[test]
    fn chromakey_screen_gain_balance_and_clip_black_white_calibration() {
        let bounds = BBox::new(0, 0, 1, 1);
        let half = mix(SCREEN, SKIN, 0.5);
        let plate = raster(bounds, half);
        let alpha = |params: ChromaKeyParams| keyed(&plate, None, &params).sample_rgba(0, 0)[3];

        // Raising the gain multiplies the positive screen excess and tightens
        // the matte.
        let loose = alpha(ChromaKeyParams {
            screen_gain: 0.5,
            ..ChromaKeyParams::default()
        });
        let neutral = alpha(ChromaKeyParams::default());
        let tight = alpha(ChromaKeyParams {
            screen_gain: 2.0,
            ..ChromaKeyParams::default()
        });
        assert!(
            loose > neutral + 1e-3 && neutral > tight + 1e-3,
            "screen_gain must tighten the matte: {loose} {neutral} {tight}"
        );

        // Screen balance weights the two secondary channels. With more red
        // than blue in the pixel, raising the balance lowers the green excess
        // and keeps more of the foreground.
        let asymmetric = raster(bounds, [0.30, 0.55, 0.20, 1.0]);
        let balanced = |balance: f32| {
            keyed(
                &asymmetric,
                None,
                &ChromaKeyParams {
                    screen_balance: balance,
                    ..ChromaKeyParams::default()
                },
            )
            .sample_rgba(0, 0)[3]
        };
        let red_side = balanced(1.0);
        let midpoint = balanced(0.5);
        let blue_side = balanced(0.0);
        assert!(
            red_side > midpoint && midpoint > blue_side,
            "screen_balance must shift red/blue sensitivity: {red_side} {midpoint} {blue_side}"
        );

        // clip_black / clip_white are a linear levels remap of the raw matte,
        // clamping exactly at the endpoints.
        let raw_keyer = Keyer::new(&ChromaKeyParams::default());
        let clipped_keyer = Keyer::new(&ChromaKeyParams {
            clip_black: 0.2,
            clip_white: 0.8,
            ..ChromaKeyParams::default()
        });
        let mut saw_low = false;
        let mut saw_high = false;
        for step in 0..=20 {
            let pixel = mix(SCREEN, SKIN, step as f32 / 20.0);
            let raw = raw_keyer.coverage(pixel);
            let expected = ((raw - 0.2) / 0.6).clamp(0.0, 1.0);
            let actual = clipped_keyer.coverage(pixel);
            assert!(
                (actual - expected).abs() <= 1e-6,
                "clip ramp at step {step}: raw={raw}, expected={expected}, actual={actual}"
            );
            if raw <= 0.2 {
                assert_eq!(actual, 0.0, "below clip_black must clamp to zero");
                saw_low = true;
            }
            if raw >= 0.8 {
                assert_eq!(actual, 1.0, "above clip_white must clamp to one");
                saw_high = true;
            }
        }
        assert!(saw_low && saw_high, "ramp must cross both clip endpoints");
    }

    #[test]
    fn chromakey_despill_preserves_neutral_greys_and_warm_skin_tones() {
        let bounds = BBox::new(0, 0, 4, 1);
        let neutral = [0.18, 0.18, 0.18, 1.0];
        let skin = [SKIN[0], SKIN[1], SKIN[2], 1.0];
        let spill = [0.18, 0.42, 0.18, 1.0];
        let asymmetric = [0.30, 0.42, 0.18, 1.0];
        let mut plate = raster(bounds, [0.0; 4]);
        for (x, rgba) in [neutral, skin, spill, asymmetric].into_iter().enumerate() {
            set_rgba(&mut plate, x as i32, 0, rgba);
        }
        let params = ChromaKeyParams {
            view: ChromaKeyView::Despilled,
            ..ChromaKeyParams::default()
        };
        let output = keyed(&plate, None, &params);

        // Neutral greys and warm skin never exceed the green ceiling, so they
        // must pass through bit-for-bit.
        close(output.sample_rgba(0, 0), neutral, 1e-6);
        close(output.sample_rgba(1, 0), skin, 1e-6);
        // Full despill removes the green spill down to the red/blue ceiling.
        close(output.sample_rgba(2, 0), [0.18, 0.18, 0.18, 1.0], 1e-6);

        // The bias selects which secondary channel forms the ceiling.
        let bias_red = keyed(
            &plate,
            None,
            &ChromaKeyParams {
                view: ChromaKeyView::Despilled,
                despill_bias: 1.0,
                ..params.clone()
            },
        )
        .sample_rgba(3, 0);
        let bias_blue = keyed(
            &plate,
            None,
            &ChromaKeyParams {
                view: ChromaKeyView::Despilled,
                despill_bias: 0.0,
                ..params.clone()
            },
        )
        .sample_rgba(3, 0);
        assert!(
            (bias_red[1] - 0.30).abs() <= 1e-6,
            "bias 1.0 must clip green to red: {bias_red:?}"
        );
        assert!(
            (bias_blue[1] - 0.18).abs() <= 1e-6,
            "bias 0.0 must clip green to blue: {bias_blue:?}"
        );

        // Despill switched off leaves the contaminated pixel untouched.
        let off = keyed(
            &plate,
            None,
            &ChromaKeyParams {
                view: ChromaKeyView::Despilled,
                despill: 0.0,
                ..params
            },
        );
        close(off.sample_rgba(2, 0), spill, 1e-6);
    }

    #[test]
    fn chromakey_status_alpha_and_despilled_views_plus_saturated_hdr_foreground() {
        let bounds = BBox::new(0, 0, 4, 1);
        let mut plate = raster(bounds, [0.0; 4]);
        set_rgba(&mut plate, 0, 0, [SCREEN[0], SCREEN[1], SCREEN[2], 1.0]);
        set_rgba(&mut plate, 1, 0, mix(SCREEN, SKIN, 0.5));
        set_rgba(&mut plate, 2, 0, [SKIN[0], SKIN[1], SKIN[2], 1.0]);
        let hdr = [4.5, 1.2, 0.4, 1.0];
        set_rgba(&mut plate, 3, 0, hdr);

        let status = keyed(
            &plate,
            None,
            &ChromaKeyParams {
                view: ChromaKeyView::Status,
                ..ChromaKeyParams::default()
            },
        );
        assert_eq!(status.sample_rgba(0, 0), [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(status.sample_rgba(1, 0), [0.5, 0.5, 0.5, 1.0]);
        assert_eq!(status.sample_rgba(2, 0), [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(status.sample_rgba(3, 0), [1.0, 1.0, 1.0, 1.0]);

        let alpha_view = keyed(
            &plate,
            None,
            &ChromaKeyParams {
                view: ChromaKeyView::Alpha,
                ..ChromaKeyParams::default()
            },
        );
        for x in 0..4 {
            let [red, green, blue, alpha] = alpha_view.sample_rgba(x, 0);
            assert_eq!([red, green, blue, alpha], [alpha; 4], "alpha view x={x}");
        }
        assert!(alpha_view.sample_rgba(0, 0)[3] <= 1e-6);
        assert!((0.05..0.95).contains(&alpha_view.sample_rgba(1, 0)[3]));

        let final_view = keyed(&plate, None, &ChromaKeyParams::default());
        let keyed_hdr = final_view.sample_rgba(3, 0);
        assert!(
            keyed_hdr.iter().all(|value| value.is_finite()),
            "saturated HDR foreground must stay finite: {keyed_hdr:?}"
        );
        close(keyed_hdr, hdr, 1e-5);
        assert!(
            keyed_hdr[1] <= keyed_hdr[0].max(keyed_hdr[2]) + 0.02,
            "HDR foreground picked up a screen halo: {keyed_hdr:?}"
        );
    }

    #[test]
    fn chromakey_gpu_resident_readback_failure_propagates() {
        // A GPU-resident tile whose backing buffer is too small for a full
        // tile readback makes `readback_planes` return `None`, which must
        // propagate as `NodeError` instead of silently degrading to zeros.
        // Headless/CI machines may not expose a GPU adapter; skip in that case.
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::default(),
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .ok();
        let Some(adapter) = adapter else {
            eprintln!("no GPU adapter available; skipping GPU-resident readback test");
            return;
        };
        let (device, queue) =
            match pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("test-gpu-resident-device"),
                ..Default::default()
            })) {
                Ok((device, queue)) => (device, queue),
                Err(_) => {
                    eprintln!("no GPU device available; skipping GPU-resident readback test");
                    return;
                }
            };

        // Buffer smaller than TILE_BYTES * 4: readback_planes returns None.
        let small_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("small-gpu-resident-buffer"),
            size: 64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let rgba = Arc::new(
            GpuResidentRgba::new(
                Arc::new(small_buffer),
                Arc::new(device),
                Arc::new(queue),
                None,
            )
            .expect("small gpu-resident tile constructs"),
        );

        // Plate with a GPU-resident alpha tile: plate readback must fail.
        let mut plate = raster(BBox::new(0, 0, 256, 256), [0.0; 4]);
        let mut alpha = ChannelPlane::new();
        alpha.insert(
            TileCoord::new(0, 0),
            Arc::new(
                TileBuffer::from_gpu_resident(Arc::clone(&rgba), 3, None)
                    .expect("from gpu resident"),
            ),
        );
        plate.insert_channel(Channel::RgbaAlpha, alpha);

        let result = rasterize_chroma_key(&plate, None, &ChromaKeyParams::default(), None);
        assert!(
            result.is_err(),
            "chroma key should fail on GPU-resident plate readback"
        );

        // Mask with a GPU-resident alpha tile and dilate > 0: matte apron
        // readback must fail. The plate is a readable CPU plate (rebuilt above
        // without GPU-resident planes) so any failure comes from the mask
        // apron readback, not the plate readback.
        let mut mask = raster(BBox::new(0, 0, 256, 256), [1.0; 4]);
        let mut mask_alpha = ChannelPlane::new();
        mask_alpha.insert(
            TileCoord::new(0, 0),
            Arc::new(
                TileBuffer::from_gpu_resident(Arc::clone(&rgba), 3, None)
                    .expect("from gpu resident"),
            ),
        );
        mask.insert_channel(Channel::RgbaAlpha, mask_alpha);
        let params = ChromaKeyParams {
            dilate: 1.0,
            ..ChromaKeyParams::default()
        };
        let readable_plate = raster(BBox::new(0, 0, 256, 256), [0.1, 0.7, 0.1, 1.0]);
        assert!(
            rasterize_chroma_key(&readable_plate, None, &params, None).is_ok(),
            "readable plate should key without a mask"
        );
        let result = rasterize_chroma_key(&readable_plate, Some(&mask), &params, None);
        assert!(
            result.is_err(),
            "chroma key should fail on GPU-resident mask apron readback"
        );
    }
}
