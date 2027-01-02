//! Checkerboard source in bottom-left world coordinates.

use std::sync::Arc;

use crate::constant::{DEFAULT_HEIGHT, DEFAULT_WIDTH};
use crate::util::{color_knob, format_color, int_knob};
use tanova_kernel::{
    EvalContext, KnobTable, KnobValue, NodeCartridgeDescriptor, NodeError, NodeTrait, Packet,
};
use tanova_render::{
    Channel, ChannelPlane, Format, Raster2D, TILE_PIXELS, TILE_SIZE, TileBuffer, TileCoord,
    parallel_map_ordered,
};

const COLOR0: [f32; 4] = [0.1, 0.1, 0.1, 1.0];
const COLOR1: [f32; 4] = [0.5, 0.5, 0.5, 1.0];

pub fn default_knobs() -> KnobTable {
    let mut knobs = KnobTable::with_capacity(5);
    knobs.insert("boxsize", KnobValue::Int(64));
    knobs.insert("color0", KnobValue::Color(COLOR0));
    knobs.insert("color1", KnobValue::Color(COLOR1));
    knobs.insert("format_width", KnobValue::Int(DEFAULT_WIDTH));
    knobs.insert("format_height", KnobValue::Int(DEFAULT_HEIGHT));
    knobs
}

#[derive(Debug, Clone)]
pub struct CheckerBoardNode {
    knobs: KnobTable,
}

impl Default for CheckerBoardNode {
    fn default() -> Self {
        Self::from_knobs(default_knobs())
    }
}

impl CheckerBoardNode {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_knobs(knobs: KnobTable) -> Self {
        Self { knobs }
    }
}

struct CheckerBoardOp {
    boxsize: i64,
    colors: [[f32; 4]; 2],
    width: i64,
    height: i64,
}

impl CheckerBoardOp {
    fn from_knobs(knobs: &KnobTable) -> Self {
        Self {
            boxsize: int_knob(knobs, "boxsize", 64),
            colors: [
                color_knob(knobs, "color0", COLOR0),
                color_knob(knobs, "color1", COLOR1),
            ],
            width: int_knob(knobs, "format_width", DEFAULT_WIDTH),
            height: int_knob(knobs, "format_height", DEFAULT_HEIGHT),
        }
    }

    fn dimensions(&self, ctx: &EvalContext) -> (u32, u32) {
        if ctx.knobs().is_none()
            && (self.width, self.height) == (DEFAULT_WIDTH, DEFAULT_HEIGHT)
            && let Some(format) = ctx.project_format()
        {
            return (format.width, format.height);
        }
        (
            self.width.clamp(1, 8192) as u32,
            self.height.clamp(1, 8192) as u32,
        )
    }
}

impl NodeTrait for CheckerBoardNode {
    fn evaluate(&self, ctx: &EvalContext, _inputs: &[Packet]) -> Result<Packet, NodeError> {
        let op = CheckerBoardOp::from_knobs(ctx.knobs().unwrap_or(&self.knobs));
        let (width, height) = op.dimensions(ctx);
        let scale = ctx.proxy_scale();
        let format = Format::new("CheckerBoard2", width, height, 1.0).scaled(scale);
        let mut output = Raster2D::for_format(format);
        let mut planes: [ChannelPlane; 4] = std::array::from_fn(|_| ChannelPlane::new());
        let uniform: [_; 4] = std::array::from_fn(|c| {
            (op.colors[0][c].to_bits() == op.colors[1][c].to_bits())
                .then(|| Arc::new(TileBuffer::new_uniform(op.colors[0][c])))
        });
        let boxsize = if scale == 1.0 {
            op.boxsize.max(1)
        } else {
            ((op.boxsize as f32 * scale).round() as i64).max(1)
        };
        let roi = crate::blur::raster_roi(ctx, output.format.to_bbox());
        let tiles = tanova_render::tile_coords_for_roi(output.bbox, roi);
        let compute_tile =
            |&tile: &TileCoord| -> Result<(TileCoord, [Arc<TileBuffer>; 4]), NodeError> {
                let (ox, oy) = tile.origin_world();
                let stride = TILE_SIZE as usize;
                let mut col_parity = [0usize; TILE_SIZE as usize];
                if uniform.iter().any(Option::is_none) {
                    for (x, parity) in col_parity.iter_mut().enumerate() {
                        *parity =
                            ((i64::from(ox) + x as i64).div_euclid(boxsize)).rem_euclid(2) as usize;
                    }
                }
                let compute_channel = |c: usize| -> Result<Arc<TileBuffer>, NodeError> {
                    if let Some(buffer) = &uniform[c] {
                        return Ok(Arc::clone(buffer));
                    }
                    let mut even_row = [0.0f32; TILE_SIZE as usize];
                    let mut odd_row = [0.0f32; TILE_SIZE as usize];
                    for (x, parity) in col_parity.iter().enumerate() {
                        even_row[x] = op.colors[*parity][c];
                        odd_row[x] = op.colors[1 - *parity][c];
                    }
                    let mut channel_data = vec![0.0f32; TILE_PIXELS];
                    for y in 0..stride {
                        let row_parity =
                            (i64::from(oy) + y as i64).div_euclid(boxsize).rem_euclid(2);
                        let row = if row_parity == 0 { &even_row } else { &odd_row };
                        let start = y * stride;
                        channel_data[start..start + stride].copy_from_slice(row);
                    }
                    Ok(Arc::new(TileBuffer::from_vec(
                        channel_data,
                        ctx.governor(),
                    )?))
                };
                let buffers = [
                    compute_channel(0)?,
                    compute_channel(1)?,
                    compute_channel(2)?,
                    compute_channel(3)?,
                ];
                Ok((tile, buffers))
            };
        let results = parallel_map_ordered(&tiles, compute_tile)?;
        for (tile, buffers) in results {
            for (plane, buffer) in planes.iter_mut().zip(buffers) {
                plane.insert(tile, buffer);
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
            output.insert_channel(channel, plane);
        }
        Ok(crate::util::raster_packet(output))
    }

    fn serialize_to_tcl(&self) -> String {
        let op = CheckerBoardOp::from_knobs(&self.knobs);
        format!(
            "CheckerBoard2 {{\n boxsize {}\n color0 {{{}}}\n color1 {{{}}}\n format_width {}\n format_height {}\n}}",
            op.boxsize,
            format_color(op.colors[0]),
            format_color(op.colors[1]),
            op.width,
            op.height
        )
    }
}

inventory::submit! {
    NodeCartridgeDescriptor {
        kind: "CheckerBoard2", default_knobs, factory: || Arc::new(CheckerBoardNode::new()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tanova_kernel::{MemoryGovernor, ProjectFormat};

    #[test]
    fn checks_follow_world_coordinates_across_tiles() {
        let mut ctx = EvalContext::new();
        ctx.insert(ProjectFormat::new(260, 70));
        let mut knobs = default_knobs();
        knobs.insert("boxsize", KnobValue::Int(65));
        let packet = CheckerBoardNode::from_knobs(knobs)
            .evaluate(&ctx, &[])
            .unwrap();
        let raster = packet.get::<Raster2D>().unwrap();
        assert_eq!((raster.format.width, raster.format.height), (260, 70));
        assert_eq!(raster.sample_rgba(0, 0), COLOR0);
        assert_eq!(raster.sample_rgba(65, 0), COLOR1);
        assert_eq!(raster.sample_rgba(255, 0), COLOR1);
        assert_eq!(raster.sample_rgba(256, 0), COLOR1);
        assert_eq!(raster.sample_rgba(256, 65), COLOR0);
    }

    #[test]
    fn matching_colors_need_no_dense_memory() {
        let mut ctx = EvalContext::new();
        let governor = MemoryGovernor::new(0);
        ctx.insert(governor.clone());
        let mut knobs = default_knobs();
        knobs.insert("color1", KnobValue::Color(COLOR0));
        let packet = CheckerBoardNode::from_knobs(knobs)
            .evaluate(&ctx, &[])
            .unwrap();
        let raster = packet.get::<Raster2D>().unwrap();
        assert_eq!(raster.sample_rgba(1919, 1079), COLOR0);
        assert_eq!(governor.allocated_bytes(), 0);
    }
}
