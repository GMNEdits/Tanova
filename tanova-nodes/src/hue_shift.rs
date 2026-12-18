//! Masked global and selective hue grading in linear RGBA.

use std::sync::Arc;

use crate::util::{bool_knob, float_knob, format_float, raster_input, raster_packet};
use tanova_kernel::{
    EvalContext, KnobTable, KnobValue, NodeCartridgeDescriptor, NodeError, NodeTrait, Packet,
};
use tanova_render::ops::{mask_value, uniform_mask_value, uniform_rgba};
use tanova_render::{Channel, TILE_PIXELS, TILE_SIZE, TileBuffer, world_to_tile};

const RGB: [Channel; 3] = [Channel::RgbaRed, Channel::RgbaGreen, Channel::RgbaBlue];

pub fn default_knobs() -> KnobTable {
    let mut knobs = KnobTable::with_capacity(11);
    knobs.insert("range_mode", KnobValue::Text("all".into()));
    for (name, value) in [
        ("hue_rotation", 0.0),
        ("saturation", 1.0),
        ("brightness", 1.0),
        ("target_hue", 120.0),
        ("hue_width", 60.0),
        ("hue_softness", 30.0),
        ("min_saturation", 0.0),
        ("mix", 1.0),
    ] {
        knobs.insert(name, KnobValue::Float(value));
    }
    knobs.insert("unpremult", KnobValue::Bool(false));
    knobs.insert("invert_mask", KnobValue::Bool(false));
    knobs
}

#[derive(Debug, Clone)]
pub struct HueShiftNode {
    knobs: KnobTable,
}

impl Default for HueShiftNode {
    fn default() -> Self {
        Self::from_knobs(default_knobs())
    }
}

impl HueShiftNode {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_knobs(knobs: KnobTable) -> Self {
        Self { knobs }
    }
}

struct HueShiftOp {
    selective: bool,
    rotation: f32,
    saturation: f32,
    brightness: f32,
    target: f32,
    width: f32,
    softness: f32,
    min_saturation: f32,
    unpremult: bool,
    invert_mask: bool,
    mix: f32,
}

impl HueShiftOp {
    fn from_knobs(knobs: &KnobTable) -> Self {
        let number = |name, default| {
            let value = float_knob(knobs, name, default);
            if value.is_finite() { value } else { default }
        };
        Self {
            selective: matches!(knobs.get("range_mode"), Some(KnobValue::Text(mode)) if mode == "selective"),
            rotation: number("hue_rotation", 0.0) % 360.0,
            saturation: number("saturation", 1.0).clamp(0.0, 4.0),
            brightness: number("brightness", 1.0).clamp(0.0, 4.0),
            target: number("target_hue", 120.0).clamp(0.0, 360.0),
            width: number("hue_width", 60.0).clamp(1.0, 360.0),
            softness: number("hue_softness", 30.0).clamp(0.0, 180.0),
            min_saturation: number("min_saturation", 0.0).clamp(0.0, 1.0),
            unpremult: bool_knob(knobs, "unpremult", false),
            invert_mask: bool_knob(knobs, "invert_mask", false),
            mix: number("mix", 1.0).clamp(0.0, 1.0),
        }
    }

    fn identity(&self) -> bool {
        self.mix <= 0.0
            || (self.rotation.abs() < 1e-6
                && (self.saturation - 1.0).abs() < 1e-6
                && (self.brightness - 1.0).abs() < 1e-6)
    }

    fn qualify(&self, hue: f64, saturation: f64) -> f64 {
        if !self.selective {
            return 1.0;
        }
        let distance = ((hue - f64::from(self.target) + 180.0).rem_euclid(360.0) - 180.0).abs();
        let outside = distance - f64::from(self.width) * 0.5;
        let band = if outside <= 0.0 {
            1.0
        } else if self.softness > 0.0 {
            1.0 - smoothstep(outside / f64::from(self.softness))
        } else {
            0.0
        };
        let floor = f64::from(self.min_saturation);
        // Fade in above the qualifier floor. A floor of 1 selects only
        // fully saturated colors.
        let saturation_weight = if saturation < floor {
            0.0
        } else if floor > 0.0 && floor < 1.0 {
            smoothstep((saturation - floor) / floor.min(1.0 - floor))
        } else {
            1.0
        };
        band * saturation_weight
    }

    fn apply(&self, [r, g, b, alpha]: [f32; 4], weight: f32) -> [f32; 3] {
        let original = [r, g, b];
        if weight <= 0.0 || !original.iter().all(|value| value.is_finite()) {
            return original;
        }
        let scale = if self.unpremult && alpha.is_finite() && alpha > 1e-6 {
            f64::from(alpha)
        } else {
            1.0
        };
        let rgb = original.map(|channel| f64::from(channel) / scale);
        let floor = rgb[0].min(rgb[1]).min(rgb[2]).min(0.0);
        let [hue, saturation, value] = rgb_to_hsv(rgb.map(|channel| channel - floor));
        let weight = f64::from(weight) * self.qualify(hue, saturation);
        if weight <= 0.0 {
            return original;
        }
        let adjusted = hsv_to_rgb(
            hue + f64::from(self.rotation),
            saturation * f64::from(self.saturation),
            value,
        );
        std::array::from_fn(|channel| {
            let shifted = (adjusted[channel] + floor) * f64::from(self.brightness) * scale;
            let base = f64::from(original[channel]);
            (base * (1.0 - weight) + shifted * weight)
                .clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32
        })
    }
}

fn smoothstep(value: f64) -> f64 {
    let t = value.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn rgb_to_hsv([r, g, b]: [f64; 3]) -> [f64; 3] {
    let max = r.max(g).max(b);
    let delta = max - r.min(g).min(b);
    if delta <= 1e-7 || max <= 1e-7 {
        return [0.0, 0.0, max];
    }
    let sector = if max == r {
        (g - b) / delta
    } else if max == g {
        2.0 + (b - r) / delta
    } else {
        4.0 + (r - g) / delta
    };
    [(sector * 60.0).rem_euclid(360.0), delta / max, max]
}

fn hsv_to_rgb(hue: f64, saturation: f64, value: f64) -> [f64; 3] {
    let hue = hue.rem_euclid(360.0) / 60.0;
    let chroma = value * saturation;
    let secondary = chroma * (1.0 - (hue.rem_euclid(2.0) - 1.0).abs());
    let rgb = match hue as u8 {
        0 => [chroma, secondary, 0.0],
        1 => [secondary, chroma, 0.0],
        2 => [0.0, chroma, secondary],
        3 => [0.0, secondary, chroma],
        4 => [secondary, 0.0, chroma],
        _ => [chroma, 0.0, secondary],
    };
    rgb.map(|channel| channel + (value - chroma))
}

impl NodeTrait for HueShiftNode {
    fn evaluate(&self, ctx: &EvalContext, inputs: &[Packet]) -> Result<Packet, NodeError> {
        let input = raster_input(inputs, 0).ok_or(NodeError::MissingInput("in"))?;
        let mask = raster_input(inputs, 1);
        let op = HueShiftOp::from_knobs(ctx.knobs().unwrap_or(&self.knobs));
        if op.identity() {
            return Ok(inputs[0].clone());
        }

        let weight = |factor: f32| {
            let factor = if factor.is_finite() {
                factor.clamp(0.0, 1.0)
            } else {
                0.0
            };
            op.mix
                * if op.invert_mask && mask.is_some() {
                    1.0 - factor
                } else {
                    factor
                }
        };
        let mut output = input.clone();
        for tile in input.bbox.tile_coords() {
            let bounds = tile.to_bbox();
            let region = bounds.intersection(&input.bbox);
            let uniform_weight = uniform_mask_value(mask, tile, region).map(weight);
            if uniform_weight == Some(0.0) {
                continue;
            }
            if let Some((rgba, weight)) = uniform_rgba(input, tile, region).zip(uniform_weight) {
                for (channel, value) in RGB.into_iter().zip(op.apply(rgba, weight)) {
                    output
                        .channels
                        .entry(channel)
                        .or_default()
                        .insert(tile, Arc::new(TileBuffer::new_uniform(value)));
                }
                continue;
            }
            // Cache per-tile TileBuffer references for direct reads, avoiding
            // per-pixel `Raster2D::sample_rgba` HashMap lookups.
            // All pixels in `region` lie inside `input.bbox` and map to this
            // output tile's local coordinates.
            let input_red = input
                .channel(&Channel::RgbaRed)
                .and_then(|p| p.get(&tile))
                .map(Arc::as_ref);
            let input_green = input
                .channel(&Channel::RgbaGreen)
                .and_then(|p| p.get(&tile))
                .map(Arc::as_ref);
            let input_blue = input
                .channel(&Channel::RgbaBlue)
                .and_then(|p| p.get(&tile))
                .map(Arc::as_ref);
            let input_alpha = input
                .channel(&Channel::RgbaAlpha)
                .and_then(|p| p.get(&tile))
                .map(Arc::as_ref);
            let input_has_alpha = input.channels.contains_key(&Channel::RgbaAlpha);

            let mask_plane = mask
                .and_then(|m| {
                    m.channel(&Channel::RgbaAlpha)
                        .or_else(|| m.channel(&Channel::RgbaRed))
                })
                .and_then(|p| p.get(&tile))
                .map(Arc::as_ref);
            let mask_bbox = mask.map(|m| m.bbox).unwrap_or_default();
            let mask_edge = mask.map(|m| m.edge_mode).unwrap_or_default();

            let lx_offset = bounds.min_x as u32;
            let ly_offset = bounds.min_y as u32;

            let read_input = |wx: i32, wy: i32| -> [f32; 4] {
                let lx = wx.wrapping_sub(lx_offset as i32) as u32;
                let ly = wy.wrapping_sub(ly_offset as i32) as u32;
                let r = input_red.map_or(0.0, |b| b.get(lx, ly));
                let g = input_green.map_or(0.0, |b| b.get(lx, ly));
                let b = input_blue.map_or(0.0, |b| b.get(lx, ly));
                let a = if input_has_alpha {
                    input_alpha.map_or(0.0, |b| b.get(lx, ly))
                } else {
                    1.0
                };
                [r, g, b, a]
            };

            let read_mask = |wx: i32, wy: i32| -> f32 {
                let Some(buffer) = mask_plane else {
                    return 1.0;
                };
                let Some((rx, ry)) = mask_edge.resolve_coord(wx, wy, mask_bbox) else {
                    return 0.0;
                };
                let (tc, lx, ly) = world_to_tile(rx, ry);
                if tc != tile {
                    return mask_value(mask, wx, wy);
                }
                buffer.get(lx, ly)
            };

            let first = {
                let wx = region.min_x;
                let wy = region.min_y;
                let weight = uniform_weight.unwrap_or_else(|| weight(read_mask(wx, wy)));
                op.apply(read_input(wx, wy), weight)
            };
            let mut values = first.map(|value| vec![value; TILE_PIXELS]);
            for y in region.min_y..region.max_y {
                let row = (y - bounds.min_y) as usize * TILE_SIZE as usize;
                for x in region.min_x..region.max_x {
                    let index = row + (x - bounds.min_x) as usize;
                    let wx = x;
                    let wy = y;
                    let weight = uniform_weight.unwrap_or_else(|| weight(read_mask(wx, wy)));
                    let rgba = op.apply(read_input(wx, wy), weight);
                    for (plane, value) in values.iter_mut().zip(rgba) {
                        plane[index] = value;
                    }
                }
            }
            for (channel, values) in RGB.into_iter().zip(values) {
                let buffer = TileBuffer::from_vec_or_uniform(values, ctx.governor())?;
                output
                    .channels
                    .entry(channel)
                    .or_default()
                    .insert(tile, Arc::new(buffer));
            }
        }
        Ok(raster_packet(output))
    }

    fn serialize_to_tcl(&self) -> String {
        let op = HueShiftOp::from_knobs(&self.knobs);
        format!(
            "HueShift {{\n range_mode {}\n hue_rotation {}\n saturation {}\n brightness {}\n target_hue {}\n hue_width {}\n hue_softness {}\n min_saturation {}\n unpremult {}\n invert_mask {}\n mix {}\n}}",
            if op.selective { "selective" } else { "all" },
            format_float(op.rotation),
            format_float(op.saturation),
            format_float(op.brightness),
            format_float(op.target),
            format_float(op.width),
            format_float(op.softness),
            format_float(op.min_saturation),
            op.unpremult,
            op.invert_mask,
            format_float(op.mix),
        )
    }
}

inventory::submit! {
    NodeCartridgeDescriptor {
        kind: "HueShift", default_knobs, factory: || Arc::new(HueShiftNode::new())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tanova_render::{Format, Raster2D, TileCoord};

    fn image(pixels: &[[f32; 4]]) -> Raster2D {
        let mut raster = Raster2D::for_format(Format::new("test", pixels.len() as u32, 1, 1.0));
        for (x, rgba) in pixels.iter().enumerate() {
            for (channel, value) in RGB.into_iter().chain([Channel::RgbaAlpha]).zip(rgba) {
                raster
                    .set_pixel(channel, x as i32, 0, *value, None)
                    .unwrap();
            }
        }
        raster
    }

    fn eval(knobs: &[(&str, KnobValue)], inputs: &[Packet]) -> Packet {
        let mut table = default_knobs();
        for (name, value) in knobs {
            table.insert(*name, value.clone());
        }
        HueShiftNode::from_knobs(table)
            .evaluate(&EvalContext::new(), inputs)
            .unwrap()
    }

    #[test]
    fn rotates_red_and_wraps_with_identity_packet() {
        let mut input = raster_packet(image(&[[1.0, 0.0, 0.0, 1.0]]));
        input.insert("passthrough marker");
        let inputs = [input];
        for (rotation, expected) in [(120.0, [0.0, 1.0, 0.0, 1.0]), (240.0, [0.0, 0.0, 1.0, 1.0])] {
            let packet = eval(&[("hue_rotation", KnobValue::Float(rotation))], &inputs);
            assert_eq!(
                packet.get::<Raster2D>().unwrap().sample_rgba(0, 0),
                expected
            );
        }
        for rotation in [0.0, 360.0] {
            let packet = eval(&[("hue_rotation", KnobValue::Float(rotation))], &inputs);
            assert_eq!(packet.get::<&str>(), Some(&"passthrough marker"));
            assert_eq!(
                packet.get::<Raster2D>().unwrap().sample_rgba(0, 0),
                [1.0, 0.0, 0.0, 1.0]
            );
        }
    }

    #[test]
    fn selective_wedge_desaturates_green_and_protects_red_and_neutrals() {
        let input = raster_packet(image(&[
            [0.0, 1.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 1.0],
            [0.5, 0.5, 0.5, 1.0],
        ]));
        let packet = eval(
            &[
                ("range_mode", KnobValue::Text("selective".into())),
                ("saturation", KnobValue::Float(0.0)),
                ("min_saturation", KnobValue::Float(0.2)),
            ],
            &[input],
        );
        let raster = packet.get::<Raster2D>().unwrap();
        assert_eq!(raster.sample_rgba(0, 0), [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(raster.sample_rgba(1, 0), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(raster.sample_rgba(2, 0), [0.5, 0.5, 0.5, 1.0]);
    }

    #[test]
    fn preserves_premultiplied_scaling_negative_rgb_and_hdr() {
        let inputs = [raster_packet(image(&[
            [0.5, 0.0, 0.0, 0.5],
            [5.0, -0.25, -0.25, 1.0],
            [f32::MAX, -f32::MAX, 0.0, 1.0],
        ]))];
        let knobs = [
            ("unpremult", KnobValue::Bool(true)),
            ("hue_rotation", KnobValue::Float(120.0)),
            ("brightness", KnobValue::Float(2.0)),
        ];
        let packet = eval(&knobs, &inputs);
        let raster = packet.get::<Raster2D>().unwrap();
        assert_eq!(raster.sample_rgba(0, 0), [0.0, 1.0, 0.0, 0.5]);
        assert_eq!(raster.sample_rgba(1, 0), [-0.5, 10.0, -0.5, 1.0]);
        assert!(raster.sample_rgba(2, 0).iter().all(|v| v.is_finite()));
    }

    #[test]
    fn mask_outside_value_inversion_and_mix_keep_unmodified_tiles_shared() {
        let mut raster = image(&[[1.0, 0.0, 0.0, 1.0]]);
        raster.set_pixel(Channel::DepthZ, 0, 0, 3.0, None).unwrap();
        let depth = Arc::clone(
            raster
                .channel(&Channel::DepthZ)
                .unwrap()
                .get(&TileCoord::new(0, 0))
                .unwrap(),
        );
        let red = Arc::clone(
            raster
                .channel(&Channel::RgbaRed)
                .unwrap()
                .get(&TileCoord::new(0, 0))
                .unwrap(),
        );
        let mut input = raster_packet(raster);
        input.insert("passthrough marker");
        let mut mask = image(&[[0.0; 4]]);
        mask.bbox.min_x = 1;
        mask.channel_mut(&Channel::RgbaAlpha)
            .unwrap()
            .set_outside_value(1.0);
        let inputs = [input, raster_packet(mask)];
        let rotation = ("hue_rotation", KnobValue::Float(120.0));
        let inverted = ("invert_mask", KnobValue::Bool(true));
        for (knobs, input, expected) in [
            (vec![rotation.clone()], &inputs[..], [0.0, 1.0, 0.0, 1.0]),
            (
                vec![rotation.clone(), inverted.clone()],
                &inputs[..],
                [1.0, 0.0, 0.0, 1.0],
            ),
            (
                vec![rotation.clone(), inverted],
                &inputs[..1],
                [0.0, 1.0, 0.0, 1.0],
            ),
        ] {
            let packet = eval(&knobs, input);
            let raster = packet.get::<Raster2D>().unwrap();
            assert_eq!(raster.sample_rgba(0, 0), expected);
            let tile = TileCoord::new(0, 0);
            assert!(Arc::ptr_eq(
                &depth,
                raster
                    .channel(&Channel::DepthZ)
                    .unwrap()
                    .get(&tile)
                    .unwrap()
            ));
            if expected[0] == 1.0 {
                assert!(Arc::ptr_eq(
                    &red,
                    raster
                        .channel(&Channel::RgbaRed)
                        .unwrap()
                        .get(&tile)
                        .unwrap()
                ));
            }
        }
        assert_eq!(
            eval(&[rotation, ("mix", KnobValue::Float(0.0))], &inputs).get::<&str>(),
            Some(&"passthrough marker")
        );
    }

    #[test]
    fn requires_input() {
        assert!(matches!(
            HueShiftNode::new().evaluate(&EvalContext::new(), &[]),
            Err(NodeError::MissingInput("in"))
        ));
    }
}
