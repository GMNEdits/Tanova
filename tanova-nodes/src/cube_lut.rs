//! Maskable Adobe Cube LUT with a bounded parsed-file cache.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::SystemTime;

use tanova_kernel::{
    EvalContext, KnobTable, KnobValue, NodeCartridgeDescriptor, NodeError, NodeTrait, Packet,
};
use tanova_render::CubeLut;
use tanova_render::color::{LutInterpolation, cube_lut_raster_with_interp};

use crate::util::{float_knob, format_float, raster_input, text_knob};

type LutKey = (PathBuf, Option<SystemTime>, u64);
type LutCache = VecDeque<(LutKey, Arc<CubeLut>)>;
static LUT_CACHE: OnceLock<Mutex<LutCache>> = OnceLock::new();

fn load_cached(path: &Path) -> Result<Arc<CubeLut>, NodeError> {
    let error = |detail| {
        NodeError::Other(format!(
            "Could not load Cube LUT {}: {detail}",
            path.display()
        ))
    };
    let metadata = path.metadata().map_err(|err| error(err.to_string()))?;
    let key = (path.to_path_buf(), metadata.modified().ok(), metadata.len());
    let cache = LUT_CACHE.get_or_init(Mutex::default);
    let mut cache = cache
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(index) = cache.iter().position(|(existing, _)| *existing == key)
        && let Some(entry) = cache.remove(index)
    {
        let lut = Arc::clone(&entry.1);
        cache.push_back(entry);
        return Ok(lut);
    }
    let lut = Arc::new(CubeLut::from_file(path).map_err(error)?);
    cache.retain(|(existing, _)| existing.0 != path);
    if cache.len() >= 32 {
        cache.pop_front();
    }
    cache.push_back((key, Arc::clone(&lut)));
    Ok(lut)
}

pub fn default_knobs() -> KnobTable {
    let mut knobs = KnobTable::with_capacity(2);
    knobs.insert("file", KnobValue::Text(String::new()));
    knobs.insert("mix", KnobValue::Float(1.0));
    knobs
}

#[derive(Debug, Clone)]
pub struct CubeLutNode {
    knobs: KnobTable,
}

impl Default for CubeLutNode {
    fn default() -> Self {
        Self::from_knobs(default_knobs())
    }
}

impl CubeLutNode {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn from_knobs(knobs: KnobTable) -> Self {
        Self { knobs }
    }
    pub fn knobs(&self) -> &KnobTable {
        &self.knobs
    }
}

impl NodeTrait for CubeLutNode {
    fn evaluate(&self, ctx: &EvalContext, inputs: &[Packet]) -> Result<Packet, NodeError> {
        let input = raster_input(inputs, 0).ok_or(NodeError::MissingInput("main"))?;
        let knobs = ctx.knobs().unwrap_or(&self.knobs);
        let path = text_knob(knobs, "file", "");
        let mix = float_knob(knobs, "mix", 1.0);
        if path.trim().is_empty() || mix <= 0.0 {
            return Ok(inputs[0].clone());
        }
        let path = tanova_io::resolve_project_path(path.trim(), ctx.project_dir());
        let lut = load_cached(&path)?;
        Ok(crate::util::raster_packet(cube_lut_raster_with_interp(
            input,
            raster_input(inputs, 1),
            &lut,
            mix,
            ctx.governor(),
            LutInterpolation::Tetrahedral,
        )?))
    }

    fn serialize_to_tcl(&self) -> String {
        format!(
            "CubeLUT {{\n file \"{}\"\n mix {}\n}}",
            crate::colorspace::escape_path(&text_knob(&self.knobs, "file", "")),
            format_float(float_knob(&self.knobs, "mix", 1.0))
        )
    }
}

fn factory() -> Arc<dyn NodeTrait> {
    Arc::new(CubeLutNode::new())
}

inventory::submit! {
    NodeCartridgeDescriptor { kind: "CubeLUT", default_knobs, factory }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tanova_render::{Channel, Format, Raster2D};

    #[test]
    fn cube_lut_node_passes_through_when_empty_and_applies_3d_cube_file_with_mix() {
        let root = std::env::temp_dir().join(format!("tanova-cube-node-{}", std::process::id()));
        std::fs::create_dir_all(&root).expect("fixture directory");
        let path = root.join("swap.cube");
        std::fs::write(
            &path,
            "LUT_3D_SIZE 2\n0 0 0\n0 0 1\n0 1 0\n0 1 1\n1 0 0\n1 0 1\n1 1 0\n1 1 1\n",
        )
        .expect("cube fixture");
        let mut source = Raster2D::for_format(Format::new("test", 1, 1, 1.0));
        for (channel, value) in [
            (Channel::RgbaRed, 0.2),
            (Channel::RgbaGreen, 0.4),
            (Channel::RgbaBlue, 0.8),
            (Channel::RgbaAlpha, 1.0),
        ] {
            source.set_pixel(channel, 0, 0, value, None).expect("pixel");
        }
        let mut packet = Packet::new();
        packet.insert(source);
        let inputs = [packet];
        let mut ctx = EvalContext::new();
        ctx.insert(tanova_kernel::ProjectDir(root.clone()));
        let empty = CubeLutNode::new()
            .evaluate(&ctx, &inputs)
            .expect("empty bypass");
        let source_plane = inputs[0]
            .get::<Raster2D>()
            .and_then(|raster| raster.channel(&Channel::RgbaRed))
            .expect("source red plane");
        let bypass_plane = empty
            .get::<Raster2D>()
            .and_then(|raster| raster.channel(&Channel::RgbaRed))
            .expect("bypass red plane");
        let (coord, source_tile) = source_plane.iter().next().expect("source tile");
        assert!(Arc::ptr_eq(
            bypass_plane.get(coord).expect("bypass tile"),
            source_tile
        ));
        let mut knobs = default_knobs();
        knobs.insert("file", KnobValue::Text("swap.cube".into()));
        knobs.insert("mix", KnobValue::Float(0.5));
        let result = CubeLutNode::from_knobs(knobs.clone())
            .evaluate(&ctx, &inputs)
            .expect("apply LUT");
        for (actual, expected) in result
            .get::<Raster2D>()
            .expect("result raster")
            .sample_rgba(0, 0)
            .into_iter()
            .zip([0.5, 0.4, 0.5, 1.0])
        {
            assert!((actual - expected).abs() < 1e-5);
        }
        let cached = load_cached(&path).expect("cached LUT");
        assert!(Arc::ptr_eq(&cached, &load_cached(&path).expect("same LUT")));
        std::fs::write(&path, "LUT_1D_SIZE 2\n0 0 0\n1 1 1\n").expect("replace LUT");
        assert!(!Arc::ptr_eq(
            &cached,
            &load_cached(&path).expect("revised LUT")
        ));
        knobs.insert("file", KnobValue::Text("missing.cube".into()));
        assert!(
            CubeLutNode::from_knobs(knobs)
                .evaluate(&ctx, &inputs)
                .is_err()
        );
        std::fs::remove_dir_all(root).expect("cleanup");
    }
}
