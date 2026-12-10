//! Maskable Adobe Cube LUT with a bounded parsed-file cache.

use std::collections::{VecDeque, hash_map::DefaultHasher};
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use tanova_kernel::{
    EvalContext, KnobTable, KnobValue, NodeCartridgeDescriptor, NodeError, NodeTrait, Packet,
};
use tanova_render::CubeLut;
use tanova_render::color::{LutInterpolation, cube_lut_raster_with_interp};

use crate::util::{float_knob, format_float, raster_input, text_knob};

type LutKey = (PathBuf, Option<SystemTime>, u64);
type LutCache = VecDeque<(LutKey, Arc<CubeLut>)>;
static LUT_CACHE: OnceLock<Mutex<LutCache>> = OnceLock::new();

/// Removes parsed LUTs for the resolved file path.
pub fn invalidate_cube_lut_path(path: &Path) {
    if let Some(cache) = LUT_CACHE.get() {
        cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .retain(|(key, _)| key.0 != path);
    }
}

/// Drops all cached parsed LUTs.
pub fn clear_cube_lut_cache() {
    if let Some(cache) = LUT_CACHE.get() {
        cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }
}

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

fn resolved_lut_path(knobs: &KnobTable, project_dir: Option<&Path>) -> Option<PathBuf> {
    let raw = text_knob(knobs, "file", "");
    let path = raw.trim();
    (!path.is_empty()).then(|| tanova_io::resolve_project_path(path, project_dir))
}

impl NodeTrait for CubeLutNode {
    fn cache_salt(&self, knobs: &KnobTable, project_dir: Option<&Path>) -> u64 {
        let Some(metadata) =
            resolved_lut_path(knobs, project_dir).and_then(|path| path.metadata().ok())
        else {
            return 0;
        };
        let modified = metadata.modified().ok().map(|time| {
            let (negative, duration) = match time.duration_since(UNIX_EPOCH) {
                Ok(duration) => (false, duration),
                Err(error) => (true, error.duration()),
            };
            (negative, duration.as_secs(), duration.subsec_nanos())
        });
        let mut hash = DefaultHasher::new();
        (metadata.len(), modified).hash(&mut hash);
        hash.finish().max(1)
    }

    fn evaluate(&self, ctx: &EvalContext, inputs: &[Packet]) -> Result<Packet, NodeError> {
        let input = raster_input(inputs, 0).ok_or(NodeError::MissingInput("main"))?;
        let knobs = ctx.knobs().unwrap_or(&self.knobs);
        let mix = float_knob(knobs, "mix", 1.0);
        if mix <= 0.0 {
            return Ok(inputs[0].clone());
        }
        let Some(path) = resolved_lut_path(knobs, ctx.project_dir()) else {
            return Ok(inputs[0].clone());
        };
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
    fn dag_reloads_external_lut_on_the_same_frame_without_purge() {
        use tanova_kernel::{Dag, MemoryGovernor, NodeId, PortId, ProjectDir, RenderEpoch, Time};

        crate::ensure_linked();
        let root = std::env::temp_dir().join(format!("tanova-cube-dag-{}", std::process::id()));
        std::fs::create_dir_all(&root).expect("fixture directory");
        let path = root.join("live.cube");
        std::fs::write(&path, "LUT_1D_SIZE 2\n0 0 0\n1 1 1\n").expect("identity LUT");
        let modified = path
            .metadata()
            .expect("metadata")
            .modified()
            .expect("mtime");
        let mut dag = Dag::new();
        let constant = NodeId(1);
        let lut = NodeId(2);
        dag.add_node(constant, "Constant").expect("Constant");
        dag.add_node(lut, "CubeLUT").expect("CubeLUT");
        dag.connect(constant, lut, PortId(0)).expect("connect");
        for (name, value) in [
            ("format_width", KnobValue::Int(1)),
            ("format_height", KnobValue::Int(1)),
            ("color", KnobValue::Color([0.2, 0.4, 0.8, 1.0])),
        ] {
            dag.set_knob(constant, name, value).expect("Constant knob");
        }
        dag.set_knob(lut, "file", KnobValue::Text("live.cube".into()))
            .expect("LUT file");
        let mut ctx = EvalContext::new();
        ctx.insert(ProjectDir(root.clone()));
        ctx.insert(Time(12.0));
        let governor = MemoryGovernor::new(8 * 1024 * 1024);
        let epoch = RenderEpoch::new();
        let sample = |dag: &mut Dag| {
            dag.evaluate_pull(lut, &ctx, &governor, &epoch, epoch.current())
                .expect("same-frame evaluation")
                .get::<Raster2D>()
                .expect("LUT pixels")
                .sample_rgba(0, 0)
        };
        assert_eq!(sample(&mut dag), [0.2, 0.4, 0.8, 1.0]);
        std::fs::write(&path, "TITLE \"Black\"\nLUT_1D_SIZE 2\n0 0 0\n0 0 0\n").expect("new LUT");
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .expect("LUT")
            .set_modified(modified)
            .expect("restore identical timestamp");
        assert_eq!(sample(&mut dag), [0.0, 0.0, 0.0, 1.0]);
        std::fs::write(&path, "TITLE \"Black\"\nLUT_1D_SIZE 2\n0 0 0\n1 1 1\n")
            .expect("same length refresh");
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .expect("LUT")
            .set_modified(modified + std::time::Duration::from_secs(1))
            .expect("new timestamp");
        assert_eq!(sample(&mut dag), [0.2, 0.4, 0.8, 1.0]);
        std::fs::remove_dir_all(root).expect("cleanup");
    }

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
