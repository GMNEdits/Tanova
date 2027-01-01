use tanova_kernel::{EvalContext, KnobTable, KnobValue, Packet, ProjectFormat, find_cartridge};
use tanova_render::{Channel, Format, MergeOp, Raster2D};

#[test]
fn hdr_stress_pixels_stay_finite_across_input_cartridges() {
    tanova_nodes::ensure_linked();
    let mut image = Raster2D::for_format(Format::new("HDR sweep", 3, 1, 1.0));
    for (x, pixel) in [
        [-2.5, 0.0, 25.0, 0.0],
        [-0.5, 0.18, 12.0, 1e-6],
        [0.5, 1.5, -1.0, 1.0],
    ]
    .into_iter()
    .enumerate()
    {
        for (channel, value) in [
            Channel::RgbaRed,
            Channel::RgbaGreen,
            Channel::RgbaBlue,
            Channel::RgbaAlpha,
        ]
        .into_iter()
        .zip(pixel)
        {
            image
                .set_pixel(channel, x as i32, 0, value, None)
                .expect("fixture pixel");
        }
    }
    let mut packet = Packet::new();
    packet.insert(image);
    let mut context = EvalContext::new();
    context.insert(ProjectFormat::new(3, 1));
    let lut_path =
        std::env::temp_dir().join(format!("tanova-hdr-sweep-{}.cube", std::process::id()));
    std::fs::write(
        &lut_path,
        "LUT_3D_SIZE 2\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n",
    )
    .expect("LUT fixture");
    for kind in [
        "Blur",
        "ChromaKey",
        "Clamp",
        "ColorCorrect",
        "Colorspace",
        "Crop",
        "CubeLUT",
        "Defocus",
        "Dot",
        "FrameHold",
        "Glow",
        "Grade",
        "Invert",
        "Keyer",
        "Mirror",
        "Premult",
        "Reformat",
        "Roto",
        "RotoPaint",
        "Saturation",
        "Shuffle",
        "Switch",
        "TimeOffset",
        "Tracker",
        "Unpremult",
        "Viewer",
        "Write",
    ] {
        let descriptor = find_cartridge(kind).expect("registered cartridge");
        let mut knobs = (descriptor.default_knobs)();
        match kind {
            "Blur" | "Defocus" | "Glow" => {
                knobs.insert("size", KnobValue::Float(1.5));
            }
            "Colorspace" => {
                knobs.insert("out_space", KnobValue::Text("LogC3".into()));
            }
            "CubeLUT" => {
                knobs.insert(
                    "file",
                    KnobValue::Text(lut_path.to_string_lossy().into_owned()),
                );
            }
            "ColorCorrect" => {
                knobs.insert("gamma", KnobValue::Float(0.01));
            }
            "Tracker" => {
                knobs.insert("transform", KnobValue::Text("match_move".into()));
                knobs.insert("track1_ref", KnobValue::Color([0.0, 0.0, 0.0, 0.0]));
                knobs.insert("track1", KnobValue::Color([1.5, 0.5, 0.0, 0.0]));
            }
            "RotoPaint" => {
                knobs.insert(
                    "paint_data",
                    KnobValue::Text(
                        "p1|1:b:1:a:1.5,0.5,-2.5,0.25:1.5:1:0.75:0.25:0,0:1.5,0.5".into(),
                    ),
                );
            }
            _ => {}
        }
        if matches!(kind, "Grade" | "ColorCorrect" | "Saturation") {
            knobs.insert("unpremult", KnobValue::Bool(true));
        }
        assert_finite(kind, &context, knobs, std::slice::from_ref(&packet));
    }
    for mix in [0.0, 0.5, 1.0] {
        let mut knobs = tanova_nodes::grade::default_knobs();
        knobs.insert("gamma", KnobValue::Color([0.01; 4]));
        knobs.insert("mix", KnobValue::Float(mix));
        knobs.insert("unpremult", KnobValue::Bool(true));
        assert_finite("Grade", &context, knobs, std::slice::from_ref(&packet));
    }
    let mut background = Raster2D::for_format(Format::new("HDR background", 3, 1, 1.0));
    background
        .set_pixel(Channel::RgbaRed, 0, 0, 2.5, None)
        .expect("cancelling denominator");
    background
        .set_pixel(Channel::RgbaRed, 1, 0, -5.0, None)
        .expect("negative pair");
    background
        .set_pixel(Channel::RgbaAlpha, 0, 0, 0.0, None)
        .expect("transparent background");
    let mut b = Packet::new();
    b.insert(background);
    let inputs = [b, packet.clone()];
    for op in MergeOp::ALL {
        let mut knobs = tanova_nodes::merge::default_knobs();
        knobs.insert("operation", KnobValue::Text(op.as_str().into()));
        assert_finite("Merge2", &context, knobs, &inputs);
    }
    for bbox in ["B", "union", "intersection", "A"] {
        for mix in [0.0, 0.5, 1.0] {
            for invert_mask in [false, true] {
                let mut knobs = tanova_nodes::copy::default_knobs();
                knobs.insert("from0", KnobValue::Text("red".into()));
                knobs.insert("to0", KnobValue::Text("alpha".into()));
                knobs.insert("bbox", KnobValue::Text(bbox.into()));
                knobs.insert("mix", KnobValue::Float(mix));
                knobs.insert("invert_mask", KnobValue::Bool(invert_mask));
                assert_finite("Copy", &context, knobs, &inputs);
            }
        }
    }
    for operation in [
        "luminance",
        "saturation",
        "red",
        "green",
        "blue",
        "max",
        "min",
    ] {
        let mut knobs = tanova_nodes::keyer::default_knobs();
        knobs.insert("operation", KnobValue::Text(operation.into()));
        assert_finite("Keyer", &context, knobs, std::slice::from_ref(&packet));
    }
    for mode in ["filter", "box", "gaussian"] {
        for size in [-1.5, 1.5] {
            for channels in ["alpha", "rgba"] {
                let mut knobs = tanova_nodes::erode::default_knobs();
                knobs.insert("mode", KnobValue::Text(mode.into()));
                knobs.insert("size", KnobValue::Float(size));
                knobs.insert("channels", KnobValue::Text(channels.into()));
                assert_finite("Erode", &context, knobs, std::slice::from_ref(&packet));
            }
        }
    }
    for channels in ["rgba", "rgb", "alpha"] {
        let mut knobs = tanova_nodes::edge_blur::default_knobs();
        knobs.insert("channels", KnobValue::Text(channels.into()));
        assert_finite("EdgeBlur", &context, knobs, std::slice::from_ref(&packet));
    }
    for filter in ["impulse", "bilinear", "cubic", "mitchell", "lanczos4"] {
        let mut transform = tanova_nodes::transform::default_knobs();
        transform.insert("translate", KnobValue::Color([0.5, 0.0, 0.0, 1.0]));
        transform.insert("filter", KnobValue::Text(filter.into()));
        assert_finite(
            "Transform",
            &context,
            transform,
            std::slice::from_ref(&packet),
        );

        let mut corner = tanova_nodes::corner_pin::default_knobs();
        for (name, [x, y]) in ["to1", "to2", "to3", "to4"].into_iter().zip([
            [0.5, 0.0],
            [3.5, 0.0],
            [3.5, 1.0],
            [0.5, 1.0],
        ]) {
            corner.insert(name, KnobValue::Color([x, y, 0.0, 0.0]));
        }
        corner.insert("filter", KnobValue::Text(filter.into()));
        assert_finite(
            "CornerPin2D",
            &context,
            corner,
            std::slice::from_ref(&packet),
        );
    }
    std::fs::remove_file(lut_path).expect("cleanup");
}

fn assert_finite(kind: &str, context: &EvalContext, knobs: KnobTable, inputs: &[Packet]) {
    let descriptor = find_cartridge(kind).expect("registered cartridge");
    let mut ctx = context.clone();
    ctx.insert(knobs);
    let output = (descriptor.factory)()
        .evaluate(&ctx, inputs)
        .unwrap_or_else(|err| panic!("{kind}: {err}"));
    let raster = output
        .get::<Raster2D>()
        .unwrap_or_else(|| panic!("{kind}: missing raster"));
    assert!(!raster.bbox.is_empty(), "{kind}: empty raster");
    for y in raster.bbox.min_y..raster.bbox.max_y {
        for x in raster.bbox.min_x..raster.bbox.max_x {
            let rgba = raster.sample_rgba(x, y);
            assert!(
                rgba.into_iter().all(f32::is_finite),
                "{kind} at ({x}, {y}): {rgba:?}"
            );
        }
    }
}
