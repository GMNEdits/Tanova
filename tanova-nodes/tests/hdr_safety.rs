use tanova_kernel::{EvalContext, KnobValue, Packet, ProjectFormat, find_cartridge};
use tanova_render::{Channel, Format, Raster2D};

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
        "Mirror",
        "Premult",
        "Reformat",
        "Roto",
        "Saturation",
        "Shuffle",
        "Switch",
        "TimeOffset",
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
            _ => {}
        }
        if matches!(kind, "Grade" | "ColorCorrect" | "Saturation") {
            knobs.insert("unpremult", KnobValue::Bool(true));
        }
        let mut ctx = context.clone();
        ctx.insert(knobs);
        let output = (descriptor.factory)()
            .evaluate(&ctx, std::slice::from_ref(&packet))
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
    std::fs::remove_file(lut_path).expect("cleanup");
}
