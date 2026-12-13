use std::io;

#[cfg(not(test))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::{env, fs, path::PathBuf};

    println!("cargo:rerun-if-changed=../assets/icons/tanova.ico");
    println!("cargo:rerun-if-changed=build.rs");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return Ok(());
    }
    let manifest =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").ok_or("missing CARGO_MANIFEST_DIR")?);
    let output = PathBuf::from(env::var_os("OUT_DIR").ok_or("missing OUT_DIR")?);
    let resource = output.join("tanova-icon.res");
    let ico = fs::read(manifest.join("../assets/icons/tanova.ico"))?;
    fs::write(&resource, build_icon_resource(&ico)?)?;
    if env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg-bin=tanova-app={}", resource.display());
    }
    Ok(())
}

pub fn build_icon_resource(ico: &[u8]) -> io::Result<Vec<u8>> {
    let invalid = |message| io::Error::new(io::ErrorKind::InvalidData, message);
    let Some(&[0, 0, 1, 0, count_lo, count_hi]) = ico.get(..6) else {
        return Err(invalid("invalid ICO header"));
    };
    let count = u16::from_le_bytes([count_lo, count_hi]);
    let directory_end = 6 + usize::from(count) * 16;
    let directory = ico
        .get(6..directory_end)
        .filter(|entries| !entries.is_empty())
        .ok_or_else(|| invalid("empty or truncated ICO directory"))?;

    let mut res = Vec::new();
    write_resource(&mut res, 0, 0, 0, 0, &[])?;
    let mut group = Vec::with_capacity(6 + usize::from(count) * 14);
    group.extend_from_slice(&ico[..6]);

    for (id, entry) in (1..=count).zip(directory.chunks_exact(16)) {
        let &[_, _, _, 0, _, _, _, _, a, b, c, d, e, f, g, h] = entry else {
            return Err(invalid("invalid ICO directory entry"));
        };
        let len = u32::from_le_bytes([a, b, c, d]) as usize;
        let start = u32::from_le_bytes([e, f, g, h]) as usize;
        let end = start
            .checked_add(len)
            .ok_or_else(|| invalid("ICO image range overflows"))?;
        let image = ico
            .get(start..end)
            .filter(|image| start >= directory_end && !image.is_empty())
            .ok_or_else(|| invalid("invalid ICO image range"))?;
        write_resource(&mut res, 3, id, 0x1010, 0x0409, image)?;
        group.extend_from_slice(&entry[..12]);
        group.extend_from_slice(&id.to_le_bytes());
    }

    write_resource(&mut res, 14, 1, 0x1030, 0x0409, &group)?;
    Ok(res)
}

fn write_resource(
    res: &mut Vec<u8>,
    kind: u16,
    id: u16,
    flags: u16,
    lang: u16,
    data: &[u8],
) -> io::Result<()> {
    let size = u32::try_from(data.len())
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
    res.extend_from_slice(&size.to_le_bytes());
    res.extend_from_slice(&32u32.to_le_bytes());
    for value in [0xffff, kind, 0xffff, id, 0, 0, flags, lang] {
        res.extend_from_slice(&value.to_le_bytes());
    }
    res.extend_from_slice(&[0; 8]); // Version and Characteristics.
    res.extend_from_slice(data);
    res.extend_from_slice(&[0; 3][..(4 - data.len() % 4) % 4]);
    Ok(())
}
