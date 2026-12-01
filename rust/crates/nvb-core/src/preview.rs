//! Framed JPEG preview wire format shared by `nvb-camera-worker` (writer) and
//! `nvb-daemon` (reader): `u32` little-endian length, then that many JPEG bytes.

use std::io::{self, Read, Write};

/// Largest accepted frame payload (8 MiB).
pub const MAX_FRAME_BYTES: u32 = 8 * 1024 * 1024;

pub fn write_frame(w: &mut impl Write, jpeg: &[u8]) -> io::Result<()> {
    let len = u32::try_from(jpeg.len())
        .ok()
        .filter(|l| *l <= MAX_FRAME_BYTES)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "preview frame too large"))?;
    w.write_all(&len.to_le_bytes())?;
    w.write_all(jpeg)
}

/// Read one frame. `Ok(None)` on clean EOF at a frame boundary.
pub fn read_frame(r: &mut impl Read) -> io::Result<Option<Vec<u8>>> {
    let mut hdr = [0u8; 4];
    match r.read_exact(&mut hdr) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let len = u32::from_le_bytes(hdr);
    if len > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "preview frame exceeds 8 MiB",
        ));
    }
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf)?;
    Ok(Some(buf))
}
