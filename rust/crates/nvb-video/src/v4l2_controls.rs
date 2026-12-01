//! Native V4L2 control listing / setting (replaces `nv_broadcast/v4l2_ctl.py` control helpers).

use serde::Serialize;
use std::fs::OpenOptions;
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;

// ioctl request numbers (asm-generic/ioctl.h; identical on x86_64 and aarch64).
const VIDIOC_G_CTRL: libc::c_ulong = 0xC008_561B;
const VIDIOC_S_CTRL: libc::c_ulong = 0xC008_561C;
const VIDIOC_QUERYCTRL: libc::c_ulong = 0xC044_5624;

const CTRL_FLAG_NEXT_CTRL: u32 = 0x8000_0000;
const CTRL_FLAG_DISABLED: u32 = 0x0001;
const CTRL_TYPE_BOOLEAN: u32 = 2;
const CTRL_TYPE_CTRL_CLASS: u32 = 6;
/// Upper bound on enumeration (matches Python's 128-iteration cap).
const MAX_CONTROLS: usize = 128;

/// `struct v4l2_queryctrl` (68 bytes).
#[repr(C)]
#[derive(Default, Clone, Copy)]
struct QueryCtrl {
    id: u32,
    ctype: u32,
    name: [u8; 32],
    minimum: i32,
    maximum: i32,
    step: i32,
    default_value: i32,
    flags: u32,
    reserved: [u32; 2],
}

/// `struct v4l2_control` (8 bytes).
#[repr(C)]
#[derive(Default, Clone, Copy)]
struct Ctrl {
    id: u32,
    value: i32,
}

fn open_dev(dev: &str) -> Result<std::fs::File, String> {
    OpenOptions::new()
        .read(true)
        .write(true)
        .custom_flags(libc::O_NONBLOCK)
        .open(dev)
        .map_err(|e| format!("Failed to open {dev}: {e}"))
}

fn ioctl<T>(fd: i32, req: libc::c_ulong, arg: &mut T) -> std::io::Result<()> {
    // SAFETY: `arg` is a valid, exclusively borrowed repr(C) struct whose size matches `req`.
    let r = unsafe { libc::ioctl(fd, req, arg as *mut T) };
    if r < 0 {
        Err(std::io::Error::last_os_error())
    } else {
        Ok(())
    }
}

/// Mirrors the Python `V4L2Control` dataclass field-for-field (JSON compatible).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct V4l2Control {
    pub id: u32,
    pub name: String,
    pub slug: String,
    pub ctrl_type: u32,
    pub minimum: i64,
    pub maximum: i64,
    pub step: i64,
    pub default: i64,
    pub value: i64,
    pub flags: u32,
}

/// Python field names of `V4L2Control` (used by the schema-parity test).
pub const CONTROL_FIELDS: [&str; 10] = [
    "id",
    "name",
    "slug",
    "ctrl_type",
    "minimum",
    "maximum",
    "step",
    "default",
    "value",
    "flags",
];

const FLAG_READ_ONLY: u32 = 0x0004;

/// Friendly aliases -> canonical V4L2 control ids (same table as Python `COMMON_CONTROLS`).
const COMMON_CONTROLS: [(&str, u32); 13] = [
    ("brightness", 0x0098_0900),
    ("contrast", 0x0098_0901),
    ("saturation", 0x0098_0902),
    ("hue", 0x0098_0903),
    ("white_balance_auto", 0x0098_090C),
    ("gamma", 0x0098_0910),
    ("gain", 0x0098_0913),
    ("power_line_frequency", 0x0098_0918),
    ("white_balance_temperature", 0x0098_091A),
    ("sharpness", 0x0098_091B),
    ("backlight_compensation", 0x0098_091C),
    ("auto_exposure", 0x009A_0901),
    ("exposure_time", 0x009A_0902),
];

/// Python `_slugify`: lowercase, runs of non-alphanumerics become one `_`, trimmed.
pub fn normalize_name(name: &str) -> String {
    let mut out = String::new();
    for ch in name.to_lowercase().chars() {
        if ch.is_alphanumeric() {
            out.push(ch);
        } else if !out.is_empty() && !out.ends_with('_') {
            out.push('_');
        }
    }
    out.trim_matches('_').to_string()
}

/// Clamp into `[min, max]` and snap to the nearest `min + k*step` (drivers do the same).
pub fn clamp_to_step(value: i64, min: i64, max: i64, step: i64) -> i64 {
    let v = value.clamp(min, max);
    let step = step.max(1);
    let mut snapped = min + ((v - min + step / 2) / step) * step;
    if snapped > max {
        snapped -= step;
    }
    snapped.clamp(min, max)
}

/// Enumerate user/camera controls via `VIDIOC_QUERYCTRL | NEXT_CTRL`
/// (skips control classes and disabled controls; compound controls are not reported by
/// QUERYCTRL). The `v4l` crate was rejected: its `query_controls` panics on control types it
/// does not know, which real UVC cameras report.
pub fn list_controls(dev: &str) -> Result<Vec<V4l2Control>, String> {
    let file = open_dev(dev)?;
    let fd = file.as_raw_fd();
    let mut out = Vec::new();
    let mut next = CTRL_FLAG_NEXT_CTRL;
    for _ in 0..MAX_CONTROLS {
        let mut q = QueryCtrl {
            id: next,
            ..Default::default()
        };
        if ioctl(fd, VIDIOC_QUERYCTRL, &mut q).is_err() {
            break;
        }
        next = q.id | CTRL_FLAG_NEXT_CTRL;
        if q.ctype == CTRL_TYPE_CTRL_CLASS || q.flags & CTRL_FLAG_DISABLED != 0 {
            continue;
        }
        let end = q.name.iter().position(|&b| b == 0).unwrap_or(q.name.len());
        let name = String::from_utf8_lossy(&q.name[..end]).trim().to_string();
        let mut g = Ctrl { id: q.id, value: 0 };
        let value = match ioctl(fd, VIDIOC_G_CTRL, &mut g) {
            Ok(()) => i64::from(g.value),
            Err(_) => i64::from(q.default_value),
        };
        out.push(V4l2Control {
            id: q.id,
            slug: normalize_name(&name),
            name,
            ctrl_type: q.ctype,
            minimum: i64::from(q.minimum),
            maximum: i64::from(q.maximum),
            step: i64::from(q.step).max(1),
            default: i64::from(q.default_value),
            value,
            flags: q.flags,
        });
    }
    Ok(out)
}

fn parse_id(s: &str) -> Option<u32> {
    if let Some(h) = s.strip_prefix("0x") {
        u32::from_str_radix(h, 16).ok()
    } else {
        s.parse().ok()
    }
}

/// Find a control by numeric id, alias (`brightness`), slug or lowercase name.
pub fn find_control<'a>(controls: &'a [V4l2Control], key: &str) -> Option<&'a V4l2Control> {
    let key = key.trim().to_lowercase();
    let alias = COMMON_CONTROLS
        .iter()
        .find(|(n, _)| *n == key)
        .map(|(_, id)| *id);
    let numeric = parse_id(&key);
    controls.iter().find(|c| {
        alias == Some(c.id)
            || numeric == Some(c.id)
            || c.slug == key
            || c.name.to_lowercase() == key
    })
}

/// Set a control; returns the applied (clamped / step-snapped) value.
pub fn set_control(dev: &str, id_or_name: &str, value: i64) -> Result<i64, String> {
    set_control_named(dev, id_or_name, value).map(|(_, applied)| applied)
}

/// Like [`set_control`] but also returns the control's display name (for UI messages).
pub fn set_control_named(dev: &str, id_or_name: &str, value: i64) -> Result<(String, i64), String> {
    let controls = list_controls(dev)?;
    let target = find_control(&controls, id_or_name)
        .ok_or_else(|| format!("Control '{id_or_name}' not found on {dev}"))?;
    if target.flags & FLAG_READ_ONLY != 0 {
        return Err(format!("Control '{}' is read-only", target.name));
    }
    let applied = clamp_to_step(value, target.minimum, target.maximum, target.step);
    let file = open_dev(dev)?;
    let mut c = Ctrl {
        id: target.id,
        value: applied as i32,
    };
    if target.ctrl_type == CTRL_TYPE_BOOLEAN {
        c.value = i32::from(applied != 0);
    }
    ioctl(file.as_raw_fd(), VIDIOC_S_CTRL, &mut c)
        .map_err(|e| format!("VIDIOC_S_CTRL failed for {}: {e}", target.name))?;
    Ok((target.name.clone(), applied))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctl(id: u32, name: &str, flags: u32) -> V4l2Control {
        V4l2Control {
            id,
            name: name.into(),
            slug: normalize_name(name),
            ctrl_type: 1,
            minimum: 0,
            maximum: 255,
            step: 1,
            default: 128,
            value: 128,
            flags,
        }
    }

    #[test]
    fn control_name_normalises_like_python() {
        assert_eq!(
            normalize_name("White Balance Temperature, Auto"),
            "white_balance_temperature_auto"
        );
        assert_eq!(normalize_name("  --Brightness--  "), "brightness");
        assert_eq!(normalize_name("Exposure (Absolute)"), "exposure_absolute");
    }

    #[test]
    fn clamps_and_snaps_to_step() {
        assert_eq!(clamp_to_step(137, 0, 255, 10), 140);
        assert_eq!(clamp_to_step(-5, 0, 255, 1), 0);
        assert_eq!(clamp_to_step(999, 0, 255, 1), 255);
        assert_eq!(clamp_to_step(255, 0, 255, 10), 250);
        assert_eq!(clamp_to_step(7, 3, 100, 0), 7);
    }

    #[test]
    fn json_keys_match_python_dataclass() {
        let v = serde_json::to_value(ctl(1, "Brightness", 0)).unwrap();
        let mut got: Vec<&str> = v.as_object().unwrap().keys().map(String::as_str).collect();
        got.sort_unstable();
        let mut want = CONTROL_FIELDS.to_vec();
        want.sort_unstable();
        assert_eq!(got, want);
    }

    #[test]
    fn finds_by_alias_slug_name_and_id() {
        let cs = vec![
            ctl(0x0098_0900, "Brightness", 0),
            ctl(0x009A_0902, "Exposure Time, Absolute", 0),
        ];
        assert_eq!(find_control(&cs, "brightness").unwrap().id, 0x0098_0900);
        assert_eq!(
            find_control(&cs, "Exposure Time, Absolute").unwrap().id,
            0x009A_0902
        );
        assert_eq!(
            find_control(&cs, "exposure_time_absolute").unwrap().id,
            0x009A_0902
        );
        assert_eq!(find_control(&cs, "exposure_time").unwrap().id, 0x009A_0902);
        assert_eq!(find_control(&cs, "10094850").unwrap().id, 0x009A_0902);
        assert!(find_control(&cs, "nope").is_none());
    }

    #[test]
    fn field_list_matches_python_source() {
        let py = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../nv_broadcast/v4l2_ctl.py");
        let Ok(src) = std::fs::read_to_string(py) else {
            return; // legacy backend not present in this checkout
        };
        let body = src.split("class V4L2Control:").nth(1).unwrap();
        let body = body.split("def to_dict").next().unwrap();
        let mut fields: Vec<&str> = body
            .lines()
            .filter_map(|l| l.trim().split(':').next().filter(|_| l.contains(':')))
            .collect();
        fields.sort_unstable();
        let mut want = CONTROL_FIELDS.to_vec();
        want.sort_unstable();
        assert_eq!(fields, want);
    }

    #[test]
    fn missing_device_is_error_not_panic() {
        assert!(list_controls("/dev/nvb-does-not-exist").is_err());
        assert!(set_control("/dev/nvb-does-not-exist", "brightness", 1).is_err());
    }

    #[test]
    #[ignore] // needs /dev/video0
    fn lists_real_controls() {
        let cs = list_controls("/dev/video0").unwrap();
        for c in &cs {
            eprintln!("{c:?}");
        }
        assert!(!cs.is_empty());
    }
}
