//! Makes the virtual camera visible to apps that list cameras through PipeWire.
//!
//! With v4l2loopback `exclusive_caps=1` the device only reports capture support while
//! something writes to it. WirePlumber probes cameras once, usually before the standby
//! writer exists, so it never creates a video source for the virtual camera.

use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::Value;

/// How long to wait for WirePlumber to list cameras (it may still be starting at login).
const SETTLE: Duration = Duration::from_secs(10);

#[derive(Debug, PartialEq, Eq)]
enum Listing {
    /// The virtual camera has a video source.
    Present,
    /// Other V4L2 cameras are listed but the virtual one is not.
    Missing,
    /// No V4L2 video sources at all: PipeWire is not managing cameras (yet).
    Unknown,
}

/// Classify the output of `pw-dump` for the virtual camera at `device`.
fn listing(dump: &str, device: &str) -> Listing {
    let Ok(Value::Array(objects)) = serde_json::from_str(dump) else {
        return Listing::Unknown;
    };
    let mut others = false;
    for object in &objects {
        let props = &object["info"]["props"];
        if props["media.class"] != "Video/Source" {
            continue;
        }
        match props["api.v4l2.path"].as_str() {
            Some(path) if path == device => return Listing::Present,
            Some(_) => others = true,
            None => {}
        }
    }
    if others {
        Listing::Missing
    } else {
        Listing::Unknown
    }
}

fn current_listing(device: &str) -> Listing {
    Command::new("pw-dump")
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .map_or(Listing::Unknown, |out| {
            listing(&String::from_utf8_lossy(&out.stdout), device)
        })
}

/// Call once the standby writer is running. If PipeWire still has no source for
/// `device`, restart WirePlumber a single time so it probes the camera again.
pub fn ensure_listed(device: &str) {
    let deadline = Instant::now() + SETTLE;
    let mut state = Listing::Unknown;
    while Instant::now() < deadline {
        // Give the writer and WirePlumber a moment before judging.
        std::thread::sleep(Duration::from_secs(2));
        state = current_listing(device);
        if state == Listing::Present {
            return;
        }
    }
    if state != Listing::Missing {
        return;
    }
    eprintln!("virtual camera {device} is not listed by PipeWire; restarting WirePlumber");
    let restarted = Command::new("systemctl")
        .args(["--user", "try-restart", "wireplumber.service"])
        .stdin(Stdio::null())
        .status()
        .is_ok_and(|s| s.success());
    if !restarted {
        eprintln!("could not restart WirePlumber; apps may not list the virtual camera");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dump(paths: &[&str]) -> String {
        let nodes: Vec<Value> = paths
            .iter()
            .map(|p| {
                serde_json::json!({"info": {"props": {
                    "media.class": "Video/Source", "api.v4l2.path": p
                }}})
            })
            .collect();
        Value::Array(nodes).to_string()
    }

    #[test]
    fn only_restarts_when_other_cameras_are_listed_but_ours_is_not() {
        let ours = "/dev/video10";
        assert_eq!(
            listing(&dump(&["/dev/video0", ours]), ours),
            Listing::Present
        );
        assert_eq!(listing(&dump(&["/dev/video0"]), ours), Listing::Missing);
        assert_eq!(listing(&dump(&[]), ours), Listing::Unknown);
        assert_eq!(listing("not json", ours), Listing::Unknown);
    }
}
