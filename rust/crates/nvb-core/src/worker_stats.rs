//! One-line live statistics the camera worker prints on stderr for the daemon.

/// Live figures reported by the camera worker.
#[derive(Debug, Clone, PartialEq)]
pub struct WorkerStats {
    pub fps: f64,
    pub segmentation: String,
    pub face: String,
}

pub fn format_stats(fps: f64, segmentation: &str, face: &str) -> String {
    format!("NVB_STATS fps={fps:.1} seg={segmentation} face={face}")
}

pub fn parse_stats(line: &str) -> Option<WorkerStats> {
    let rest = line.strip_prefix("NVB_STATS ")?;
    let mut fields = rest.split_whitespace().filter_map(|t| t.split_once('='));
    let mut next = |key: &str| fields.next().filter(|(k, _)| *k == key).map(|(_, v)| v);
    Some(WorkerStats {
        fps: next("fps")?.parse().ok()?,
        segmentation: next("seg")?.to_string(),
        face: next("face")?.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stats_line_roundtrips_and_rejects_other_text() {
        let s = parse_stats(&format_stats(14.96, "rvm_cuda", "ycbcr_skin_tracker")).unwrap();
        assert_eq!((s.fps, s.segmentation.as_str()), (15.0, "rvm_cuda"));
        assert_eq!(s.face, "ycbcr_skin_tracker");
        assert!(parse_stats("Cannot open video device").is_none());
    }
}
