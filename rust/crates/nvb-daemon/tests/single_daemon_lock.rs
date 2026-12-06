#[cfg(unix)]
mod lock_tests {
    use std::io::{BufRead, BufReader};
    use std::process::{Command, Stdio};
    use std::sync::mpsc;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    #[test]
    fn second_daemon_with_same_runtime_dir_exits_75() {
        let bin = env!("CARGO_BIN_EXE_nvb-daemon");
        let unique = format!(
            "nvb_lock_it_{}_{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let root = std::env::temp_dir().join(unique);
        let runtime = root.join("runtime");
        let config = root.join("config");
        std::fs::create_dir_all(&runtime).unwrap();
        std::fs::create_dir_all(&config).unwrap();

        let make_cmd = |bin: &str| {
            let mut cmd = Command::new(bin);
            cmd.env("XDG_RUNTIME_DIR", &runtime)
                .env("XDG_CONFIG_HOME", &config);
            cmd
        };

        let mut first = make_cmd(bin)
            .args(["--host", "127.0.0.1", "--port", "0", "--daemon-file"])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn first daemon");

        let stdout = first.stdout.take().expect("first daemon stdout");
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            let mut line = String::new();
            let _ = reader.read_line(&mut line);
            let _ = tx.send(line);
        });
        let ready = rx
            .recv_timeout(Duration::from_secs(30))
            .expect("first daemon READY line");
        let url = ready
            .split_whitespace()
            .nth(1)
            .expect("READY url")
            .to_string();
        assert!(ready.starts_with("READY "), "got: {ready}");

        let second = make_cmd(bin)
            .args(["--host", "127.0.0.1", "--port", "0", "--daemon-file"])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn second daemon");
        let output = second.wait_with_output().expect("second daemon output");
        let _ = first.kill();
        let _ = first.wait();
        let _ = std::fs::remove_dir_all(&root);

        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(
            output.status.code(),
            Some(75),
            "second daemon status; stderr: {stderr}"
        );
        assert!(
            stderr.contains("nv-broadcast daemon already running"),
            "stderr: {stderr}"
        );
        assert!(
            stderr.contains(&url),
            "stderr {stderr} should contain {url}"
        );
    }
}
