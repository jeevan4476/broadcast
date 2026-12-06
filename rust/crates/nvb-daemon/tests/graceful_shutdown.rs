#[cfg(unix)]
mod shutdown_tests {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpStream;
    use std::process::{Command, Stdio};
    use std::sync::mpsc;
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

    fn sigterm(pid: u32) {
        let status = Command::new("kill")
            .args(["-TERM", &pid.to_string()])
            .status()
            .expect("run kill");
        assert!(status.success(), "kill -TERM failed");
    }

    fn open_stream(addr: &str, path: &str, token: &str) -> TcpStream {
        let mut stream = TcpStream::connect(addr).expect("connect stream");
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("set read timeout");
        let req = format!(
            "GET {path} HTTP/1.1\r\nHost: {addr}\r\nX-NVB-Token: {token}\r\nConnection: close\r\n\r\n"
        );
        stream.write_all(req.as_bytes()).expect("write request");
        let mut buf = [0u8; 4096];
        let n = stream.read(&mut buf).expect("read first stream bytes");
        assert!(n > 0, "stream {path} sent no bytes");
        let head = String::from_utf8_lossy(&buf[..n]);
        assert!(head.contains("200"), "stream {path} head: {head}");
        stream
    }

    #[test]
    fn sigterm_with_sse_and_mjpeg_open_exits_within_3s_status_0() {
        let bin = env!("CARGO_BIN_EXE_nvb-daemon");
        let unique = format!(
            "nvb_sigterm_it_{}_{}",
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

        let mut daemon = Command::new(bin)
            .args(["--host", "127.0.0.1", "--port", "0", "--daemon-file"])
            .env("XDG_RUNTIME_DIR", &runtime)
            .env("XDG_CONFIG_HOME", &config)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn daemon");
        let pid = daemon.id();

        let stdout = daemon.stdout.take().expect("daemon stdout");
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            let mut line = String::new();
            let _ = reader.read_line(&mut line);
            let _ = tx.send(line);
        });
        let ready = rx
            .recv_timeout(Duration::from_secs(30))
            .expect("daemon READY line");
        let mut parts = ready.split_whitespace();
        let url = parts.nth(1).expect("READY url").to_string();
        let token = parts.next().expect("READY token").to_string();
        let addr = url.strip_prefix("http://").expect("http url").to_string();
        let _sse = open_stream(&addr, "/api/events", &token);
        let _mjpeg = open_stream(&addr, "/api/camera/stream.mjpeg", &token);

        let sent_at = Instant::now();
        sigterm(pid);

        let deadline = sent_at + Duration::from_secs(3);
        let status = loop {
            if let Some(status) = daemon.try_wait().expect("try_wait daemon") {
                break Some(status);
            }
            if Instant::now() >= deadline {
                break None;
            }
            std::thread::sleep(Duration::from_millis(25));
        };
        let elapsed = sent_at.elapsed();
        if status.is_none() {
            let _ = Command::new("kill").args(["-9", &pid.to_string()]).status();
            for _ in 0..20 {
                match daemon.try_wait() {
                    Ok(Some(_)) => break,
                    Ok(None) => std::thread::sleep(Duration::from_millis(100)),
                    Err(_) => break,
                }
            }
            let _ = std::fs::remove_dir_all(&root);
            panic!("daemon still running 3s after SIGTERM with streams open");
        }
        let status = status.expect("daemon status");
        let _ = std::fs::remove_dir_all(&root);

        assert_eq!(status.code(), Some(0), "exit status after SIGTERM");
        assert!(
            elapsed < Duration::from_secs(3),
            "daemon took {elapsed:?} to exit after SIGTERM"
        );
    }
}
