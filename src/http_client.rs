//! Minimal zero-dependency HTTP/1.1 client over `std::net::TcpStream`
//! for OpenAI-compatible local/LAN inference servers (SmallTide, vLLM, llama-server, Ollama).

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

#[derive(Debug)]
pub struct HttpResponse {
    pub status: u16,
    pub body: Vec<u8>,
}

fn parse_http_url(url: &str) -> Result<(String, u16, String), String> {
    let rest = url
        .strip_prefix("http://")
        .ok_or_else(|| format!("only http:// URLs are supported (got '{url}')"))?;
    let (host_port, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    let (host, port) = match host_port.rfind(':') {
        Some(idx) => {
            let p: u16 = host_port[idx + 1..]
                .parse()
                .map_err(|_| format!("invalid port in '{url}'"))?;
            (host_port[..idx].to_string(), p)
        }
        None => (host_port.to_string(), 80),
    };
    Ok((host, port, path.to_string()))
}

fn connect_with_timeout(host: &str, port: u16, timeout: Duration) -> Result<TcpStream, String> {
    let addrs: Vec<_> = (host, port)
        .to_socket_addrs()
        .map_err(|e| format!("DNS resolve {host}:{port}: {e}"))?
        .collect();
    if addrs.is_empty() {
        return Err(format!("no addresses resolved for {host}:{port}"));
    }
    let mut last_err = String::new();
    for addr in addrs {
        match TcpStream::connect_timeout(&addr, timeout) {
            Ok(s) => {
                let _ = s.set_read_timeout(Some(timeout));
                let _ = s.set_write_timeout(Some(timeout));
                let _ = s.set_nodelay(true);
                return Ok(s);
            }
            Err(e) => last_err = e.to_string(),
        }
    }
    Err(format!("connect {host}:{port}: {last_err}"))
}

fn read_http_response(stream: TcpStream) -> Result<HttpResponse, String> {
    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader
        .read_line(&mut status_line)
        .map_err(|e| format!("read status line: {e}"))?;
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| format!("malformed HTTP status line: {status_line:?}"))?;

    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;
    loop {
        let mut line = String::new();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("read header: {e}"))?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let vl = v.trim();
            if kl == "content-length" {
                content_length = vl.parse().ok();
            } else if kl == "transfer-encoding" && vl.to_ascii_lowercase().contains("chunked") {
                is_chunked = true;
            }
        }
    }

    let mut body = Vec::new();
    if is_chunked {
        loop {
            let mut sz_line = String::new();
            let n = reader
                .read_line(&mut sz_line)
                .map_err(|e| format!("read chunk size: {e}"))?;
            if n == 0 {
                break;
            }
            let sz_hex = sz_line.trim().split(';').next().unwrap_or("").trim();
            if sz_hex.is_empty() {
                continue;
            }
            let sz = usize::from_str_radix(sz_hex, 16)
                .map_err(|_| format!("invalid chunk size {sz_hex:?}"))?;
            if sz == 0 {
                // Consume trailing CRLF
                let mut trailer = String::new();
                let _ = reader.read_line(&mut trailer);
                break;
            }
            let old = body.len();
            body.resize(old + sz, 0);
            reader
                .read_exact(&mut body[old..])
                .map_err(|e| format!("read chunk payload: {e}"))?;
            // Consume chunk trailing CRLF
            let mut crlf = [0u8; 2];
            let _ = reader.read_exact(&mut crlf);
        }
    } else if let Some(len) = content_length {
        body.resize(len, 0);
        reader
            .read_exact(&mut body)
            .map_err(|e| format!("read body ({len} bytes): {e}"))?;
    } else {
        reader
            .read_to_end(&mut body)
            .map_err(|e| format!("read body to EOF: {e}"))?;
    }

    Ok(HttpResponse { status, body })
}

#[allow(dead_code)]
pub fn http_get(url: &str, api_key: Option<&str>, timeout_secs: u64) -> Result<HttpResponse, String> {
    let (host, port, path) = parse_http_url(url)?;
    let mut stream = connect_with_timeout(&host, port, Duration::from_secs(timeout_secs))?;
    let mut req = format!(
        "GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\n"
    );
    if let Some(key) = api_key.filter(|k| !k.is_empty()) {
        req.push_str(&format!("Authorization: Bearer {key}\r\n"));
    }
    req.push_str("\r\n");
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("write GET request: {e}"))?;
    stream.flush().map_err(|e| format!("flush GET: {e}"))?;
    read_http_response(stream)
}

pub fn http_post_json(
    url: &str,
    json_body: &[u8],
    api_key: Option<&str>,
    timeout_secs: u64,
) -> Result<HttpResponse, String> {
    let (host, port, path) = parse_http_url(url)?;
    let mut stream = connect_with_timeout(&host, port, Duration::from_secs(timeout_secs))?;
    let mut req = format!(
        "POST {path} HTTP/1.1\r\nHost: {host}:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
        json_body.len()
    );
    if let Some(key) = api_key.filter(|k| !k.is_empty()) {
        req.push_str(&format!("Authorization: Bearer {key}\r\n"));
    }
    req.push_str("\r\n");
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("write POST headers: {e}"))?;
    stream
        .write_all(json_body)
        .map_err(|e| format!("write POST body: {e}"))?;
    stream.flush().map_err(|e| format!("flush POST: {e}"))?;
    read_http_response(stream)
}
