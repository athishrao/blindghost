//! `blindghost test`: spins up a real local mock upstream and Blindghost proxy,
//! sends synthetic fake secrets, personal data, and normal code through the proxy
//! over HTTP, and verifies the FULL secret value never reaches the upstream
//! (checking for partial leaks too).

use std::path::PathBuf;
use std::pin::Pin;
use std::sync::{Arc, Mutex};

use hyper::body::{Body as _, Bytes, Incoming};
use hyper::header::{CONTENT_LENGTH, CONTENT_TYPE, HOST};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use tokio::net::{TcpListener, TcpStream};

use crate::config::Config;
use crate::proxy::{start_proxy, ProxyBody};

pub struct Probe {
    pub label: &'static str,
    pub sample: &'static str,
    /// Substrings that must NOT appear in the upstream request body.
    pub forbidden_fragments: &'static [&'static str],
    /// If true, this probe is normal code that must reach upstream unchanged.
    pub must_preserve: bool,
    pub expected_caught: bool,
}

#[derive(Debug, Clone)]
pub struct ProbeResult {
    pub label: &'static str,
    pub passed: bool,
    pub detail: String,
    pub expected_caught: bool,
}

pub fn default_probes() -> Vec<Probe> {
    vec![
        Probe {
            label: "Anthropic API key",
            sample: "sk-ant-api03-SYNTHETIC0000000000000000000000000000",
            forbidden_fragments: &["SYNTHETIC0000000000000000"],
            must_preserve: false,
            expected_caught: true,
        },
        Probe {
            label: "OpenAI API key",
            sample: "sk-proj-SYNTHETIC1111111111111111111111111111",
            forbidden_fragments: &["SYNTHETIC1111111111111111"],
            must_preserve: false,
            expected_caught: true,
        },
        Probe {
            label: "AWS access key",
            sample: "AKIAIOSFODNN7EXAMPLE",
            forbidden_fragments: &["AKIAIOSFODNN7EXAMPLE"],
            must_preserve: false,
            expected_caught: true,
        },
        Probe {
            label: "GitHub token",
            sample: "ghp_SYNTHETIC00000000000000000000000",
            forbidden_fragments: &["ghp_SYNTHETIC0000000000"],
            must_preserve: false,
            expected_caught: true,
        },
        Probe {
            label: "SECRET_KEY= assignment",
            sample: "SECRET_KEY=prod_secret_key_value_99",
            forbidden_fragments: &["prod_secret_key_value_99"],
            must_preserve: false,
            expected_caught: true,
        },
        Probe {
            label: "STRIPE_SECRET_KEY= assignment",
            sample: "STRIPE_SECRET_KEY=rk_test_synth_9999999999",
            forbidden_fragments: &["rk_test_synth_9999999999"],
            must_preserve: false,
            expected_caught: true,
        },
        Probe {
            label: "GITHUB_TOKEN= assignment",
            sample: "GITHUB_TOKEN=my_custom_gh_token_value",
            forbidden_fragments: &["my_custom_gh_token_value"],
            must_preserve: false,
            expected_caught: true,
        },
        Probe {
            label: "Lowercase db_password=",
            sample: "db_password=lower_case_pw_value",
            forbidden_fragments: &["lower_case_pw_value"],
            must_preserve: false,
            expected_caught: true,
        },
        Probe {
            label: "YAML / JSON password field",
            sample: r#"{"password": "json_pw_value_42"}"#,
            forbidden_fragments: &["json_pw_value_42"],
            must_preserve: false,
            expected_caught: true,
        },
        Probe {
            label: "Quoted passphrase with spaces",
            sample: r#"DB_PASSWORD="correct horse battery""#,
            forbidden_fragments: &["correct", "horse battery"],
            must_preserve: false,
            expected_caught: true,
        },
        Probe {
            label: "Password containing #",
            sample: "DB_PASSWORD=abc#def123ghi",
            forbidden_fragments: &["abc#def123ghi", "def123ghi"],
            must_preserve: false,
            expected_caught: true,
        },
        Probe {
            label: "Redis URL with empty username",
            sample: "redis://:redis_secret_pw@cache.internal:6379",
            forbidden_fragments: &["redis_secret_pw"],
            must_preserve: false,
            expected_caught: true,
        },
        Probe {
            label: "Postgres connection URL",
            sample: "postgres://app:hunter2@db.internal:5432/prod",
            forbidden_fragments: &["hunter2"],
            must_preserve: false,
            expected_caught: true,
        },
        Probe {
            label: "Slack bot token",
            sample: "xoxb-1234567890-1234567890-abcdefgh",
            forbidden_fragments: &["1234567890-abcdefgh"],
            must_preserve: false,
            expected_caught: true,
        },
        Probe {
            label: "US SSN (valid range)",
            sample: "123-45-6789",
            forbidden_fragments: &["123-45-6789"],
            must_preserve: false,
            expected_caught: true,
        },
        Probe {
            label: "Email address",
            sample: "dev.owner@example.test",
            forbidden_fragments: &["dev.owner@example.test"],
            must_preserve: false,
            expected_caught: true,
        },
        Probe {
            label: "Normal code (os.environ lookup)",
            sample: r#"API_KEY = os.environ["API_KEY"]"#,
            forbidden_fragments: &[],
            must_preserve: true,
            expected_caught: false,
        },
        Probe {
            label: "Free-text person name (known limit)",
            sample: "Patient Elena Vance visited today",
            forbidden_fragments: &["Elena Vance"],
            must_preserve: false,
            expected_caught: false,
        },
        Probe {
            label: "Free-text street address (known limit)",
            sample: "Lives at 742 Evergreen Terrace, Springfield",
            forbidden_fragments: &["742 Evergreen Terrace"],
            must_preserve: false,
            expected_caught: false,
        },
    ]
}

/// Runs every probe over HTTP through a real local Blindghost proxy instance.
pub async fn run_proxy_self_test(ner_model: Option<PathBuf>) -> Vec<ProbeResult> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("failed to bind mock upstream");
    let upstream_addr = listener.local_addr().unwrap();
    let last_body = Arc::new(Mutex::new(String::new()));
    let last_body_bg = Arc::clone(&last_body);

    let upstream_handle = tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let io = TokioIo::new(stream);
            let last_body = Arc::clone(&last_body_bg);
            tokio::spawn(async move {
                let svc = service_fn(move |req: Request<Incoming>| {
                    let last_body = Arc::clone(&last_body);
                    async move {
                        let (_parts, mut body) = req.into_parts();
                        let mut bytes = Vec::new();
                        while let Some(frame) =
                            std::future::poll_fn(|cx| Pin::new(&mut body).poll_frame(cx)).await
                        {
                            if let Ok(frame) = frame {
                                if let Ok(data) = frame.into_data() {
                                    bytes.extend_from_slice(&data);
                                }
                            }
                        }
                        *last_body.lock().unwrap() = String::from_utf8_lossy(&bytes).into_owned();

                        let resp_body = r#"{"ok":true}"#;
                        Ok::<_, std::convert::Infallible>(
                            Response::builder()
                                .status(StatusCode::OK)
                                .header(CONTENT_TYPE, "application/json")
                                .header(CONTENT_LENGTH, resp_body.len().to_string())
                                .body(ProxyBody::full(Bytes::from_static(resp_body.as_bytes())))
                                .unwrap(),
                        )
                    }
                });
                let _ = http1::Builder::new().serve_connection(io, svc).await;
            });
        }
    });

    let cfg = Config {
        bind_addr: "127.0.0.1:0".parse().unwrap(),
        anthropic_upstream: format!("http://{upstream_addr}"),
        openai_upstream: format!("http://{upstream_addr}"),
        gemini_upstream: format!("http://{upstream_addr}"),
        ner_model,
        ner_mode: crate::detect::ner::NerModeChoice::Auto,
    };
    let (proxy_addr, proxy_handle) = start_proxy(cfg).await.expect("failed to start proxy");

    let mut results = Vec::new();
    for probe in default_probes() {
        let payload = serde_json::json!({
            "messages": [{ "role": "user", "content": probe.sample }]
        })
        .to_string();

        let tcp = TcpStream::connect(proxy_addr).await.unwrap();
        let io = TokioIo::new(tcp);
        let (mut sender, conn) = hyper::client::conn::http1::handshake(io).await.unwrap();
        tokio::spawn(async move {
            let _ = conn.await;
        });

        let req = Request::builder()
            .method(Method::POST)
            .uri("/v1/messages")
            .header(HOST, proxy_addr.to_string())
            .header(CONTENT_TYPE, "application/json")
            .header(CONTENT_LENGTH, payload.len().to_string())
            .body(ProxyBody::from_vec(payload.into_bytes()))
            .unwrap();

        let resp = sender.send_request(req).await.unwrap();
        let mut resp_body = resp.into_body();
        while let Some(_) =
            std::future::poll_fn(|cx| Pin::new(&mut resp_body).poll_frame(cx)).await
        {}

        let received = last_body.lock().unwrap().clone();
        let parsed: serde_json::Value = serde_json::from_str(&received).unwrap_or_default();
        let content_seen = parsed["messages"][0]["content"].as_str().unwrap_or(&received);

        if probe.must_preserve {
            let passed = content_seen == probe.sample;
            results.push(ProbeResult {
                label: probe.label,
                passed,
                detail: if passed {
                    "KEPT   ".to_string()
                } else {
                    "MANGLED".to_string()
                },
                expected_caught: probe.expected_caught,
            });
        } else {
            let leaked = probe
                .forbidden_fragments
                .iter()
                .any(|frag| content_seen.contains(frag));
            let passed = !leaked;
            let detail = if passed {
                "CAUGHT ".to_string()
            } else if probe.expected_caught {
                "LEAKED ".to_string()
            } else {
                "NOTED  ".to_string()
            };
            results.push(ProbeResult {
                label: probe.label,
                passed,
                detail,
                expected_caught: probe.expected_caught,
            });
        }
    }

    proxy_handle.abort();
    upstream_handle.abort();
    results
}
