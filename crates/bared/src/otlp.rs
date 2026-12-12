//! Opt-in OpenTelemetry (OTLP/HTTP JSON) trace exporter.
//!
//! Strictly disabled by default (zero outbound network traffic) unless
//! `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` or `OTEL_EXPORTER_OTLP_ENDPOINT` is set.
//! Supports standard `OTEL_SERVICE_NAME` (default `runbare`) and
//! `OTEL_EXPORTER_OTLP_HEADERS` (`k=v,k2=v2`).

use bare_spec::RequestTrace;
use reqwest::Client;
use serde_json::{Value, json};
use std::sync::OnceLock;
use std::time::Duration;
use tracing::debug;

#[derive(Debug, Clone)]
struct OtlpConfig {
    url: String,
    service_name: String,
    headers: Vec<(String, String)>,
}

static OTLP_CLIENT: OnceLock<Option<(OtlpConfig, Client)>> = OnceLock::new();

fn resolve_endpoint(traces_ep: Option<&str>, base_ep: Option<&str>) -> Option<String> {
    if let Some(ep) = traces_ep.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(ep.to_string());
    }
    let base = base_ep.map(str::trim).filter(|s| !s.is_empty())?;
    if base.ends_with("/v1/traces") {
        Some(base.to_string())
    } else {
        Some(format!("{}/v1/traces", base.trim_end_matches('/')))
    }
}

fn parse_headers(raw: &str) -> Vec<(String, String)> {
    raw.split(',')
        .filter_map(|pair| {
            let (k, v) = pair.split_once('=')?;
            let k = k.trim();
            let v = v.trim();
            if k.is_empty() || v.is_empty() {
                None
            } else {
                Some((k.to_string(), v.to_string()))
            }
        })
        .collect()
}

fn config_and_client() -> Option<&'static (OtlpConfig, Client)> {
    OTLP_CLIENT
        .get_or_init(|| {
            let traces_ep = std::env::var("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT").ok();
            let base_ep = std::env::var("OTEL_EXPORTER_OTLP_ENDPOINT").ok();
            let url = resolve_endpoint(traces_ep.as_deref(), base_ep.as_deref())?;
            let service_name = std::env::var("OTEL_SERVICE_NAME")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "runbare".to_string());
            let headers = std::env::var("OTEL_EXPORTER_OTLP_HEADERS")
                .map(|s| parse_headers(&s))
                .unwrap_or_default();
            let client = Client::builder()
                .timeout(Duration::from_secs(5))
                .build()
                .ok()?;
            Some((
                OtlpConfig {
                    url,
                    service_name,
                    headers,
                },
                client,
            ))
        })
        .as_ref()
}

fn attr_str(k: &str, v: &str) -> Value {
    json!({ "key": k, "value": { "stringValue": v } })
}

fn attr_int(k: &str, v: i64) -> Value {
    json!({ "key": k, "value": { "intValue": v.to_string() } })
}

fn attr_f64(k: &str, v: f64) -> Value {
    json!({ "key": k, "value": { "doubleValue": v } })
}

fn build_otlp_payload(trace: &RequestTrace, service_name: &str) -> Value {
    let trace_id = uuid::Uuid::new_v4().simple().to_string(); // 32 hex chars
    let root_span_id = uuid::Uuid::new_v4().simple().to_string()[..16].to_string();

    let start_ns: u64 = (trace.timestamp.timestamp_nanos_opt().unwrap_or(0).max(0)) as u64;
    let total_ns: u64 = (trace.total_ms.max(0.0) * 1_000_000.0) as u64;
    let end_ns = start_ns.saturating_add(total_ns);

    let mut root_attrs = vec![
        attr_str("gen_ai.system", "runbare"),
        attr_str("gen_ai.request.model", &trace.model),
        attr_str("runbare.vm_id", &trace.vm_id),
        attr_int("http.response.status_code", trace.status as i64),
        attr_int("gen_ai.usage.output_tokens", trace.completion_tokens as i64),
        attr_f64("runbare.cold_boot_ms", trace.cold_boot_ms),
    ];
    if let Some(pt) = trace.prompt_tokens {
        root_attrs.push(attr_int("gen_ai.usage.input_tokens", pt as i64));
    }
    if let Some(ct) = trace.cached_tokens {
        root_attrs.push(attr_int("runbare.cached_tokens", ct as i64));
    }
    if let Some(ttft) = trace.ttft_ms {
        root_attrs.push(attr_f64("runbare.ttft_ms", ttft));
    }
    if let Some(tps) = trace.decode_tok_s {
        root_attrs.push(attr_f64("runbare.decode_tok_s", tps));
    }

    let status_code = if trace.status >= 400 { 2 } else { 1 }; // 2=ERROR, 1=OK
    let mut spans = vec![json!({
        "traceId": trace_id,
        "spanId": root_span_id,
        "name": "inference.request",
        "kind": 2, // SPAN_KIND_SERVER
        "startTimeUnixNano": start_ns.to_string(),
        "endTimeUnixNano": end_ns.to_string(),
        "attributes": root_attrs,
        "status": { "code": status_code }
    })];

    let mut cursor = start_ns;
    let phases: [(&str, Option<f64>); 4] = [
        ("cold_boot", (trace.cold_boot_ms > 0.0).then_some(trace.cold_boot_ms)),
        ("tokenize", trace.tokenize_ms),
        ("prefill", trace.prefill_ms),
        ("decode", trace.decode_ms),
    ];
    for (name, dur_opt) in phases {
        if let Some(dur_ms) = dur_opt
            && dur_ms > 0.0
        {
            let dur_ns = (dur_ms * 1_000_000.0) as u64;
            let span_end = cursor.saturating_add(dur_ns);
            let child_id = uuid::Uuid::new_v4().simple().to_string()[..16].to_string();
            spans.push(json!({
                "traceId": trace_id,
                "spanId": child_id,
                "parentSpanId": root_span_id,
                "name": format!("runbare.{name}"),
                "kind": 1, // SPAN_KIND_INTERNAL
                "startTimeUnixNano": cursor.to_string(),
                "endTimeUnixNano": span_end.to_string(),
                "attributes": [attr_str("gen_ai.request.model", &trace.model)],
            }));
            cursor = span_end;
        }
    }

    json!({
        "resourceSpans": [{
            "resource": {
                "attributes": [
                    attr_str("service.name", service_name),
                    attr_str("service.version", env!("CARGO_PKG_VERSION")),
                ]
            },
            "scopeSpans": [{
                "scope": {
                    "name": "runbare.bared",
                    "version": env!("CARGO_PKG_VERSION"),
                },
                "spans": spans
            }]
        }]
    })
}

/// Non-blocking export of a completed `RequestTrace` via OTLP/HTTP JSON.
/// No-op when `OTEL_EXPORTER_OTLP_ENDPOINT` / `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` is unset.
pub fn export_trace(trace: &RequestTrace) {
    let Some((cfg, client)) = config_and_client() else {
        return;
    };
    let payload = build_otlp_payload(trace, &cfg.service_name);
    let url = cfg.url.clone();
    let headers = cfg.headers.clone();
    let client = client.clone();

    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        handle.spawn(async move {
            let mut req = client.post(&url).json(&payload);
            for (k, v) in headers {
                req = req.header(k, v);
            }
            if let Err(e) = req.send().await {
                debug!(url = %url, error = %e, "OTLP trace export failed");
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;

    #[test]
    fn resolves_otlp_endpoints_and_headers() {
        assert_eq!(
            resolve_endpoint(None, Some("http://127.0.0.1:4318")),
            Some("http://127.0.0.1:4318/v1/traces".into())
        );
        assert_eq!(
            resolve_endpoint(None, Some("http://127.0.0.1:4318/v1/traces")),
            Some("http://127.0.0.1:4318/v1/traces".into())
        );
        assert_eq!(
            resolve_endpoint(Some("https://otlp.example/custom"), Some("http://ignored")),
            Some("https://otlp.example/custom".into())
        );
        assert_eq!(resolve_endpoint(None, None), None);
        assert_eq!(
            parse_headers("Authorization=Bearer tok, X-Team = core "),
            vec![
                ("Authorization".into(), "Bearer tok".into()),
                ("X-Team".into(), "core".into())
            ]
        );
    }

    #[test]
    fn builds_valid_otlp_resource_spans() {
        let trace = RequestTrace {
            id: 7,
            timestamp: Utc::now(),
            model: "qwen3-4b".into(),
            vm_id: "vm-abc".into(),
            status: 200,
            cold_boot_ms: 87.0,
            tokenize_ms: Some(1.2),
            prefill_ms: Some(45.0),
            prefill_tok_s: Some(374.0),
            ttft_ms: Some(133.2),
            decode_ms: Some(1200.0),
            decode_tok_s: Some(82.3),
            total_ms: 1333.2,
            prompt_tokens: Some(64),
            completion_tokens: 100,
            cached_tokens: Some(16),
            think_tokens: None,
            content_tokens: None,
            majflt: None,
        };
        let payload = build_otlp_payload(&trace, "runbare");
        let spans = payload["resourceSpans"][0]["scopeSpans"][0]["spans"]
            .as_array()
            .unwrap();
        // 1 parent + 4 phase child spans (cold_boot, tokenize, prefill, decode)
        assert_eq!(spans.len(), 5);
        assert_eq!(spans[0]["name"], "inference.request");
        assert_eq!(spans[0]["traceId"].as_str().unwrap().len(), 32);
        assert_eq!(spans[0]["spanId"].as_str().unwrap().len(), 16);
        assert_eq!(spans[1]["name"], "runbare.cold_boot");
        assert_eq!(spans[1]["parentSpanId"], spans[0]["spanId"]);
        assert_eq!(spans[4]["name"], "runbare.decode");
    }
}
