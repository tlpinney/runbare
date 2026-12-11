//! Generic `<tool_call>` parser & OpenAI JSON/SSE normalizer for `bared`.
//!
//! When a `/v1/chat/completions` request includes `tools`, any shim that emits
//! raw `<tool_call>...</tool_call>` blocks in `content` (either JSON format
//! `{"name": ..., "arguments": ...}` or XML format
//! `<function=name><parameter=k>v</parameter></function>`) is automatically
//! upgraded into standard OpenAI `tool_calls` with `finish_reason: "tool_calls"`.
//! Shims that already return structured `tool_calls` pass through untouched.

use bytes::Bytes;
use futures_util::Stream;
use serde_json::{Value, json};
use std::pin::Pin;
use std::task::{Context, Poll};
use uuid::Uuid;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments_json: String,
}

/// Parse all `<tool_call>...</tool_call>` blocks from `raw`.
/// Returns `(cleaned_visible_text, parsed_calls)`.
pub fn parse_tool_calls(raw: &str) -> (String, Vec<ParsedToolCall>) {
    if !raw.contains("<tool_call>") {
        return (raw.to_string(), Vec::new());
    }
    let mut calls = Vec::new();
    let mut clean = String::with_capacity(raw.len());
    let mut rest = raw;

    while let Some(open_idx) = rest.find("<tool_call>") {
        clean.push_str(&rest[..open_idx]);
        let after_open = &rest[open_idx + "<tool_call>".len()..];
        let (body, next_rest) = if let Some(close_idx) = after_open.find("</tool_call>") {
            (
                after_open[..close_idx].trim(),
                &after_open[close_idx + "</tool_call>".len()..],
            )
        } else {
            (after_open.trim(), "")
        };
        rest = next_rest;

        let call_id = format!("call_{}", &Uuid::new_v4().simple().to_string()[..8]);

        // Format 1: JSON {"name": "...", "arguments": {...}}
        if body.starts_with('{')
            && let Ok(v) = serde_json::from_str::<Value>(body)
            && let Some(name) = v.get("name").and_then(|n| n.as_str())
        {
            let arguments_json = match v.get("arguments") {
                Some(Value::String(s)) => s.clone(),
                Some(other) => serde_json::to_string(other).unwrap_or_else(|_| "{}".to_string()),
                None => "{}".to_string(),
            };
            calls.push(ParsedToolCall {
                id: call_id,
                name: name.to_string(),
                arguments_json,
            });
            continue;
        }

        // Format 2: XML <function=name><parameter=k>v</parameter></function>
        if let Some(f_start) = body.find("<function=") {
            let after_f = &body[f_start + "<function=".len()..];
            if let Some(f_close) = after_f.find('>') {
                let name = after_f[..f_close].trim();
                let mut args = serde_json::Map::new();
                let mut p_rest = &after_f[f_close + 1..];
                while let Some(p_start) = p_rest.find("<parameter=") {
                    let after_p = &p_rest[p_start + "<parameter=".len()..];
                    let Some(p_close) = after_p.find('>') else {
                        break;
                    };
                    let p_name = after_p[..p_close].trim();
                    let after_val = &after_p[p_close + 1..];
                    let (p_val, next_p) = if let Some(p_end) = after_val.find("</parameter>") {
                        (
                            after_val[..p_end].trim(),
                            &after_val[p_end + "</parameter>".len()..],
                        )
                    } else {
                        (after_val.trim(), "")
                    };
                    args.insert(p_name.to_string(), Value::String(p_val.to_string()));
                    p_rest = next_p;
                }
                let arguments_json =
                    serde_json::to_string(&Value::Object(args)).unwrap_or_else(|_| "{}".to_string());
                calls.push(ParsedToolCall {
                    id: call_id,
                    name: name.to_string(),
                    arguments_json,
                });
            }
        }
    }
    clean.push_str(rest);
    (clean.trim().to_string(), calls)
}

/// Rewrite a non-streaming OpenAI chat completion JSON body if it contains
/// raw `<tool_call>` blocks and no structured `tool_calls` yet.
pub fn rewrite_json_response(body: &[u8]) -> Option<Vec<u8>> {
    let mut val: Value = serde_json::from_slice(body).ok()?;
    let choice = val.get_mut("choices")?.as_array_mut()?.first_mut()?;
    let msg = choice.get_mut("message")?;
    if msg
        .get("tool_calls")
        .and_then(|v| v.as_array())
        .is_some_and(|a| !a.is_empty())
    {
        return None;
    }
    let content = msg.get("content")?.as_str()?;
    if !content.contains("<tool_call>") {
        return None;
    }
    let (clean, calls) = parse_tool_calls(content);
    if calls.is_empty() {
        return None;
    }
    let tc_json: Vec<Value> = calls
        .into_iter()
        .map(|tc| {
            json!({
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": tc.arguments_json,
                }
            })
        })
        .collect();
    msg["content"] = if clean.is_empty() {
        Value::Null
    } else {
        Value::String(clean)
    };
    msg["tool_calls"] = Value::Array(tc_json);
    choice["finish_reason"] = json!("tool_calls");
    serde_json::to_vec(&val).ok()
}

/// Streaming SSE filter that intercepts `<tool_call>...</tool_call>` emitted
/// in `choices[0].delta.content` and converts them into OpenAI `delta.tool_calls`
/// chunks with `finish_reason: "tool_calls"`.
pub struct ToolCallSseStream<S> {
    inner: S,
    line_buf: String,
    out_queue: Vec<Bytes>,
    passthrough: bool,
    in_tool_call: bool,
    pending_content: String,
    captured_tool_text: String,
    last_id: String,
    last_model: String,
    last_created: i64,
    emitted_calls: bool,
}

impl<S> ToolCallSseStream<S> {
    pub fn new(inner: S) -> Self {
        Self {
            inner,
            line_buf: String::new(),
            out_queue: Vec::new(),
            passthrough: false,
            in_tool_call: false,
            pending_content: String::new(),
            captured_tool_text: String::new(),
            last_id: String::new(),
            last_model: String::new(),
            last_created: 0,
            emitted_calls: false,
        }
    }

    fn emit_content_chunk(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        let chunk = json!({
            "id": self.last_id,
            "object": "chat.completion.chunk",
            "created": self.last_created,
            "model": self.last_model,
            "choices": [{
                "index": 0,
                "delta": { "content": text },
                "finish_reason": Value::Null,
            }]
        });
        self.out_queue
            .push(Bytes::from(format!("data: {chunk}\n\n")));
    }

    fn flush_tool_calls(&mut self) -> bool {
        if self.emitted_calls {
            return false;
        }
        if !self.in_tool_call {
            if !self.pending_content.is_empty() {
                let tail = std::mem::take(&mut self.pending_content);
                self.emit_content_chunk(&tail);
            }
            return false;
        }
        self.emitted_calls = true;
        let (_clean, calls) = parse_tool_calls(&self.captured_tool_text);
        if calls.is_empty() {
            let raw = std::mem::take(&mut self.captured_tool_text);
            self.emit_content_chunk(&raw);
            return false;
        }
        let tc_arr: Vec<Value> = calls
            .into_iter()
            .enumerate()
            .map(|(idx, tc)| {
                json!({
                    "index": idx,
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": tc.arguments_json,
                    }
                })
            })
            .collect();
        let chunk = json!({
            "id": self.last_id,
            "object": "chat.completion.chunk",
            "created": self.last_created,
            "model": self.last_model,
            "choices": [{
                "index": 0,
                "delta": { "tool_calls": tc_arr },
                "finish_reason": Value::Null,
            }]
        });
        self.out_queue
            .push(Bytes::from(format!("data: {chunk}\n\n")));
        true
    }

    fn process_event(&mut self, event: &str) {
        if self.passthrough {
            self.out_queue.push(Bytes::from(format!("{event}\n\n")));
            return;
        }
        let trimmed = event.trim();
        let Some(data) = trimmed.strip_prefix("data:") else {
            self.out_queue.push(Bytes::from(format!("{event}\n\n")));
            return;
        };
        let data = data.trim();
        if data == "[DONE]" {
            let _ = self.flush_tool_calls();
            self.out_queue.push(Bytes::from("data: [DONE]\n\n"));
            return;
        }
        let Ok(mut val) = serde_json::from_str::<Value>(data) else {
            self.out_queue.push(Bytes::from(format!("{event}\n\n")));
            return;
        };

        if let Some(id) = val.get("id").and_then(|v| v.as_str()) {
            self.last_id = id.to_string();
        }
        if let Some(m) = val.get("model").and_then(|v| v.as_str()) {
            self.last_model = m.to_string();
        }
        if let Some(c) = val.get("created").and_then(|v| v.as_i64()) {
            self.last_created = c;
        }

        let Some(choice) = val
            .get("choices")
            .and_then(|v| v.as_array())
            .and_then(|a| a.first())
        else {
            self.out_queue.push(Bytes::from(format!("{event}\n\n")));
            return;
        };

        // If upstream shim already emits native delta.tool_calls, switch to pure pass-through.
        if choice
            .get("delta")
            .and_then(|d| d.get("tool_calls"))
            .is_some()
        {
            if !self.pending_content.is_empty() {
                let tail = std::mem::take(&mut self.pending_content);
                self.emit_content_chunk(&tail);
            }
            self.passthrough = true;
            self.out_queue.push(Bytes::from(format!("{event}\n\n")));
            return;
        }

        if let Some(delta_txt) = choice
            .get("delta")
            .and_then(|d| d.get("content"))
            .and_then(|c| c.as_str())
        {
            if self.in_tool_call {
                self.captured_tool_text.push_str(delta_txt);
            } else {
                self.pending_content.push_str(delta_txt);
                if let Some(idx) = self.pending_content.find("<tool_call>") {
                    let before = self.pending_content[..idx].to_string();
                    let rest = self.pending_content[idx..].to_string();
                    self.pending_content.clear();
                    self.in_tool_call = true;
                    self.captured_tool_text.push_str(&rest);
                    self.emit_content_chunk(&before);
                } else if self.pending_content.len() > 12 {
                    // Keep last 11 bytes buffered in case "<tool_call>" splits across chunks.
                    let mut cut = self.pending_content.len() - 11;
                    while !self.pending_content.is_char_boundary(cut) {
                        cut -= 1;
                    }
                    let emit = self.pending_content[..cut].to_string();
                    self.pending_content = self.pending_content[cut..].to_string();
                    self.emit_content_chunk(&emit);
                }
            }
            return;
        }

        if choice
            .get("finish_reason")
            .and_then(|f| f.as_str())
            .is_some()
        {
            let had_calls = self.flush_tool_calls();
            if had_calls
                && let Some(c0) = val
                    .get_mut("choices")
                    .and_then(|v| v.as_array_mut())
                    .and_then(|a| a.first_mut())
            {
                c0["finish_reason"] = json!("tool_calls");
            }
            self.out_queue.push(Bytes::from(format!("data: {val}\n\n")));
            return;
        }

        self.out_queue.push(Bytes::from(format!("{event}\n\n")));
    }

    fn feed_bytes(&mut self, chunk: &[u8]) {
        self.line_buf.push_str(&String::from_utf8_lossy(chunk));
        while let Some(sep) = self.line_buf.find("\n\n") {
            let ev = self.line_buf[..sep].to_string();
            self.line_buf = self.line_buf[sep + 2..].to_string();
            self.process_event(&ev);
        }
    }
}

impl<S> Stream for ToolCallSseStream<S>
where
    S: Stream<Item = Result<Bytes, std::io::Error>> + Unpin,
{
    type Item = Result<Bytes, std::io::Error>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        loop {
            if !this.out_queue.is_empty() {
                return Poll::Ready(Some(Ok(this.out_queue.remove(0))));
            }
            match Pin::new(&mut this.inner).poll_next(cx) {
                Poll::Ready(Some(Ok(bytes))) => {
                    this.feed_bytes(&bytes);
                }
                Poll::Ready(Some(Err(e))) => return Poll::Ready(Some(Err(e))),
                Poll::Ready(None) => {
                    if !this.line_buf.trim().is_empty() {
                        let rem = std::mem::take(&mut this.line_buf);
                        this.process_event(&rem);
                        if !this.out_queue.is_empty() {
                            return Poll::Ready(Some(Ok(this.out_queue.remove(0))));
                        }
                    }
                    return Poll::Ready(None);
                }
                Poll::Pending => return Poll::Pending,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_json_tool_call() {
        let raw = "Thinking...\n<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"ls -la\"}}\n</tool_call>";
        let (clean, calls) = parse_tool_calls(raw);
        assert_eq!(clean, "Thinking...");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "bash");
        assert_eq!(calls[0].arguments_json, "{\"command\":\"ls -la\"}");
    }

    #[test]
    fn parses_xml_tool_call() {
        let raw = "<tool_call>\n<function=agent_browser_open>\n<parameter=url>\nhttps://example.com\n</parameter>\n</function>\n</tool_call>";
        let (clean, calls) = parse_tool_calls(raw);
        assert!(clean.is_empty());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "agent_browser_open");
        assert_eq!(calls[0].arguments_json, "{\"url\":\"https://example.com\"}");
    }

    #[test]
    fn rewrites_non_streaming_json() {
        let input = json!({
            "id": "chatcmpl-1",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "<tool_call>{\"name\":\"bash\",\"arguments\":{\"command\":\"echo hi\"}}</tool_call>"
                },
                "finish_reason": "stop"
            }]
        });
        let out = rewrite_json_response(&serde_json::to_vec(&input).unwrap()).unwrap();
        let v: Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(v["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "bash");
    }
}
