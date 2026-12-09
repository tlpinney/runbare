use anyhow::Result;
use bare_spec::{LogsResponse, StatsResponse, VmInstance, VmStatus};
use clap::Args;
use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use futures_util::StreamExt;
use hyper::Method;
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, BorderType, Borders, Cell, Gauge, Paragraph, Row, Sparkline, Table, TableState, Wrap,
};
use ratatui::{Frame, Terminal};
use serde_json::{Value, json};
use std::io;
use std::path::Path;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

use crate::{human_bytes, uds_empty, uds_json};

#[derive(Debug, Args)]
pub struct TopArgs {
    /// Refresh interval in milliseconds
    #[arg(long, default_value_t = 400)]
    pub interval_ms: u64,

    /// Print a single snapshot to stdout and exit (non-interactive)
    #[arg(long)]
    pub once: bool,

    /// Open directly with focus in the chat input bar
    #[arg(long)]
    pub chat: bool,

    /// Model reference or alias to chat with (defaults to running VM or first local model)
    #[arg(long)]
    pub model: Option<String>,

    /// Initial reasoning effort for chat: off, low, medium, high
    #[arg(long, default_value = "low")]
    pub thinking: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Focus {
    Dashboard,
    Chat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BottomPane {
    Chat,
    Logs,
    Hidden,
}

#[derive(Debug, Clone)]
struct ChatTurnStats {
    ttft_ms: f64,
    decode_tok_s: f64,
    completion_tokens: u64,
    cached_tokens: u64,
}

#[derive(Debug, Clone)]
struct ChatMessage {
    role: String, // "user" | "assistant" | "error"
    thinking: String,
    content: String,
    stats: Option<ChatTurnStats>,
}

enum ChatEvent {
    ThinkingDelta(String),
    ContentDelta(String),
    Done(ChatTurnStats),
    Error(String),
}

const THINKING_LEVELS: [&str; 4] = ["off", "low", "medium", "high"];

struct App {
    stats: Option<StatsResponse>,
    scheduler: Option<Value>,
    gpu: Option<Value>,
    error: Option<String>,
    table_state: TableState,
    bottom_pane: BottomPane,
    focus: Focus,
    selected_logs: String,
    status_msg: Option<(String, Instant)>,

    // Chat state
    available_models: Vec<String>,
    selected_model: String,
    thinking_idx: usize,
    messages: Vec<ChatMessage>,
    input: String,
    chat_scroll: u16,
    auto_scroll: bool,
    streaming: bool,
    stream_started: Option<Instant>,
    stream_rx: Option<mpsc::UnboundedReceiver<ChatEvent>>,
    stream_task: Option<JoinHandle<()>>,
    http: reqwest::Client,
}

impl App {
    fn new(args: &TopArgs) -> Self {
        let mut table_state = TableState::default();
        table_state.select(Some(0));
        let thinking_idx = THINKING_LEVELS
            .iter()
            .position(|l| l.eq_ignore_ascii_case(args.thinking.trim()))
            .unwrap_or(1);
        Self {
            stats: None,
            scheduler: None,
            gpu: None,
            error: None,
            table_state,
            bottom_pane: BottomPane::Chat,
            focus: if args.chat { Focus::Chat } else { Focus::Dashboard },
            selected_logs: String::new(),
            status_msg: None,
            available_models: Vec::new(),
            selected_model: args.model.clone().unwrap_or_default(),
            thinking_idx,
            messages: Vec::new(),
            input: String::new(),
            chat_scroll: 0,
            auto_scroll: true,
            streaming: false,
            stream_started: None,
            stream_rx: None,
            stream_task: None,
            http: reqwest::Client::new(),
        }
    }

    fn thinking_level(&self) -> &'static str {
        THINKING_LEVELS[self.thinking_idx % THINKING_LEVELS.len()]
    }

    fn cycle_thinking(&mut self) {
        self.thinking_idx = (self.thinking_idx + 1) % THINKING_LEVELS.len();
        self.set_status(format!("thinking: {}", self.thinking_level()));
    }

    fn cycle_model(&mut self) {
        if self.available_models.is_empty() {
            self.set_status("no models discovered yet");
            return;
        }
        let next_idx = self
            .available_models
            .iter()
            .position(|m| m == &self.selected_model)
            .map(|i| (i + 1) % self.available_models.len())
            .unwrap_or(0);
        self.selected_model = self.available_models[next_idx].clone();
        self.set_status(format!("model: {}", short_model(&self.selected_model)));
    }

    fn openai_base_url(&self) -> String {
        if let Some(listen) = self
            .stats
            .as_ref()
            .and_then(|s| s.openai_listen.as_deref())
        {
            if listen.starts_with("http://") || listen.starts_with("https://") {
                return listen.trim_end_matches('/').to_string();
            }
            return format!("http://{}", listen.trim_end_matches('/'));
        }
        "http://127.0.0.1:8080".to_string()
    }

    fn vm_count(&self) -> usize {
        self.stats.as_ref().map(|s| s.vms.len()).unwrap_or(0)
    }

    fn selected_vm_id(&self) -> Option<String> {
        let idx = self.table_state.selected()?;
        self.stats
            .as_ref()?
            .vms
            .get(idx)
            .map(|v| v.vm.id.clone())
    }

    fn clamp_selection(&mut self) {
        let count = self.vm_count();
        if count == 0 {
            self.table_state.select(None);
        } else {
            let cur = self.table_state.selected().unwrap_or(0);
            self.table_state.select(Some(cur.min(count - 1)));
        }
    }

    fn move_selection(&mut self, delta: isize) {
        let count = self.vm_count();
        if count == 0 {
            self.table_state.select(None);
            return;
        }
        let cur = self.table_state.selected().unwrap_or(0) as isize;
        let next = (cur + delta).rem_euclid(count as isize) as usize;
        self.table_state.select(Some(next));
    }

    fn set_status(&mut self, msg: impl Into<String>) {
        self.status_msg = Some((msg.into(), Instant::now()));
    }

    fn cancel_stream(&mut self) {
        if let Some(handle) = self.stream_task.take() {
            handle.abort();
        }
        self.stream_rx = None;
        self.streaming = false;
        self.stream_started = None;
        self.set_status("stream cancelled");
    }

    fn clear_chat(&mut self) {
        if self.streaming {
            self.cancel_stream();
        }
        self.messages.clear();
        self.chat_scroll = 0;
        self.auto_scroll = true;
        self.set_status("chat cleared");
    }

    fn send_chat_prompt(&mut self) {
        let prompt = self.input.trim().to_string();
        if prompt.is_empty() || self.streaming {
            return;
        }
        if self.selected_model.is_empty() {
            self.set_status("no model available (import or pull a model first)");
            return;
        }

        self.input.clear();
        self.messages.push(ChatMessage {
            role: "user".to_string(),
            thinking: String::new(),
            content: prompt,
            stats: None,
        });

        let api_messages: Vec<Value> = self
            .messages
            .iter()
            .filter(|m| m.role == "user" || m.role == "assistant")
            .map(|m| json!({ "role": m.role, "content": m.content }))
            .collect();

        // Placeholder assistant turn for live streaming
        self.messages.push(ChatMessage {
            role: "assistant".to_string(),
            thinking: String::new(),
            content: String::new(),
            stats: None,
        });
        self.auto_scroll = true;
        self.streaming = true;
        self.stream_started = Some(Instant::now());

        let (tx, rx) = mpsc::unbounded_channel();
        self.stream_rx = Some(rx);

        let client = self.http.clone();
        let endpoint = format!("{}/v1/chat/completions", self.openai_base_url());
        let model = self.selected_model.clone();
        let thinking = self.thinking_level().to_string();

        let handle = tokio::spawn(async move {
            run_chat_stream(client, endpoint, model, thinking, api_messages, tx).await;
        });
        self.stream_task = Some(handle);
    }

    fn poll_chat_events(&mut self) {
        let mut finished = false;
        if let Some(rx) = &mut self.stream_rx {
            while let Ok(ev) = rx.try_recv() {
                match ev {
                    ChatEvent::ThinkingDelta(delta) => {
                        if let Some(last) = self.messages.last_mut() {
                            last.thinking.push_str(&delta);
                        }
                        self.auto_scroll = true;
                    }
                    ChatEvent::ContentDelta(delta) => {
                        if let Some(last) = self.messages.last_mut() {
                            last.content.push_str(&delta);
                        }
                        self.auto_scroll = true;
                    }
                    ChatEvent::Done(st) => {
                        if let Some(last) = self.messages.last_mut() {
                            last.stats = Some(st);
                        }
                        finished = true;
                    }
                    ChatEvent::Error(err) => {
                        if let Some(last) = self.messages.last_mut() {
                            if last.role == "assistant"
                                && last.content.is_empty()
                                && last.thinking.is_empty()
                            {
                                last.role = "error".to_string();
                                last.content = err;
                            } else {
                                self.messages.push(ChatMessage {
                                    role: "error".to_string(),
                                    thinking: String::new(),
                                    content: err,
                                    stats: None,
                                });
                            }
                        }
                        finished = true;
                    }
                }
            }
        }
        if finished {
            self.streaming = false;
            self.stream_started = None;
            self.stream_rx = None;
            self.stream_task = None;
        }
    }
}

async fn run_chat_stream(
    client: reqwest::Client,
    endpoint: String,
    model: String,
    thinking: String,
    messages: Vec<Value>,
    tx: mpsc::UnboundedSender<ChatEvent>,
) {
    let t0 = Instant::now();
    let mut body = json!({
        "model": model,
        "messages": messages,
        "stream": true,
        "max_tokens": 2048,
    });
    if thinking == "off" {
        body["reasoning_effort"] = json!("none");
        body["chat_template_kwargs"] = json!({ "enable_thinking": false });
    } else {
        body["reasoning_effort"] = json!(thinking);
        body["chat_template_kwargs"] = json!({ "enable_thinking": true, "reasoning_effort": thinking });
    }

    let resp = match client.post(&endpoint).json(&body).send().await {
        Ok(r) => r,
        Err(e) => {
            let _ = tx.send(ChatEvent::Error(format!("request failed: {e}")));
            return;
        }
    };

    if !resp.status().is_success() {
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        let _ = tx.send(ChatEvent::Error(format!(
            "HTTP {status}: {}",
            text.trim()
        )));
        return;
    }

    let mut first_tok: Option<Instant> = None;
    let mut streamed_chunks: u64 = 0;
    let mut completion_tokens: Option<u64> = None;
    let mut cached_tokens: u64 = 0;
    let mut reported_dec_tps: Option<f64> = None;

    let mut stream = resp.bytes_stream();
    let mut buf = String::new();

    'outer: while let Some(item) = stream.next().await {
        let bytes = match item {
            Ok(b) => b,
            Err(e) => {
                let _ = tx.send(ChatEvent::Error(format!("stream error: {e}")));
                return;
            }
        };
        buf.push_str(&String::from_utf8_lossy(&bytes));

        while let Some(nl) = buf.find('\n') {
            let line = buf[..nl].trim_end_matches('\r').to_string();
            buf.drain(..=nl);

            let Some(data) = line.strip_prefix("data:").map(str::trim_start) else {
                continue;
            };
            if data.is_empty() {
                continue;
            }
            if data == "[DONE]" {
                break 'outer;
            }

            if let Ok(v) = serde_json::from_str::<Value>(data) {
                if let Some(u) = v.get("usage") {
                    if let Some(ct) = u.get("completion_tokens").and_then(|x| x.as_u64()) {
                        completion_tokens = Some(ct);
                    }
                    if let Some(c) = u
                        .get("prompt_tokens_details")
                        .and_then(|d| d.get("cached_tokens"))
                        .and_then(|x| x.as_u64())
                    {
                        cached_tokens = c;
                    }
                }
                if let Some(tps) = v
                    .get("timings")
                    .and_then(|t| t.get("decode_tok_s"))
                    .and_then(|x| x.as_f64())
                {
                    reported_dec_tps = Some(tps);
                }
                if let Some(delta) = v
                    .get("choices")
                    .and_then(|c| c.get(0))
                    .and_then(|c0| c0.get("delta"))
                {
                    if let Some(rc) = delta.get("reasoning_content").and_then(|s| s.as_str()) {
                        if !rc.is_empty() {
                            if first_tok.is_none() {
                                first_tok = Some(Instant::now());
                            }
                            streamed_chunks += 1;
                            let _ = tx.send(ChatEvent::ThinkingDelta(rc.to_string()));
                        }
                    }
                    if let Some(c) = delta.get("content").and_then(|s| s.as_str()) {
                        if !c.is_empty() {
                            if first_tok.is_none() {
                                first_tok = Some(Instant::now());
                            }
                            streamed_chunks += 1;
                            let _ = tx.send(ChatEvent::ContentDelta(c.to_string()));
                        }
                    }
                }
            }
        }
    }

    let ttft_ms = first_tok
        .map(|t| t.duration_since(t0).as_secs_f64() * 1000.0)
        .unwrap_or(0.0);
    let toks = completion_tokens.unwrap_or(streamed_chunks);
    let decode_tok_s = reported_dec_tps.unwrap_or_else(|| {
        let dec_sec = first_tok
            .map(|t| t.elapsed().as_secs_f64())
            .unwrap_or(0.0);
        if dec_sec > 0.01 && toks > 1 {
            (toks - 1) as f64 / dec_sec
        } else {
            0.0
        }
    });

    let _ = tx.send(ChatEvent::Done(ChatTurnStats {
        ttft_ms,
        decode_tok_s,
        completion_tokens: toks,
        cached_tokens,
    }));
}

pub async fn run(args: TopArgs, sock: &Path) -> Result<()> {
    if args.once {
        let snap: StatsResponse = uds_json(sock, Method::GET, "/v1/stats", None::<&()>).await?;
        print_once(&snap);
        return Ok(());
    }

    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;
    terminal.clear()?;

    let res = run_loop(
        &mut terminal,
        sock,
        &args,
        Duration::from_millis(args.interval_ms.max(100)),
    )
    .await;

    disable_raw_mode().ok();
    execute!(terminal.backend_mut(), LeaveAlternateScreen).ok();
    terminal.show_cursor().ok();
    res
}

async fn run_loop(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    sock: &Path,
    args: &TopArgs,
    interval: Duration,
) -> Result<()> {
    let mut app = App::new(args);
    let mut last_refresh = Instant::now() - interval;
    let mut models_fetched = false;

    loop {
        app.poll_chat_events();

        if last_refresh.elapsed() >= interval {
            refresh(sock, &mut app).await;
            if !models_fetched || app.available_models.is_empty() {
                refresh_models(&mut app).await;
                models_fetched = true;
            }
            last_refresh = Instant::now();
        }

        terminal.draw(|f| draw(f, &mut app))?;

        let timeout = if app.streaming {
            Duration::from_millis(25)
        } else {
            interval
                .checked_sub(last_refresh.elapsed())
                .unwrap_or(Duration::from_millis(20))
                .min(Duration::from_millis(50))
        };

        if event::poll(timeout)? {
            if let Event::Key(key) = event::read()? {
                if key.kind != KeyEventKind::Press {
                    continue;
                }

                // Global Ctrl+C quit
                if key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL) {
                    app.cancel_stream();
                    break;
                }

                // Global Tab toggles focus between Dashboard and Chat
                if key.code == KeyCode::Tab {
                    if app.bottom_pane != BottomPane::Chat {
                        app.bottom_pane = BottomPane::Chat;
                        app.focus = Focus::Chat;
                    } else {
                        app.focus = match app.focus {
                            Focus::Dashboard => Focus::Chat,
                            Focus::Chat => Focus::Dashboard,
                        };
                    }
                    continue;
                }

                match app.focus {
                    Focus::Chat => match key.code {
                        KeyCode::Esc => {
                            if app.streaming {
                                app.cancel_stream();
                            } else {
                                app.focus = Focus::Dashboard;
                            }
                        }
                        KeyCode::Enter => {
                            app.send_chat_prompt();
                        }
                        KeyCode::Backspace => {
                            app.input.pop();
                        }
                        KeyCode::Char('l') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                            app.clear_chat();
                        }
                        KeyCode::Char('m') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                            app.cycle_model();
                        }
                        KeyCode::Char('t') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                            app.cycle_thinking();
                        }
                        KeyCode::PageUp => {
                            app.auto_scroll = false;
                            app.chat_scroll = app.chat_scroll.saturating_sub(5);
                        }
                        KeyCode::PageDown => {
                            app.chat_scroll = app.chat_scroll.saturating_add(5);
                        }
                        KeyCode::Up if app.input.is_empty() => {
                            app.auto_scroll = false;
                            app.chat_scroll = app.chat_scroll.saturating_sub(2);
                        }
                        KeyCode::Down if app.input.is_empty() => {
                            app.chat_scroll = app.chat_scroll.saturating_add(2);
                        }
                        KeyCode::Char(ch)
                            if !key.modifiers.contains(KeyModifiers::CONTROL)
                                && !key.modifiers.contains(KeyModifiers::ALT) =>
                        {
                            app.input.push(ch);
                        }
                        _ => {}
                    },
                    Focus::Dashboard => match key.code {
                        KeyCode::Char('q') | KeyCode::Esc => {
                            app.cancel_stream();
                            break;
                        }
                        KeyCode::Enter | KeyCode::Char('i') => {
                            app.bottom_pane = BottomPane::Chat;
                            app.focus = Focus::Chat;
                        }
                        KeyCode::Char('c') => {
                            app.bottom_pane = if app.bottom_pane == BottomPane::Chat {
                                BottomPane::Hidden
                            } else {
                                BottomPane::Chat
                            };
                        }
                        KeyCode::Char('l') => {
                            app.bottom_pane = if app.bottom_pane == BottomPane::Logs {
                                BottomPane::Hidden
                            } else {
                                BottomPane::Logs
                            };
                            if app.bottom_pane == BottomPane::Logs {
                                refresh_logs(sock, &mut app).await;
                            }
                        }
                        KeyCode::Char('m') => {
                            app.cycle_model();
                        }
                        KeyCode::Char('t') => {
                            app.cycle_thinking();
                        }
                        KeyCode::Up | KeyCode::Char('k') => {
                            app.move_selection(-1);
                            if app.bottom_pane == BottomPane::Logs {
                                refresh_logs(sock, &mut app).await;
                            }
                        }
                        KeyCode::Down | KeyCode::Char('j') => {
                            app.move_selection(1);
                            if app.bottom_pane == BottomPane::Logs {
                                refresh_logs(sock, &mut app).await;
                            }
                        }
                        KeyCode::Char('r') => {
                            refresh(sock, &mut app).await;
                            refresh_models(&mut app).await;
                            last_refresh = Instant::now();
                            app.set_status("refreshed");
                        }
                        KeyCode::Char('s') => {
                            if let Some(id) = app.selected_vm_id() {
                                match uds_json::<(), VmInstance>(
                                    sock,
                                    Method::POST,
                                    &format!("/v1/vms/{id}/stop"),
                                    None,
                                )
                                .await
                                {
                                    Ok(_) => app.set_status(format!("stopped {id}")),
                                    Err(e) => app.set_status(format!("stop failed: {e}")),
                                }
                                refresh(sock, &mut app).await;
                                last_refresh = Instant::now();
                            }
                        }
                        KeyCode::Char('x') => {
                            if let Some(id) = app.selected_vm_id() {
                                match uds_empty(sock, Method::DELETE, &format!("/v1/vms/{id}"))
                                    .await
                                {
                                    Ok(_) => app.set_status(format!("removed {id}")),
                                    Err(e) => app.set_status(format!("remove failed: {e}")),
                                }
                                refresh(sock, &mut app).await;
                                last_refresh = Instant::now();
                            }
                        }
                        _ => {}
                    },
                }
            }
        }
    }

    Ok(())
}

async fn refresh(sock: &Path, app: &mut App) {
    match uds_json::<(), StatsResponse>(sock, Method::GET, "/v1/stats", None).await {
        Ok(snap) => {
            if app.selected_model.is_empty() {
                if let Some(running) = snap.vms.iter().find(|v| v.vm.status == VmStatus::Running) {
                    app.selected_model = running.vm.image_ref.clone();
                }
            }
            app.stats = Some(snap);
            app.error = None;
            app.clamp_selection();
            if app.bottom_pane == BottomPane::Logs {
                refresh_logs(sock, app).await;
            }
        }
        Err(e) => {
            app.error = Some(format!("{e:#}"));
        }
    }
    if let Ok(sc) = uds_json::<(), Value>(sock, Method::GET, "/v1/scheduler/status", None).await {
        app.scheduler = Some(sc);
    }
    if let Ok(g) = uds_json::<(), Value>(sock, Method::GET, "/v1/gpu", None).await {
        app.gpu = if g.is_null() { None } else { Some(g) };
    }
}

async fn refresh_models(app: &mut App) {
    let url = format!("{}/v1/models", app.openai_base_url());
    if let Ok(resp) = app.http.get(&url).timeout(Duration::from_secs(2)).send().await {
        if let Ok(v) = resp.json::<Value>().await {
            if let Some(arr) = v.get("data").and_then(|d| d.as_array()) {
                let mut models: Vec<String> = arr
                    .iter()
                    .filter_map(|m| m.get("id").and_then(|x| x.as_str()).map(String::from))
                    .collect();
                models.dedup();
                if !models.is_empty() {
                    if app.selected_model.is_empty() {
                        app.selected_model = models
                            .iter()
                            .find(|m| m.contains("qwen4-35b-a3b:"))
                            .or_else(|| models.iter().find(|m| m.contains("qwen4")))
                            .cloned()
                            .unwrap_or_else(|| models[0].clone());
                    }
                    app.available_models = models;
                }
            }
        }
    }
}

async fn refresh_logs(sock: &Path, app: &mut App) {
    let Some(id) = app.selected_vm_id() else {
        app.selected_logs.clear();
        return;
    };
    if let Ok(resp) =
        uds_json::<(), LogsResponse>(sock, Method::GET, &format!("/v1/vms/{id}/logs"), None).await
    {
        app.selected_logs = resp.logs;
    }
}

fn draw(f: &mut Frame, app: &mut App) {
    let area = f.area();
    let bottom = if area.height < 18 {
        BottomPane::Hidden
    } else {
        app.bottom_pane
    };

    match bottom {
        BottomPane::Chat => {
            let vm_rows = app.vm_count().clamp(1, 4) as u16;
            let vm_height = vm_rows + 3; // border + header + rows
            let chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([
                    Constraint::Length(3),         // header + RAM gauge
                    Constraint::Length(3),         // GPU gauge + scheduler strip
                    Constraint::Length(4),         // live tok/s sparkline
                    Constraint::Length(vm_height), // compact micro-VMs table
                    Constraint::Min(9),            // bottom chat pane (history + input)
                    Constraint::Length(1),         // footer keybindings
                ])
                .split(area);

            draw_header(f, chunks[0], app);
            draw_gpu_and_scheduler(f, chunks[1], app);
            draw_sparkline(f, chunks[2], app);
            draw_vm_table(f, chunks[3], app);
            draw_chat(f, chunks[4], app);
            draw_footer(f, chunks[5], app);
        }
        BottomPane::Logs => {
            let chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([
                    Constraint::Length(3),
                    Constraint::Length(3),
                    Constraint::Length(5),
                    Constraint::Min(7),
                    Constraint::Length(10),
                    Constraint::Length(1),
                ])
                .split(area);

            draw_header(f, chunks[0], app);
            draw_gpu_and_scheduler(f, chunks[1], app);
            draw_sparkline(f, chunks[2], app);
            draw_vm_table(f, chunks[3], app);
            draw_logs(f, chunks[4], app);
            draw_footer(f, chunks[5], app);
        }
        BottomPane::Hidden => {
            let chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([
                    Constraint::Length(3),
                    Constraint::Length(3),
                    Constraint::Length(5),
                    Constraint::Min(7),
                    Constraint::Length(1),
                ])
                .split(area);

            draw_header(f, chunks[0], app);
            draw_gpu_and_scheduler(f, chunks[1], app);
            draw_sparkline(f, chunks[2], app);
            draw_vm_table(f, chunks[3], app);
            draw_footer(f, chunks[4], app);
        }
    }
}

fn draw_gpu_and_scheduler(f: &mut Frame, area: Rect, app: &App) {
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(36), Constraint::Percentage(64)])
        .split(area);

    // Left: GPU Gauge
    let (gpu_ratio, gpu_label, gpu_color) = if let Some(g) = &app.gpu {
        let name = g["name"].as_str().unwrap_or("GPU");
        let util = g["utilization_pct"].as_u64().unwrap_or(0);
        let temp = g["temperature_c"]
            .as_u64()
            .map(|t| format!(" · {t}°C"))
            .unwrap_or_default();
        let vram = match (g["memory_used_mib"].as_u64(), g["memory_total_mib"].as_u64()) {
            (Some(u), Some(t)) => format!(" · {:.1}/{:.1}G", u as f64 / 1024.0, t as f64 / 1024.0),
            _ => String::new(),
        };
        let color = if util >= 90 {
            Color::Yellow
        } else if util > 0 {
            Color::Green
        } else {
            Color::Cyan
        };
        (
            (util as f64 / 100.0).clamp(0.0, 1.0),
            format!("{name} · {util}%{temp}{vram}"),
            color,
        )
    } else {
        (0.0, "No NVIDIA GPU / Unified Metal".to_string(), Color::DarkGray)
    };

    let gpu_gauge = Gauge::default()
        .block(
            Block::default()
                .title(" GPU ")
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(Color::DarkGray)),
        )
        .gauge_style(Style::default().fg(gpu_color).bg(Color::Black))
        .ratio(gpu_ratio)
        .label(gpu_label);
    f.render_widget(gpu_gauge, cols[0]);

    // Right: Scheduler Mode, Lease, Users, Batch Workers
    let sched_line = if let Some(sc) = &app.scheduler {
        let mode = sc["active_mode"].as_str().unwrap_or("idle");
        let mode_color = match mode {
            "benchmark" => Color::Yellow,
            "streaming" => Color::Cyan,
            "batch" => Color::Magenta,
            _ => Color::Green,
        };
        let mut spans = vec![
            Span::styled(
                format!(" {} ", mode.to_ascii_uppercase()),
                Style::default()
                    .fg(Color::Black)
                    .bg(mode_color)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!(
                    " · s:{} b:{} · idle {}s",
                    sc["streaming_inflight"].as_u64().unwrap_or(0),
                    sc["batch_inflight"].as_u64().unwrap_or(0),
                    sc["streaming_idle_secs"].as_u64().unwrap_or(0),
                ),
                Style::default().fg(Color::Gray),
            ),
        ];

        if let Some(l) = sc.get("benchmark_lease").and_then(|v| v.as_object()) {
            let owner = l.get("owner").and_then(|v| v.as_str()).unwrap_or("-");
            let reason = l.get("reason").and_then(|v| v.as_str()).unwrap_or("-");
            let rem = l.get("remaining_secs").and_then(|v| v.as_u64()).unwrap_or(0);
            spans.push(Span::styled(
                format!(" · LEASE {owner} ({reason}, {rem}s)"),
                Style::default()
                    .fg(Color::Yellow)
                    .add_modifier(Modifier::BOLD),
            ));
        }

        if let Some(users) = sc.get("active_users").and_then(|v| v.as_array())
            && !users.is_empty()
        {
            let list: Vec<String> = users
                .iter()
                .map(|u| u["user"].as_str().unwrap_or("-").to_string())
                .collect();
            spans.push(Span::styled(
                format!(" · users: {}", list.join(",")),
                Style::default().fg(Color::Cyan),
            ));
        }

        if let Some(workers) = sc.get("batch_workers").and_then(|v| v.as_array())
            && !workers.is_empty()
        {
            let list: Vec<String> = workers
                .iter()
                .map(|w| {
                    format!(
                        "{}[{}]",
                        w["worker_id"].as_str().unwrap_or("batch"),
                        w["state"].as_str().unwrap_or("-")
                    )
                })
                .collect();
            spans.push(Span::styled(
                format!(" · workers: {}", list.join(",")),
                Style::default().fg(Color::Magenta),
            ));
        }

        Line::from(spans)
    } else {
        Line::from(Span::styled(
            "scheduler status unavailable",
            Style::default().fg(Color::DarkGray),
        ))
    };

    let sched_box = Paragraph::new(sched_line).block(
        Block::default()
            .title(" Scheduler ")
            .borders(Borders::ALL)
            .border_type(BorderType::Rounded)
            .border_style(Style::default().fg(Color::DarkGray)),
    );
    f.render_widget(sched_box, cols[1]);
}

fn draw_header(f: &mut Frame, area: Rect, app: &App) {
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage(42),
            Constraint::Percentage(28),
            Constraint::Percentage(30),
        ])
        .split(area);

    let (title_line, mem_ratio, mem_label, proxy_line) = if let Some(s) = &app.stats {
        let mut title_spans = vec![
            Span::styled(
                format!(" runbare v{} ", s.version),
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled("· ", Style::default().fg(Color::DarkGray)),
            Span::styled(s.platform.to_string(), Style::default().fg(Color::White)),
            Span::styled(
                format!(" · up {}", fmt_uptime(s.uptime_secs)),
                Style::default().fg(Color::Gray),
            ),
        ];
        if let Some(ttl) = s.idle_timeout_secs {
            title_spans.push(Span::styled(
                format!(" · sleep {}", fmt_uptime(ttl)),
                Style::default().fg(Color::DarkGray),
            ));
        }
        let title = Line::from(title_spans);

        let ratio = if s.host.total_mem_bytes > 0 {
            (s.host.used_mem_bytes as f64 / s.host.total_mem_bytes as f64).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let mlabel = if s.host.total_mem_bytes > 0 {
            format!(
                "{} / {} ({:.0}%) · load {:.2}",
                human_bytes(s.host.used_mem_bytes),
                human_bytes(s.host.total_mem_bytes),
                ratio * 100.0,
                s.host.load_avg_1m
            )
        } else {
            format!("{} CPUs · load {:.2}", s.host.cpu_count, s.host.load_avg_1m)
        };

        let proxy = Line::from(vec![
            Span::styled("proxy ", Style::default().fg(Color::Gray)),
            Span::styled(
                s.openai_listen.as_deref().unwrap_or("off"),
                Style::default().fg(Color::Cyan),
            ),
            Span::styled(" · active ", Style::default().fg(Color::Gray)),
            Span::styled(
                s.active_streams.to_string(),
                Style::default()
                    .fg(if s.active_streams > 0 {
                        Color::Green
                    } else {
                        Color::White
                    })
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!(" · {} reqs · {} tok", s.total_requests, fmt_count(s.total_tokens)),
                Style::default().fg(Color::Gray),
            ),
        ]);

        (title, ratio, mlabel, proxy)
    } else {
        let msg = app
            .error
            .as_deref()
            .unwrap_or("connecting to bared...");
        (
            Line::from(Span::styled(
                format!(" runbare · {msg}"),
                Style::default().fg(Color::Yellow),
            )),
            0.0,
            "waiting for daemon...".to_string(),
            Line::from(Span::styled("offline", Style::default().fg(Color::Red))),
        )
    };

    let left = Paragraph::new(title_line).block(
        Block::default()
            .title(" Daemon ")
            .borders(Borders::ALL)
            .border_type(BorderType::Rounded)
            .border_style(Style::default().fg(Color::DarkGray)),
    );
    f.render_widget(left, cols[0]);

    let gauge_color = if mem_ratio > 0.85 {
        Color::Red
    } else if mem_ratio > 0.65 {
        Color::Yellow
    } else {
        Color::Cyan
    };
    let mid = Gauge::default()
        .block(
            Block::default()
                .title(" Host RAM ")
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(Color::DarkGray)),
        )
        .gauge_style(Style::default().fg(gauge_color).bg(Color::Black))
        .ratio(mem_ratio)
        .label(mem_label);
    f.render_widget(mid, cols[1]);

    let right = Paragraph::new(proxy_line).block(
        Block::default()
            .title(" OpenAI Proxy ")
            .borders(Borders::ALL)
            .border_type(BorderType::Rounded)
            .border_style(Style::default().fg(Color::DarkGray)),
    );
    f.render_widget(right, cols[2]);
}

fn draw_sparkline(f: &mut Frame, area: Rect, app: &App) {
    let (data, cur, peak) = if let Some(s) = &app.stats {
        let peak = s.tok_s_history.iter().copied().max().unwrap_or(0);
        (&s.tok_s_history[..], s.aggregate_tok_s, peak)
    } else {
        (&[][..], 0.0, 0)
    };

    let width = area.width.saturating_sub(2) as usize;
    let slice = if data.len() > width {
        &data[data.len() - width..]
    } else {
        data
    };

    let title = format!(" Throughput · {cur:.1} tok/s (60s peak: {peak} tok/s) ");
    let spark = Sparkline::default()
        .block(
            Block::default()
                .title(title)
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(Color::DarkGray)),
        )
        .data(slice)
        .style(Style::default().fg(if cur > 0.1 { Color::Green } else { Color::Cyan }));
    f.render_widget(spark, area);
}

fn draw_vm_table(f: &mut Frame, area: Rect, app: &mut App) {
    let header_cells = [
        "STATE", "ID", "IMAGE", "PID", "UPTIME", "SLEEP", "RSS", "CPU%", "TTFT", "TOK/S", "REQS",
        "TOKENS",
    ]
    .into_iter()
    .map(|h| {
        Cell::from(h).style(
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        )
    });
    let header = Row::new(header_cells).height(1);

    let rows: Vec<Row> = if let Some(s) = &app.stats {
        let idle_limit = s.idle_timeout_secs;
        s.vms
            .iter()
            .map(|v| {
                let (state_txt, state_style) = match v.vm.status {
                    VmStatus::Running if v.active_streams > 0 => (
                        "● STREAM",
                        Style::default()
                            .fg(Color::Green)
                            .add_modifier(Modifier::BOLD),
                    ),
                    VmStatus::Running => ("● WARM", Style::default().fg(Color::Cyan)),
                    VmStatus::Starting => ("◌ BOOT", Style::default().fg(Color::Yellow)),
                    VmStatus::Stopped => ("○ STOP", Style::default().fg(Color::DarkGray)),
                    VmStatus::Failed => ("✕ FAIL", Style::default().fg(Color::Red)),
                };

                let pid = v
                    .vm
                    .pid
                    .map(|p| p.to_string())
                    .unwrap_or_else(|| "-".into());
                let uptime = if v.uptime_secs > 0 {
                    fmt_uptime(v.uptime_secs)
                } else {
                    "-".into()
                };
                let (sleep_txt, sleep_style) =
                    match (v.vm.status, v.active_streams, v.idle_secs, idle_limit) {
                        (VmStatus::Running, active, _, _) if active > 0 => (
                            "active".to_string(),
                            Style::default().fg(Color::Green),
                        ),
                        (VmStatus::Running, 0, Some(idle), Some(limit)) => {
                            let rem = limit.saturating_sub(idle);
                            let st = if rem <= 30 {
                                Style::default().fg(Color::Yellow)
                            } else {
                                Style::default().fg(Color::Gray)
                            };
                            (fmt_uptime(rem), st)
                        }
                        (VmStatus::Running, 0, Some(idle), None) => (
                            format!("off ({})", fmt_uptime(idle)),
                            Style::default().fg(Color::DarkGray),
                        ),
                        _ => ("-".to_string(), Style::default().fg(Color::DarkGray)),
                    };
                let rss = if v.rss_bytes > 0 {
                    human_bytes(v.rss_bytes)
                } else {
                    "-".into()
                };
                let cpu = if v.vm.status == VmStatus::Running {
                    format!("{:.1}%", v.cpu_percent)
                } else {
                    "-".into()
                };
                let ttft = v
                    .last_ttft_ms
                    .map(|ms| format!("{ms:.0}ms"))
                    .unwrap_or_else(|| "-".into());
                let tok_s = if v.current_tok_s > 0.1 {
                    format!("{:.1}", v.current_tok_s)
                } else if let Some(last) = v.last_tok_s {
                    format!("{last:.1}*")
                } else {
                    "-".into()
                };

                Row::new(vec![
                    Cell::from(state_txt).style(state_style),
                    Cell::from(v.vm.id.clone()),
                    Cell::from(v.vm.image_ref.clone()),
                    Cell::from(pid),
                    Cell::from(uptime),
                    Cell::from(sleep_txt).style(sleep_style),
                    Cell::from(rss),
                    Cell::from(cpu),
                    Cell::from(ttft),
                    Cell::from(tok_s).style(if v.current_tok_s > 0.1 {
                        Style::default()
                            .fg(Color::Green)
                            .add_modifier(Modifier::BOLD)
                    } else {
                        Style::default().fg(Color::Gray)
                    }),
                    Cell::from(v.total_requests.to_string()),
                    Cell::from(fmt_count(v.total_tokens)),
                ])
            })
            .collect()
    } else {
        Vec::new()
    };

    let count = rows.len();
    let widths = [
        Constraint::Length(9),
        Constraint::Length(12),
        Constraint::Min(20),
        Constraint::Length(7),
        Constraint::Length(8),
        Constraint::Length(8),
        Constraint::Length(9),
        Constraint::Length(6),
        Constraint::Length(7),
        Constraint::Length(8),
        Constraint::Length(6),
        Constraint::Length(8),
    ];

    let title = if count == 0 {
        " Micro-VMs (0 · press Tab to chat & auto-boot) ".to_string()
    } else {
        format!(" Micro-VMs ({count}) ")
    };

    let border_color = if app.focus == Focus::Dashboard {
        Color::Cyan
    } else {
        Color::DarkGray
    };

    let table = Table::new(rows, widths)
        .header(header)
        .block(
            Block::default()
                .title(title)
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(border_color)),
        )
        .row_highlight_style(
            Style::default()
                .bg(Color::DarkGray)
                .add_modifier(Modifier::BOLD),
        );

    f.render_stateful_widget(table, area, &mut app.table_state);
}

fn draw_chat(f: &mut Frame, area: Rect, app: &mut App) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Min(5),    // chat transcript
            Constraint::Length(3), // prompt input bar
        ])
        .split(area);

    let chat_focused = app.focus == Focus::Chat;
    let border_color = if chat_focused {
        Color::Green
    } else {
        Color::DarkGray
    };

    let model_label = if app.selected_model.is_empty() {
        "none".to_string()
    } else {
        short_model(&app.selected_model)
    };
    let status_tag = if app.streaming {
        let elapsed = app
            .stream_started
            .map(|t| t.elapsed().as_secs_f64())
            .unwrap_or(0.0);
        format!("● streaming ({elapsed:.1}s)")
    } else {
        "ready".to_string()
    };
    let title = format!(
        " Chat · {} · think:{} · {} ",
        model_label,
        app.thinking_level(),
        status_tag
    );

    let mut lines: Vec<Line> = Vec::new();
    if app.messages.is_empty() {
        lines.push(Line::from(Span::styled(
            "Press Tab or Enter to type a message. First prompt auto-boots the selected micro-VM.",
            Style::default().fg(Color::DarkGray),
        )));
    } else {
        for msg in &app.messages {
            match msg.role.as_str() {
                "user" => {
                    lines.push(Line::from(vec![
                        Span::styled(
                            "you: ",
                            Style::default()
                                .fg(Color::Cyan)
                                .add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(msg.content.clone(), Style::default().fg(Color::White)),
                    ]));
                }
                "assistant" => {
                    if !msg.thinking.is_empty() {
                        lines.push(Line::from(Span::styled(
                            "  [thinking]",
                            Style::default()
                                .fg(Color::DarkGray)
                                .add_modifier(Modifier::ITALIC),
                        )));
                        for tl in msg.thinking.lines() {
                            lines.push(Line::from(Span::styled(
                                format!("  {tl}"),
                                Style::default()
                                    .fg(Color::DarkGray)
                                    .add_modifier(Modifier::ITALIC),
                            )));
                        }
                    }
                    if !msg.content.is_empty() {
                        let mut first = true;
                        for cl in msg.content.lines() {
                            if first {
                                lines.push(Line::from(vec![
                                    Span::styled(
                                        "bare: ",
                                        Style::default()
                                            .fg(Color::Green)
                                            .add_modifier(Modifier::BOLD),
                                    ),
                                    Span::styled(cl.to_string(), Style::default().fg(Color::White)),
                                ]));
                                first = false;
                            } else {
                                lines.push(Line::from(Span::styled(
                                    format!("      {cl}"),
                                    Style::default().fg(Color::White),
                                )));
                            }
                        }
                    } else if msg.thinking.is_empty() {
                        lines.push(Line::from(vec![
                            Span::styled(
                                "bare: ",
                                Style::default()
                                    .fg(Color::Green)
                                    .add_modifier(Modifier::BOLD),
                            ),
                            Span::styled("...", Style::default().fg(Color::DarkGray)),
                        ]));
                    }
                    if let Some(st) = &msg.stats {
                        let mut meta = format!(
                            "      TTFT {:.0}ms · {:.1} tok/s · {} tok",
                            st.ttft_ms, st.decode_tok_s, st.completion_tokens
                        );
                        if st.cached_tokens > 0 {
                            meta.push_str(&format!(" · cached {}", st.cached_tokens));
                        }
                        lines.push(Line::from(Span::styled(
                            meta,
                            Style::default().fg(Color::DarkGray),
                        )));
                    }
                    lines.push(Line::from(""));
                }
                _ => {
                    lines.push(Line::from(vec![
                        Span::styled(
                            "err: ",
                            Style::default()
                                .fg(Color::Red)
                                .add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(msg.content.clone(), Style::default().fg(Color::Red)),
                    ]));
                }
            }
        }
    }

    // Approximate wrapped line count to pin auto-scroll cleanly to the bottom
    let inner_w = chunks[0].width.saturating_sub(2).max(1) as usize;
    let inner_h = chunks[0].height.saturating_sub(2) as usize;
    let total_rows: usize = lines
        .iter()
        .map(|l| {
            let w = l.width();
            if w == 0 { 1 } else { w.div_ceil(inner_w) }
        })
        .sum();
    let max_scroll = total_rows.saturating_sub(inner_h) as u16;
    if app.auto_scroll {
        app.chat_scroll = max_scroll;
    } else if app.chat_scroll > max_scroll {
        app.chat_scroll = max_scroll;
    }

    let history = Paragraph::new(lines)
        .wrap(Wrap { trim: false })
        .scroll((app.chat_scroll, 0))
        .block(
            Block::default()
                .title(title)
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(border_color)),
        );
    f.render_widget(history, chunks[0]);

    let prompt_title = if chat_focused {
        if app.streaming {
            " Prompt (Esc to cancel stream) "
        } else {
            " Prompt (Enter to send · Tab for dashboard) "
        }
    } else {
        " Prompt (Tab or Enter to focus) "
    };

    let input_line = Line::from(vec![
        Span::styled(
            "> ",
            Style::default()
                .fg(if chat_focused {
                    Color::Green
                } else {
                    Color::DarkGray
                })
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(app.input.clone(), Style::default().fg(Color::White)),
    ]);

    let input_widget = Paragraph::new(input_line).block(
        Block::default()
            .title(prompt_title)
            .borders(Borders::ALL)
            .border_type(BorderType::Rounded)
            .border_style(Style::default().fg(border_color)),
    );
    f.render_widget(input_widget, chunks[1]);

    if chat_focused && !app.streaming {
        let cursor_x = chunks[1]
            .x
            .saturating_add(3)
            .saturating_add(app.input.chars().count() as u16)
            .min(chunks[1].x + chunks[1].width.saturating_sub(2));
        let cursor_y = chunks[1].y + 1;
        f.set_cursor_position((cursor_x, cursor_y));
    }
}

fn draw_logs(f: &mut Frame, area: Rect, app: &App) {
    let title = match app.selected_vm_id() {
        Some(id) => format!(" Logs ({id}) "),
        None => " Logs ".to_string(),
    };
    let max_lines = area.height.saturating_sub(2) as usize;
    let lines: Vec<&str> = app.selected_logs.lines().collect();
    let tail = if lines.len() > max_lines {
        lines[lines.len() - max_lines..].join("\n")
    } else {
        lines.join("\n")
    };

    let p = Paragraph::new(tail)
        .style(Style::default().fg(Color::Gray))
        .wrap(Wrap { trim: false })
        .block(
            Block::default()
                .title(title)
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(Color::DarkGray)),
        );
    f.render_widget(p, area);
}

fn draw_footer(f: &mut Frame, area: Rect, app: &App) {
    let mut spans = match app.focus {
        Focus::Chat => vec![
            Span::styled(" Enter", Style::default().fg(Color::Green).add_modifier(Modifier::BOLD)),
            Span::raw(" send  "),
            Span::styled("Tab", Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
            Span::raw(" dashboard  "),
            Span::styled("Ctrl+M", Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
            Span::raw(" model  "),
            Span::styled("Ctrl+T", Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
            Span::raw(" think  "),
            Span::styled("Ctrl+L", Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
            Span::raw(" clear  "),
            Span::styled("PgUp/Dn", Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
            Span::raw(" scroll  "),
            Span::styled("Esc", Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD)),
            Span::raw(if app.streaming { " cancel" } else { " unfocus" }),
        ],
        Focus::Dashboard => vec![
            Span::styled(" Tab", Style::default().fg(Color::Green).add_modifier(Modifier::BOLD)),
            Span::raw(" chat  "),
            Span::styled("↑/↓", Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
            Span::raw(" select  "),
            Span::styled("m", Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
            Span::raw(" model  "),
            Span::styled("t", Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
            Span::raw(" think  "),
            Span::styled("c/l", Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
            Span::raw(" chat/logs  "),
            Span::styled("s", Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD)),
            Span::raw(" stop  "),
            Span::styled("x", Style::default().fg(Color::Red).add_modifier(Modifier::BOLD)),
            Span::raw(" rm  "),
            Span::styled("q", Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
            Span::raw(" quit"),
        ],
    };

    if let Some((msg, ts)) = &app.status_msg {
        if ts.elapsed() < Duration::from_secs(4) {
            spans.push(Span::styled("   |   ", Style::default().fg(Color::DarkGray)));
            spans.push(Span::styled(msg.as_str(), Style::default().fg(Color::Green)));
        }
    }

    f.render_widget(Paragraph::new(Line::from(spans)), area);
}

fn short_model(raw: &str) -> String {
    let trimmed = raw
        .strip_prefix("local/")
        .or_else(|| raw.strip_prefix("hf://tlpinney/runbare-"))
        .unwrap_or(raw);
    trimmed.split(':').next().unwrap_or(trimmed).to_string()
}

fn print_once(s: &StatsResponse) {
    println!(
        "runbare v{} · {} · up {} · RAM {}/{} · load {:.2} · proxy {} · active {} · {:.1} tok/s",
        s.version,
        s.platform,
        fmt_uptime(s.uptime_secs),
        human_bytes(s.host.used_mem_bytes),
        human_bytes(s.host.total_mem_bytes),
        s.host.load_avg_1m,
        s.openai_listen.as_deref().unwrap_or("off"),
        s.active_streams,
        s.aggregate_tok_s,
    );
    println!(
        "{:<9} {:<12} {:<34} {:<7} {:<8} {:<8} {:<9} {:<6} {:<7} {:<8} {:<5} {}",
        "STATE", "ID", "IMAGE", "PID", "UPTIME", "SLEEP", "RSS", "CPU%", "TTFT", "TOK/S", "REQS",
        "TOKENS"
    );
    for v in &s.vms {
        let state = match v.vm.status {
            VmStatus::Running if v.active_streams > 0 => "STREAM",
            VmStatus::Running => "WARM",
            VmStatus::Starting => "BOOT",
            VmStatus::Stopped => "STOP",
            VmStatus::Failed => "FAIL",
        };
        let pid = v
            .vm
            .pid
            .map(|p| p.to_string())
            .unwrap_or_else(|| "-".into());
        let sleep = match (v.vm.status, v.active_streams, v.idle_secs, s.idle_timeout_secs) {
            (VmStatus::Running, active, _, _) if active > 0 => "active".into(),
            (VmStatus::Running, 0, Some(idle), Some(limit)) => {
                fmt_uptime(limit.saturating_sub(idle))
            }
            _ => "-".into(),
        };
        let rss = if v.rss_bytes > 0 {
            human_bytes(v.rss_bytes)
        } else {
            "-".into()
        };
        let ttft = v
            .last_ttft_ms
            .map(|m| format!("{m:.0}ms"))
            .unwrap_or_else(|| "-".into());
        let tok_s = if v.current_tok_s > 0.1 {
            format!("{:.1}", v.current_tok_s)
        } else if let Some(last) = v.last_tok_s {
            format!("{last:.1}*")
        } else {
            "-".into()
        };
        println!(
            "{:<9} {:<12} {:<34} {:<7} {:<8} {:<8} {:<9} {:<6.1} {:<7} {:<8} {:<5} {}",
            state,
            v.vm.id,
            v.vm.image_ref,
            pid,
            fmt_uptime(v.uptime_secs),
            sleep,
            rss,
            v.cpu_percent,
            ttft,
            tok_s,
            v.total_requests,
            fmt_count(v.total_tokens),
        );
    }
}

fn fmt_uptime(secs: u64) -> String {
    if secs < 60 {
        format!("{secs}s")
    } else if secs < 3600 {
        format!("{}m{}s", secs / 60, secs % 60)
    } else if secs < 86400 {
        format!("{}h{}m", secs / 3600, (secs % 3600) / 60)
    } else {
        format!("{}d{}h", secs / 86400, (secs % 86400) / 3600)
    }
}

fn fmt_count(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}K", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}
