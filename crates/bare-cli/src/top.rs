use anyhow::Result;
use bare_spec::{LogsResponse, StatsResponse, VmInstance, VmStatus};
use clap::Args;
use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use hyper::Method;
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, BorderType, Borders, Cell, Gauge, Paragraph, Row, Sparkline, Table, TableState, Wrap,
};
use ratatui::{Frame, Terminal};
use std::io;
use std::path::Path;
use std::time::{Duration, Instant};

use crate::{human_bytes, uds_empty, uds_json};

#[derive(Debug, Args)]
pub struct TopArgs {
    /// Refresh interval in milliseconds
    #[arg(long, default_value_t = 400)]
    pub interval_ms: u64,

    /// Print a single snapshot to stdout and exit (non-interactive)
    #[arg(long)]
    pub once: bool,
}

struct App {
    stats: Option<StatsResponse>,
    error: Option<String>,
    table_state: TableState,
    show_logs: bool,
    selected_logs: String,
    status_msg: Option<(String, Instant)>,
}

impl App {
    fn new() -> Self {
        let mut table_state = TableState::default();
        table_state.select(Some(0));
        Self {
            stats: None,
            error: None,
            table_state,
            show_logs: true,
            selected_logs: String::new(),
            status_msg: None,
        }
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

    let res = run_loop(&mut terminal, sock, Duration::from_millis(args.interval_ms.max(100))).await;

    disable_raw_mode().ok();
    execute!(terminal.backend_mut(), LeaveAlternateScreen).ok();
    terminal.show_cursor().ok();
    res
}

async fn run_loop(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    sock: &Path,
    interval: Duration,
) -> Result<()> {
    let mut app = App::new();
    let mut last_refresh = Instant::now() - interval;

    loop {
        if last_refresh.elapsed() >= interval {
            refresh(sock, &mut app).await;
            last_refresh = Instant::now();
        }

        terminal.draw(|f| draw(f, &mut app))?;

        let timeout = interval
            .checked_sub(last_refresh.elapsed())
            .unwrap_or(Duration::from_millis(20))
            .min(Duration::from_millis(50));

        if event::poll(timeout)? {
            if let Event::Key(key) = event::read()? {
                if key.kind != KeyEventKind::Press {
                    continue;
                }
                match key.code {
                    KeyCode::Char('q') | KeyCode::Esc => break,
                    KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => break,
                    KeyCode::Up | KeyCode::Char('k') => {
                        app.move_selection(-1);
                        refresh_logs(sock, &mut app).await;
                    }
                    KeyCode::Down | KeyCode::Char('j') => {
                        app.move_selection(1);
                        refresh_logs(sock, &mut app).await;
                    }
                    KeyCode::Char('l') => {
                        app.show_logs = !app.show_logs;
                        if app.show_logs {
                            refresh_logs(sock, &mut app).await;
                        }
                    }
                    KeyCode::Char('r') => {
                        refresh(sock, &mut app).await;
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
                            match uds_empty(sock, Method::DELETE, &format!("/v1/vms/{id}")).await {
                                Ok(_) => app.set_status(format!("removed {id}")),
                                Err(e) => app.set_status(format!("remove failed: {e}")),
                            }
                            refresh(sock, &mut app).await;
                            last_refresh = Instant::now();
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    Ok(())
}

async fn refresh(sock: &Path, app: &mut App) {
    match uds_json::<(), StatsResponse>(sock, Method::GET, "/v1/stats", None).await {
        Ok(snap) => {
            app.stats = Some(snap);
            app.error = None;
            app.clamp_selection();
            if app.show_logs {
                refresh_logs(sock, app).await;
            }
        }
        Err(e) => {
            app.error = Some(format!("{e:#}"));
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
    let show_logs = app.show_logs && area.height >= 20;

    let constraints = if show_logs {
        vec![
            Constraint::Length(3), // header + host memory gauge
            Constraint::Length(5), // live tok/s sparkline
            Constraint::Min(7),    // micro-VMs table
            Constraint::Length(8), // selected VM log tail
            Constraint::Length(1), // footer keybindings
        ]
    } else {
        vec![
            Constraint::Length(3),
            Constraint::Length(5),
            Constraint::Min(7),
            Constraint::Length(1),
        ]
    };

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints(constraints)
        .split(area);

    draw_header(f, chunks[0], app);
    draw_sparkline(f, chunks[1], app);
    draw_vm_table(f, chunks[2], app);
    if show_logs {
        draw_logs(f, chunks[3], app);
        draw_footer(f, chunks[4], app);
    } else {
        draw_footer(f, chunks[3], app);
    }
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
                let (sleep_txt, sleep_style) = match (v.vm.status, v.active_streams, v.idle_secs, idle_limit) {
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
        " Micro-VMs (0 — run `bare chat <model>` to auto-boot) ".to_string()
    } else {
        format!(" Micro-VMs ({count}) ")
    };

    let table = Table::new(rows, widths)
        .header(header)
        .block(
            Block::default()
                .title(title)
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(Color::DarkGray)),
        )
        .row_highlight_style(
            Style::default()
                .bg(Color::DarkGray)
                .add_modifier(Modifier::BOLD),
        );

    f.render_stateful_widget(table, area, &mut app.table_state);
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
    let mut spans = vec![
        Span::styled(" ↑/↓", Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
        Span::raw(" select  "),
        Span::styled("s", Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD)),
        Span::raw(" stop  "),
        Span::styled("x", Style::default().fg(Color::Red).add_modifier(Modifier::BOLD)),
        Span::raw(" remove  "),
        Span::styled("l", Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
        Span::raw(" logs  "),
        Span::styled("r", Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
        Span::raw(" refresh  "),
        Span::styled("q", Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
        Span::raw(" quit"),
    ];

    if let Some((msg, ts)) = &app.status_msg {
        if ts.elapsed() < Duration::from_secs(4) {
            spans.push(Span::styled("   |   ", Style::default().fg(Color::DarkGray)));
            spans.push(Span::styled(msg.as_str(), Style::default().fg(Color::Green)));
        }
    }

    f.render_widget(Paragraph::new(Line::from(spans)), area);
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
            (VmStatus::Running, 0, Some(idle), Some(limit)) => fmt_uptime(limit.saturating_sub(idle)),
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
