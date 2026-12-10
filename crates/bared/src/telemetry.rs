use anyhow::{Context, Result};
use bare_spec::{RequestTrace, StatsResponse};
use chrono::Utc;
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};

use crate::dashboard::GpuStats;
use crate::scheduler::SchedulerStatus;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetrySummary {
    pub db_path: String,
    pub db_size_bytes: u64,
    pub archive_dir: String,
    pub archive_files: usize,
    pub archive_bytes: u64,
    pub metrics_rows: u64,
    pub trace_rows: u64,
    pub span_rows: u64,
    pub gpu_process_rows: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArchiveReport {
    pub hot_days: u64,
    pub format: String,
    pub files_written: Vec<String>,
    pub rows_archived: u64,
}

#[derive(Clone)]
pub struct TelemetryStore {
    db_path: PathBuf,
    archive_dir: PathBuf,
    conn: Arc<Mutex<Connection>>,
}

impl TelemetryStore {
    pub fn open(data_dir: &Path) -> Result<Self> {
        std::fs::create_dir_all(data_dir)
            .with_context(|| format!("creating telemetry data dir {}", data_dir.display()))?;
        let db_path = data_dir.join("telemetry.db");
        let archive_dir = data_dir.join("archive");
        let conn = Connection::open(&db_path)
            .with_context(|| format!("opening {}", db_path.display()))?;

        conn.execute_batch(
            r#"
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;
            PRAGMA busy_timeout = 5000;

            CREATE TABLE IF NOT EXISTS metrics_samples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_ms INTEGER NOT NULL,
                gpu_name TEXT,
                gpu_util_pct INTEGER,
                gpu_temp_c INTEGER,
                gpu_mem_used_mib INTEGER,
                host_mem_used_bytes INTEGER NOT NULL,
                host_mem_total_bytes INTEGER NOT NULL,
                load_avg_1m REAL NOT NULL,
                active_mode TEXT NOT NULL,
                active_streams INTEGER NOT NULL,
                batch_inflight INTEGER NOT NULL,
                agg_tok_s REAL NOT NULL,
                total_tokens INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_metrics_ts ON metrics_samples(ts_ms);

            CREATE TABLE IF NOT EXISTS request_traces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_ms INTEGER NOT NULL,
                user TEXT NOT NULL,
                model TEXT NOT NULL,
                vm_id TEXT NOT NULL,
                status INTEGER NOT NULL,
                cold_boot_ms REAL NOT NULL,
                tokenize_ms REAL,
                prefill_ms REAL,
                prefill_tok_s REAL,
                ttft_ms REAL,
                decode_ms REAL,
                decode_tok_s REAL,
                total_ms REAL NOT NULL,
                prompt_tokens INTEGER,
                completion_tokens INTEGER
            );
            CREATE INDEX IF NOT EXISTS idx_traces_ts ON request_traces(ts_ms);

            CREATE TABLE IF NOT EXISTS spans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_ms INTEGER NOT NULL,
                trace_id INTEGER NOT NULL,
                name TEXT NOT NULL,
                start_offset_ms REAL NOT NULL,
                duration_ms REAL NOT NULL,
                detail TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_spans_ts ON spans(ts_ms);
            CREATE INDEX IF NOT EXISTS idx_spans_trace ON spans(trace_id);

            CREATE TABLE IF NOT EXISTS gpu_processes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_ms INTEGER NOT NULL,
                pid INTEGER NOT NULL,
                user TEXT,
                name TEXT NOT NULL,
                memory_mib INTEGER,
                managed INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_gpu_procs_ts ON gpu_processes(ts_ms);
            "#,
        )?;

        Ok(Self {
            db_path,
            archive_dir,
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    pub fn record_sample(
        &self,
        stats: &StatsResponse,
        sched: &SchedulerStatus,
        gpu: Option<&GpuStats>,
    ) {
        let ts_ms = Utc::now().timestamp_millis();
        let mode_str = format!("{:?}", sched.active_mode).to_ascii_lowercase();
        let g = self.conn.lock().unwrap();
        let _ = g.execute(
            "INSERT INTO metrics_samples (
                ts_ms, gpu_name, gpu_util_pct, gpu_temp_c, gpu_mem_used_mib,
                host_mem_used_bytes, host_mem_total_bytes, load_avg_1m,
                active_mode, active_streams, batch_inflight, agg_tok_s, total_tokens
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
            params![
                ts_ms,
                gpu.map(|x| x.name.as_str()),
                gpu.and_then(|x| x.utilization_pct).map(|v| v as i64),
                gpu.and_then(|x| x.temperature_c).map(|v| v as i64),
                gpu.and_then(|x| x.memory_used_mib).map(|v| v as i64),
                stats.host.used_mem_bytes as i64,
                stats.host.total_mem_bytes as i64,
                stats.host.load_avg_1m,
                mode_str,
                stats.active_streams as i64,
                sched.batch_inflight as i64,
                stats.aggregate_tok_s,
                stats.total_tokens as i64,
            ],
        );
    }

    pub fn record_gpu_processes(&self, gpu: &GpuStats) {
        if gpu.processes.is_empty() {
            return;
        }
        let ts_ms = Utc::now().timestamp_millis();
        let mut g = self.conn.lock().unwrap();
        let Ok(tx) = g.transaction() else {
            return;
        };
        for p in &gpu.processes {
            let _ = tx.execute(
                "INSERT INTO gpu_processes (ts_ms, pid, user, name, memory_mib, managed)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![
                    ts_ms,
                    p.pid as i64,
                    p.user.as_deref(),
                    p.name.as_str(),
                    p.memory_mib.map(|v| v as i64),
                    if p.managed { 1i64 } else { 0i64 },
                ],
            );
        }
        let _ = tx.commit();
    }

    pub fn record_trace_and_spans(&self, user: &str, trace: &RequestTrace) {
        let ts_ms = trace.timestamp.timestamp_millis();
        let mut g = self.conn.lock().unwrap();
        let Ok(tx) = g.transaction() else {
            return;
        };
        let res = tx.execute(
            "INSERT INTO request_traces (
                ts_ms, user, model, vm_id, status,
                cold_boot_ms, tokenize_ms, prefill_ms, prefill_tok_s,
                ttft_ms, decode_ms, decode_tok_s, total_ms,
                prompt_tokens, completion_tokens
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)",
            params![
                ts_ms,
                user,
                trace.model.as_str(),
                trace.vm_id.as_str(),
                trace.status as i64,
                trace.cold_boot_ms,
                trace.tokenize_ms,
                trace.prefill_ms,
                trace.prefill_tok_s,
                trace.ttft_ms,
                trace.decode_ms,
                trace.decode_tok_s,
                trace.total_ms,
                trace.prompt_tokens.map(|v| v as i64),
                trace.completion_tokens as i64,
            ],
        );
        if res.is_err() {
            return;
        }
        let trace_row_id = tx.last_insert_rowid();

        let mut offset = 0.0f64;
        if trace.cold_boot_ms > 0.5 {
            let _ = tx.execute(
                "INSERT INTO spans (ts_ms, trace_id, name, start_offset_ms, duration_ms, detail)
                 VALUES (?1, ?2, 'cold_boot', ?3, ?4, ?5)",
                params![ts_ms, trace_row_id, offset, trace.cold_boot_ms, trace.vm_id.as_str()],
            );
            offset += trace.cold_boot_ms;
        }
        if let Some(tok_ms) = trace.tokenize_ms {
            let _ = tx.execute(
                "INSERT INTO spans (ts_ms, trace_id, name, start_offset_ms, duration_ms, detail)
                 VALUES (?1, ?2, 'tokenize', ?3, ?4, NULL)",
                params![ts_ms, trace_row_id, offset, tok_ms],
            );
            offset += tok_ms;
        }
        if let Some(pf_ms) = trace.prefill_ms {
            let detail = trace.prompt_tokens.map(|n| format!("{n} prompt tok"));
            let _ = tx.execute(
                "INSERT INTO spans (ts_ms, trace_id, name, start_offset_ms, duration_ms, detail)
                 VALUES (?1, ?2, 'prefill', ?3, ?4, ?5)",
                params![ts_ms, trace_row_id, offset, pf_ms, detail],
            );
            offset += pf_ms;
        }
        if let Some(dec_ms) = trace.decode_ms {
            let detail = format!("{} completion tok", trace.completion_tokens);
            let _ = tx.execute(
                "INSERT INTO spans (ts_ms, trace_id, name, start_offset_ms, duration_ms, detail)
                 VALUES (?1, ?2, 'decode', ?3, ?4, ?5)",
                params![ts_ms, trace_row_id, offset, dec_ms, detail],
            );
        }
        let _ = tx.commit();
    }

    pub fn summary(&self) -> TelemetrySummary {
        let g = self.conn.lock().unwrap();
        let count = |table: &str| -> u64 {
            g.query_row(&format!("SELECT COUNT(*) FROM {table}"), [], |r| {
                r.get::<_, i64>(0)
            })
            .unwrap_or(0) as u64
        };
        let metrics_rows = count("metrics_samples");
        let trace_rows = count("request_traces");
        let span_rows = count("spans");
        let gpu_process_rows = count("gpu_processes");
        drop(g);

        let db_size_bytes = std::fs::metadata(&self.db_path)
            .map(|m| m.len())
            .unwrap_or(0);
        let (archive_files, archive_bytes) = dir_stats(&self.archive_dir);

        TelemetrySummary {
            db_path: self.db_path.display().to_string(),
            db_size_bytes,
            archive_dir: self.archive_dir.display().to_string(),
            archive_files,
            archive_bytes,
            metrics_rows,
            trace_rows,
            span_rows,
            gpu_process_rows,
        }
    }

    /// Roll rows older than `hot_days` out of hot SQLite into date-partitioned
    /// cold archive files under `<data_dir>/archive/<table>/<YYYY-MM-DD>.(parquet|jsonl)`.
    /// Prefers the standalone `bare-archive` native Parquet binary when present,
    /// then `duckdb`, then `.jsonl`. Hot rows are only deleted after the archive
    /// file is verified on disk (> 0 bytes).
    pub fn archive_older_than(&self, hot_days: u64) -> Result<ArchiveReport> {
        if let Some(bin) = find_bare_archive_bin() {
            // Flush WAL before external archiver reads telemetry.db
            {
                let g = self.conn.lock().unwrap();
                let _ = g.execute_batch("PRAGMA wal_checkpoint(PASSIVE);");
            }
            let data_dir = self
                .db_path
                .parent()
                .unwrap_or_else(|| Path::new("."));
            let out = Command::new(&bin)
                .args([
                    "--data-dir",
                    &data_dir.display().to_string(),
                    "--hot-days",
                    &hot_days.to_string(),
                    "--json",
                ])
                .output()
                .with_context(|| format!("running {}", bin.display()))?;
            if out.status.success() {
                let rep: ArchiveReport = serde_json::from_slice(&out.stdout)
                    .context("parsing bare-archive JSON output")?;
                return Ok(rep);
            }
        }

        let cutoff_ms = Utc::now().timestamp_millis() - (hot_days as i64 * 86_400_000);
        let has_duckdb = Command::new("duckdb")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success());

        let tables = ["metrics_samples", "request_traces", "spans", "gpu_processes"];
        let mut files_written = Vec::new();
        let mut rows_archived = 0u64;

        for table in tables {
            let dates: Vec<String> = {
                let g = self.conn.lock().unwrap();
                let mut stmt = g.prepare(&format!(
                    "SELECT DISTINCT strftime('%Y-%m-%d', ts_ms / 1000, 'unixepoch') AS d
                     FROM {table} WHERE ts_ms <= ?1 ORDER BY d"
                ))?;
                let rows = stmt
                    .query_map(params![cutoff_ms], |r| r.get::<_, String>(0))?
                    .filter_map(|r| r.ok())
                    .collect();
                rows
            };

            if dates.is_empty() {
                continue;
            }
            let table_dir = self.archive_dir.join(table);
            std::fs::create_dir_all(&table_dir)?;

            for date in dates {
                let ts_suffix = Utc::now().timestamp();
                let count_for_date: u64 = {
                    let g = self.conn.lock().unwrap();
                    g.query_row(
                        &format!(
                            "SELECT COUNT(*) FROM {table}
                             WHERE ts_ms <= ?1
                               AND strftime('%Y-%m-%d', ts_ms / 1000, 'unixepoch') = ?2"
                        ),
                        params![cutoff_ms, &date],
                        |r| r.get::<_, i64>(0),
                    )? as u64
                };
                if count_for_date == 0 {
                    continue;
                }

                let ext = if has_duckdb { "parquet" } else { "jsonl" };
                let mut out_path = table_dir.join(format!("{date}.{ext}"));
                if out_path.exists() {
                    out_path = table_dir.join(format!("{date}-{ts_suffix}.{ext}"));
                }

                if has_duckdb {
                    // Flush WAL before DuckDB reads the SQLite file
                    {
                        let g = self.conn.lock().unwrap();
                        let _ = g.execute_batch("PRAGMA wal_checkpoint(PASSIVE);");
                    }
                    let sql = format!(
                        "COPY (SELECT * FROM sqlite_scan('{}', '{}') WHERE ts_ms <= {} AND strftime(to_timestamp(ts_ms / 1000.0), '%Y-%m-%d') = '{}') TO '{}' (FORMAT PARQUET, COMPRESSION ZSTD);",
                        self.db_path.display(),
                        table,
                        cutoff_ms,
                        date,
                        out_path.display()
                    );
                    let status = Command::new("duckdb").args(["-c", &sql]).status()?;
                    if !status.success() {
                        anyhow::bail!("duckdb parquet export failed for {table}/{date}");
                    }
                } else {
                    let json_lines = self.export_table_date_jsonl(table, cutoff_ms, &date)?;
                    std::fs::write(&out_path, json_lines)?;
                }

                // Verify archive file exists and is non-empty before deleting hot rows
                let meta = std::fs::metadata(&out_path)?;
                if meta.len() == 0 {
                    anyhow::bail!("archive file {} is empty; aborting delete", out_path.display());
                }

                {
                    let g = self.conn.lock().unwrap();
                    g.execute(
                        &format!(
                            "DELETE FROM {table}
                             WHERE ts_ms <= ?1
                               AND strftime('%Y-%m-%d', ts_ms / 1000, 'unixepoch') = ?2"
                        ),
                        params![cutoff_ms, &date],
                    )?;
                }

                files_written.push(out_path.display().to_string());
                rows_archived += count_for_date;
            }
        }

        Ok(ArchiveReport {
            hot_days,
            format: if has_duckdb {
                "parquet (zstd)".to_string()
            } else {
                "jsonl".to_string()
            },
            files_written,
            rows_archived,
        })
    }

    fn export_table_date_jsonl(&self, table: &str, cutoff_ms: i64, date: &str) -> Result<String> {
        let g = self.conn.lock().unwrap();
        let mut stmt = g.prepare(&format!(
            "SELECT * FROM {table}
             WHERE ts_ms <= ?1
               AND strftime('%Y-%m-%d', ts_ms / 1000, 'unixepoch') = ?2"
        ))?;
        let col_names: Vec<String> = stmt.column_names().iter().map(|s| s.to_string()).collect();
        let mut out = String::new();
        let mut rows = stmt.query(params![cutoff_ms, date])?;
        while let Some(row) = rows.next()? {
            let mut obj = serde_json::Map::new();
            for (idx, name) in col_names.iter().enumerate() {
                let val = match row.get_ref(idx)? {
                    rusqlite::types::ValueRef::Null => serde_json::Value::Null,
                    rusqlite::types::ValueRef::Integer(i) => serde_json::json!(i),
                    rusqlite::types::ValueRef::Real(f) => serde_json::json!(f),
                    rusqlite::types::ValueRef::Text(b) => {
                        serde_json::json!(String::from_utf8_lossy(b))
                    }
                    rusqlite::types::ValueRef::Blob(b) => serde_json::json!(b.len()),
                };
                obj.insert(name.clone(), val);
            }
            out.push_str(&serde_json::to_string(&serde_json::Value::Object(obj))?);
            out.push('\n');
        }
        Ok(out)
    }
}

fn find_bare_archive_bin() -> Option<PathBuf> {
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let sibling = dir.join("bare-archive");
        if sibling.exists() {
            return Some(sibling);
        }
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join("bare-archive");
            if cand.exists() {
                return Some(cand);
            }
        }
    }
    None
}

fn dir_stats(dir: &Path) -> (usize, u64) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return (0, 0);
    };
    let mut files = 0usize;
    let mut bytes = 0u64;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            let (f, b) = dir_stats(&p);
            files += f;
            bytes += b;
        } else if let Ok(m) = entry.metadata() {
            files += 1;
            bytes += m.len();
        }
    }
    (files, bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dashboard::GpuProcess;

    #[test]
    fn records_and_archives_telemetry_losslessly() {
        let tmp_dir = std::env::temp_dir().join(format!("runbare-tel-{}", uuid::Uuid::new_v4()));
        let store = TelemetryStore::open(&tmp_dir).unwrap();

        let trace = RequestTrace {
            id: 1,
            timestamp: Utc::now() - chrono::Duration::days(2),
            model: "qwen4-35b-a3b:latest".into(),
            vm_id: "vm-1".into(),
            status: 200,
            cold_boot_ms: 42.0,
            tokenize_ms: Some(1.5),
            prefill_ms: Some(68.2),
            prefill_tok_s: Some(4200.0),
            ttft_ms: Some(70.0),
            decode_ms: Some(900.0),
            decode_tok_s: Some(109.5),
            total_ms: 1011.7,
            prompt_tokens: Some(128),
            completion_tokens: 96,
            cached_tokens: None,
            think_tokens: None,
            content_tokens: None,
            majflt: None,
        };
        store.record_trace_and_spans("ivan", &trace);
        store.record_gpu_processes(&GpuStats {
            name: "NVIDIA GB10".into(),
            utilization_pct: Some(80),
            temperature_c: Some(65),
            memory_used_mib: None,
            memory_total_mib: None,
            processes: vec![GpuProcess {
                pid: 2715,
                user: Some("eliot".into()),
                name: "/home/eliot/ComfyUI/venv/bin/python".into(),
                memory_mib: Some(20139),
                gpu_util_pct: Some(42),
                managed: false,
            }],
        });

        let sum = store.summary();
        assert_eq!(sum.trace_rows, 1);
        assert_eq!(sum.span_rows, 4); // cold_boot + tokenize + prefill + decode
        assert_eq!(sum.gpu_process_rows, 1);

        // Archive rows older than 1 day -> trace & spans roll to cold archive, hot gpu_processes stays
        let rep = store.archive_older_than(1).unwrap();
        assert_eq!(rep.rows_archived, 5); // 1 trace + 4 spans
        assert_eq!(rep.files_written.len(), 2);

        let after = store.summary();
        assert_eq!(after.trace_rows, 0);
        assert_eq!(after.span_rows, 0);
        assert_eq!(after.gpu_process_rows, 1);
        assert_eq!(after.archive_files, 2);
        assert!(after.archive_bytes > 0);
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
