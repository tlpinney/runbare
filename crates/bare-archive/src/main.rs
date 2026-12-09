use anyhow::{Context, Result, bail};
use arrow_array::builder::{Float64Builder, Int64Builder, StringBuilder};
use arrow_array::{ArrayRef, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use chrono::Utc;
use clap::Parser;
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use rusqlite::{Connection, params};
use serde::Serialize;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Debug, Parser)]
#[command(
    name = "bare-archive",
    version,
    about = "Roll hot SQLite telemetry rows into date-partitioned Zstd Apache Parquet archives"
)]
struct Args {
    /// Path to runbare data directory (contains telemetry.db and archive/)
    #[arg(long)]
    data_dir: PathBuf,

    /// Keep rows from the most recent N days in hot SQLite (0 rolls everything up to now)
    #[arg(long, default_value_t = 7)]
    hot_days: u64,

    /// Emit JSON report to stdout
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Serialize)]
struct ArchiveReport {
    hot_days: u64,
    format: String,
    files_written: Vec<String>,
    rows_archived: u64,
}

#[derive(Clone, Copy)]
enum ColKind {
    Int,
    Float,
    Text,
}

struct TableSpec {
    name: &'static str,
    cols: &'static [(&'static str, ColKind, bool)], // (col_name, kind, nullable)
}

const TABLES: &[TableSpec] = &[
    TableSpec {
        name: "metrics_samples",
        cols: &[
            ("id", ColKind::Int, false),
            ("ts_ms", ColKind::Int, false),
            ("gpu_name", ColKind::Text, true),
            ("gpu_util_pct", ColKind::Int, true),
            ("gpu_temp_c", ColKind::Int, true),
            ("gpu_mem_used_mib", ColKind::Int, true),
            ("host_mem_used_bytes", ColKind::Int, false),
            ("host_mem_total_bytes", ColKind::Int, false),
            ("load_avg_1m", ColKind::Float, false),
            ("active_mode", ColKind::Text, false),
            ("active_streams", ColKind::Int, false),
            ("batch_inflight", ColKind::Int, false),
            ("agg_tok_s", ColKind::Float, false),
            ("total_tokens", ColKind::Int, false),
        ],
    },
    TableSpec {
        name: "request_traces",
        cols: &[
            ("id", ColKind::Int, false),
            ("ts_ms", ColKind::Int, false),
            ("user", ColKind::Text, false),
            ("model", ColKind::Text, false),
            ("vm_id", ColKind::Text, false),
            ("status", ColKind::Int, false),
            ("cold_boot_ms", ColKind::Float, false),
            ("tokenize_ms", ColKind::Float, true),
            ("prefill_ms", ColKind::Float, true),
            ("prefill_tok_s", ColKind::Float, true),
            ("ttft_ms", ColKind::Float, true),
            ("decode_ms", ColKind::Float, true),
            ("decode_tok_s", ColKind::Float, true),
            ("total_ms", ColKind::Float, false),
            ("prompt_tokens", ColKind::Int, true),
            ("completion_tokens", ColKind::Int, true),
        ],
    },
    TableSpec {
        name: "spans",
        cols: &[
            ("id", ColKind::Int, false),
            ("ts_ms", ColKind::Int, false),
            ("trace_id", ColKind::Int, false),
            ("name", ColKind::Text, false),
            ("start_offset_ms", ColKind::Float, false),
            ("duration_ms", ColKind::Float, false),
            ("detail", ColKind::Text, true),
        ],
    },
    TableSpec {
        name: "gpu_processes",
        cols: &[
            ("id", ColKind::Int, false),
            ("ts_ms", ColKind::Int, false),
            ("pid", ColKind::Int, false),
            ("user", ColKind::Text, true),
            ("name", ColKind::Text, false),
            ("memory_mib", ColKind::Int, true),
            ("managed", ColKind::Int, false),
        ],
    },
];

fn archive_dir_run(data_dir: &Path, hot_days: u64) -> Result<ArchiveReport> {
    let db_path = data_dir.join("telemetry.db");
    if !db_path.exists() {
        return Ok(ArchiveReport {
            hot_days,
            format: "parquet (zstd)".into(),
            files_written: Vec::new(),
            rows_archived: 0,
        });
    }

    let conn = Connection::open(&db_path)
        .with_context(|| format!("opening {}", db_path.display()))?;
    conn.busy_timeout(std::time::Duration::from_secs(5))?;

    let cutoff_ms = Utc::now().timestamp_millis() - (hot_days as i64 * 86_400_000);
    let archive_root = data_dir.join("archive");
    let mut files_written = Vec::new();
    let mut rows_archived = 0u64;

    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::default()))
        .build();

    for spec in TABLES {
        // Skip tables that don't exist yet
        let exists: bool = conn
            .query_row(
                "SELECT COUNT(*) > 0 FROM sqlite_master WHERE type='table' AND name=?1",
                params![spec.name],
                |r| r.get(0),
            )
            .unwrap_or(false);
        if !exists {
            continue;
        }

        let dates: Vec<String> = {
            let mut stmt = conn.prepare(&format!(
                "SELECT DISTINCT strftime('%Y-%m-%d', ts_ms / 1000, 'unixepoch') AS d
                 FROM {} WHERE ts_ms <= ?1 ORDER BY d",
                spec.name
            ))?;
            stmt.query_map(params![cutoff_ms], |r| r.get::<_, String>(0))?
                .filter_map(|r| r.ok())
                .collect()
        };

        if dates.is_empty() {
            continue;
        }

        let table_dir = archive_root.join(spec.name);
        std::fs::create_dir_all(&table_dir)?;

        let col_list = spec
            .cols
            .iter()
            .map(|(n, _, _)| *n)
            .collect::<Vec<_>>()
            .join(", ");

        let fields: Vec<Field> = spec
            .cols
            .iter()
            .map(|(name, kind, nullable)| {
                let dt = match kind {
                    ColKind::Int => DataType::Int64,
                    ColKind::Float => DataType::Float64,
                    ColKind::Text => DataType::Utf8,
                };
                Field::new(*name, dt, *nullable)
            })
            .collect();
        let schema = Arc::new(Schema::new(fields));

        for date in dates {
            let mut stmt = conn.prepare(&format!(
                "SELECT {col_list} FROM {}
                 WHERE ts_ms <= ?1
                   AND strftime('%Y-%m-%d', ts_ms / 1000, 'unixepoch') = ?2
                 ORDER BY id",
                spec.name
            ))?;

            enum Builder {
                Int(Int64Builder),
                Float(Float64Builder),
                Text(StringBuilder),
            }

            let mut builders: Vec<Builder> = spec
                .cols
                .iter()
                .map(|(_, k, _)| match k {
                    ColKind::Int => Builder::Int(Int64Builder::new()),
                    ColKind::Float => Builder::Float(Float64Builder::new()),
                    ColKind::Text => Builder::Text(StringBuilder::new()),
                })
                .collect();

            let mut row_count = 0u64;
            let mut rows = stmt.query(params![cutoff_ms, &date])?;
            while let Some(row) = rows.next()? {
                row_count += 1;
                for (idx, builder) in builders.iter_mut().enumerate() {
                    match builder {
                        Builder::Int(b) => {
                            let v: Option<i64> = row.get(idx)?;
                            b.append_option(v);
                        }
                        Builder::Float(b) => {
                            let v: Option<f64> = row.get(idx)?;
                            b.append_option(v);
                        }
                        Builder::Text(b) => {
                            let v: Option<String> = row.get(idx)?;
                            b.append_option(v.as_deref());
                        }
                    }
                }
            }
            drop(rows);
            drop(stmt);

            if row_count == 0 {
                continue;
            }

            let arrays: Vec<ArrayRef> = builders
                .into_iter()
                .map(|b| match b {
                    Builder::Int(mut x) => Arc::new(x.finish()) as ArrayRef,
                    Builder::Float(mut x) => Arc::new(x.finish()) as ArrayRef,
                    Builder::Text(mut x) => Arc::new(x.finish()) as ArrayRef,
                })
                .collect();

            let batch = RecordBatch::try_new(Arc::clone(&schema), arrays)?;

            let mut out_path = table_dir.join(format!("{date}.parquet"));
            if out_path.exists() {
                out_path = table_dir.join(format!("{date}-{}.parquet", Utc::now().timestamp()));
            }
            let file = File::create(&out_path)?;
            let mut writer = ArrowWriter::try_new(file, Arc::clone(&schema), Some(props.clone()))?;
            writer.write(&batch)?;
            writer.close()?;

            let meta = std::fs::metadata(&out_path)?;
            if meta.len() == 0 {
                bail!("wrote empty parquet file {}", out_path.display());
            }

            conn.execute(
                &format!(
                    "DELETE FROM {}
                     WHERE ts_ms <= ?1
                       AND strftime('%Y-%m-%d', ts_ms / 1000, 'unixepoch') = ?2",
                    spec.name
                ),
                params![cutoff_ms, &date],
            )?;

            files_written.push(out_path.display().to_string());
            rows_archived += row_count;
        }
    }

    Ok(ArchiveReport {
        hot_days,
        format: "parquet (zstd)".into(),
        files_written,
        rows_archived,
    })
}

fn main() -> Result<()> {
    let args = Args::parse();
    let report = archive_dir_run(&args.data_dir, args.hot_days)?;
    if args.json {
        println!("{}", serde_json::to_string(&report)?);
    } else {
        println!(
            "archived {} rows (older than {}d) as {} -> {} files",
            report.rows_archived,
            report.hot_days,
            report.format,
            report.files_written.len()
        );
        for f in &report.files_written {
            println!("  - {f}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    #[test]
    fn rolls_sqlite_rows_to_valid_zstd_parquet_and_deletes_hot() {
        let tmp = std::env::temp_dir().join(format!(
            "bare-archive-test-{}",
            Utc::now().timestamp_nanos_opt().unwrap_or(0)
        ));
        std::fs::create_dir_all(&tmp).unwrap();
        let db = tmp.join("telemetry.db");
        let conn = Connection::open(&db).unwrap();
        conn.execute_batch(
            r#"
            CREATE TABLE spans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_ms INTEGER NOT NULL,
                trace_id INTEGER NOT NULL,
                name TEXT NOT NULL,
                start_offset_ms REAL NOT NULL,
                duration_ms REAL NOT NULL,
                detail TEXT
            );
            "#,
        )
        .unwrap();
        let old_ts = (Utc::now() - chrono::Duration::days(3)).timestamp_millis();
        conn.execute(
            "INSERT INTO spans (ts_ms, trace_id, name, start_offset_ms, duration_ms, detail)
             VALUES (?1, 1, 'prefill', 0.0, 68.2, '128 prompt tok')",
            params![old_ts],
        )
        .unwrap();
        drop(conn);

        let rep = archive_dir_run(&tmp, 1).unwrap();
        assert_eq!(rep.rows_archived, 1);
        assert_eq!(rep.files_written.len(), 1);
        assert!(rep.files_written[0].ends_with(".parquet"));

        // Read back the Parquet file to verify schema & row count!
        let f = File::open(&rep.files_written[0]).unwrap();
        let reader = ParquetRecordBatchReaderBuilder::try_new(f)
            .unwrap()
            .build()
            .unwrap();
        let batches: Vec<RecordBatch> = reader.map(|b| b.unwrap()).collect();
        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total_rows, 1);

        // Hot SQLite table is now empty
        let conn2 = Connection::open(&db).unwrap();
        let rem: i64 = conn2
            .query_row("SELECT COUNT(*) FROM spans", [], |r| r.get(0))
            .unwrap();
        assert_eq!(rem, 0);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
