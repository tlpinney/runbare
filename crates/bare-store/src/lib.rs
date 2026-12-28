use anyhow::{Context, Result, bail};
use bare_spec::{
    Descriptor, ImageManifest, ImageRecord, ImageRef, ImportRequest, Platform, VmConfig,
    annotations, media_types, roles,
};
use chrono::{DateTime, Utc};
use rusqlite::{Connection, OptionalExtension, params};
use serde::de::DeserializeOwned;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

const COPY_BUF_SIZE: usize = 1024 * 1024; // 1 MiB streaming buffer

/// Content-Addressable Store (CAS) + SQLite metadata index for `bared`.
pub struct Store {
    root: PathBuf,
    db: Mutex<Connection>,
}

impl Store {
    pub fn default_root() -> PathBuf {
        if let Ok(dir) = std::env::var("BARED_DIR") {
            return PathBuf::from(dir);
        }
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home).join(".bared");
        }
        PathBuf::from("/var/lib/bared")
    }

    pub fn open(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        fs::create_dir_all(root.join("blobs").join("sha256"))?;
        fs::create_dir_all(root.join("packed"))?;
        fs::create_dir_all(root.join("run"))?;
        fs::create_dir_all(root.join("tmp"))?;

        let db_path = root.join("metadata.db");
        let conn = Connection::open(&db_path)
            .with_context(|| format!("failed to open sqlite db at {}", db_path.display()))?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.execute_batch(
            r#"
            CREATE TABLE IF NOT EXISTS images (
                reference        TEXT PRIMARY KEY,
                manifest_digest  TEXT NOT NULL,
                platform_json    TEXT NOT NULL,
                model_arch       TEXT NOT NULL,
                quant            TEXT NOT NULL,
                total_size       INTEGER NOT NULL,
                has_kernel       INTEGER NOT NULL,
                has_speculator   INTEGER NOT NULL,
                created_at       TEXT NOT NULL
            );
            "#,
        )?;

        Ok(Self {
            root,
            db: Mutex::new(conn),
        })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn blobs_dir(&self) -> PathBuf {
        self.root.join("blobs").join("sha256")
    }

    pub fn packed_dir(&self) -> PathBuf {
        self.root.join("packed")
    }

    pub fn run_dir(&self) -> PathBuf {
        self.root.join("run")
    }

    pub fn tmp_dir(&self) -> PathBuf {
        self.root.join("tmp")
    }

    pub fn socket_path(&self) -> PathBuf {
        self.root.join("bared.sock")
    }

    pub fn blob_path(&self, digest: &str) -> Result<PathBuf> {
        let hex = digest
            .strip_prefix("sha256:")
            .with_context(|| format!("unsupported digest format: {digest}"))?;
        if hex.len() != 64 || !hex.chars().all(|c| c.is_ascii_hexdigit()) {
            bail!("invalid sha256 digest: {digest}");
        }
        Ok(self.blobs_dir().join(hex))
    }

    pub fn has_blob(&self, digest: &str) -> bool {
        self.blob_path(digest).is_ok_and(|p| p.exists())
    }

    /// Write raw bytes into the CAS and return `(sha256:<hex>, size)`.
    pub fn put_bytes(&self, data: &[u8]) -> Result<(String, u64)> {
        let mut hasher = Sha256::new();
        hasher.update(data);
        let digest = format!("sha256:{}", hex::encode(hasher.finalize()));
        let dest = self.blob_path(&digest)?;
        if !dest.exists() {
            let mut tmp = tempfile::NamedTempFile::new_in(self.tmp_dir())?;
            tmp.write_all(data)?;
            tmp.flush()?;
            tmp.persist(&dest).map_err(|e| e.error)?;
        }
        Ok((digest, data.len() as u64))
    }

    /// Write a JSON-serializable struct into the CAS and return `(sha256:<hex>, size)`.
    pub fn put_json<T: serde::Serialize>(&self, value: &T) -> Result<(String, u64)> {
        let bytes = serde_json::to_vec_pretty(value)?;
        self.put_bytes(&bytes)
    }

    /// Read and deserialize a JSON blob from the CAS.
    pub fn read_json<T: DeserializeOwned>(&self, digest: &str) -> Result<T> {
        let path = self.blob_path(digest)?;
        let bytes =
            fs::read(&path).with_context(|| format!("failed to read blob {}", path.display()))?;
        Ok(serde_json::from_slice(&bytes)?)
    }

    /// Stream an existing local file into the CAS without loading it into memory.
    pub fn put_file(&self, src: &Path) -> Result<(String, u64)> {
        let mut reader = BufReader::with_capacity(
            COPY_BUF_SIZE,
            File::open(src).with_context(|| format!("failed to open {}", src.display()))?,
        );
        let mut tmp = tempfile::NamedTempFile::new_in(self.tmp_dir())?;
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; COPY_BUF_SIZE];
        let mut total: u64 = 0;

        loop {
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            tmp.write_all(&buf[..n])?;
            total += n as u64;
        }
        tmp.flush()?;

        let digest = format!("sha256:{}", hex::encode(hasher.finalize()));
        let dest = self.blob_path(&digest)?;
        if !dest.exists() {
            tmp.persist(&dest).map_err(|e| e.error)?;
        }
        Ok((digest, total))
    }

    /// Commit an already-written temp file (inside `tmp_dir`) into the CAS, verifying
    /// `expected_digest` if provided.
    pub fn commit_temp_file(
        &self,
        tmp_path: &Path,
        computed_digest: &str,
        expected_digest: Option<&str>,
    ) -> Result<PathBuf> {
        if let Some(exp) = expected_digest
            && exp != computed_digest
        {
            let _ = fs::remove_file(tmp_path);
            bail!("digest mismatch: expected {exp}, got {computed_digest}");
        }
        let dest = self.blob_path(computed_digest)?;
        if dest.exists() {
            let _ = fs::remove_file(tmp_path);
        } else {
            fs::rename(tmp_path, &dest).with_context(|| {
                format!(
                    "failed to move {} to {}",
                    tmp_path.display(),
                    dest.display()
                )
            })?;
        }
        Ok(dest)
    }

    /// Register an image manifest + config in SQLite.
    pub fn register_image(
        &self,
        reference: &str,
        manifest: &ImageManifest,
        manifest_digest: &str,
        config: &VmConfig,
    ) -> Result<ImageRecord> {
        let now = Utc::now();
        let record = ImageRecord {
            reference: reference.to_string(),
            manifest_digest: manifest_digest.to_string(),
            platform: config.platform.clone(),
            model_arch: config.model_arch.clone(),
            quant: config.quant.clone(),
            total_size: manifest.total_size(),
            has_kernel: manifest.layer_by_role(roles::KERNEL).is_some(),
            has_speculator: manifest.layer_by_role(roles::SPECULATOR).is_some(),
            created_at: now,
        };

        let platform_json = serde_json::to_string(&record.platform)?;
        let conn = self.db.lock().unwrap();
        conn.execute(
            r#"
            INSERT INTO images (
                reference, manifest_digest, platform_json, model_arch, quant,
                total_size, has_kernel, has_speculator, created_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
            ON CONFLICT(reference) DO UPDATE SET
                manifest_digest = excluded.manifest_digest,
                platform_json = excluded.platform_json,
                model_arch = excluded.model_arch,
                quant = excluded.quant,
                total_size = excluded.total_size,
                has_kernel = excluded.has_kernel,
                has_speculator = excluded.has_speculator,
                created_at = excluded.created_at
            "#,
            params![
                record.reference,
                record.manifest_digest,
                platform_json,
                record.model_arch,
                record.quant,
                record.total_size as i64,
                record.has_kernel as i32,
                record.has_speculator as i32,
                record.created_at.to_rfc3339(),
            ],
        )?;
        Ok(record)
    }

    pub fn list_images(&self) -> Result<Vec<ImageRecord>> {
        let conn = self.db.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT reference, manifest_digest, platform_json, model_arch, quant,
                    total_size, has_kernel, has_speculator, created_at
             FROM images ORDER BY created_at DESC",
        )?;
        let rows = stmt.query_map([], row_to_image_record)?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// Look up an installed image by reference or short name.
    ///
    /// `bare import --from-ollama qwen3:8b` saves `local/qwen3:8b`, so a name without a `/` also
    /// matches an import. If the name is a runbare alias (`qwen3:4b`), the runbare model wins when installed.
    pub fn get_image(&self, reference: &str) -> Result<Option<ImageRecord>> {
        if let Some(rec) = self.find_image(reference)? {
            return Ok(Some(rec));
        }
        let name = reference.trim();
        if name.is_empty() || name.contains('/') {
            return Ok(None);
        }
        self.find_image(&format!("local/{name}"))
    }

    fn find_image(&self, reference: &str) -> Result<Option<ImageRecord>> {
        let canonical = ImageRef::parse(reference)
            .map(|r| r.canonical())
            .unwrap_or_else(|_| reference.to_string());
        let conn = self.db.lock().unwrap();
        conn.query_row(
            "SELECT reference, manifest_digest, platform_json, model_arch, quant,
                    total_size, has_kernel, has_speculator, created_at
             FROM images WHERE reference = ?1 OR reference = ?2",
            params![reference, canonical],
            row_to_image_record,
        )
        .optional()
        .map_err(Into::into)
    }

    pub fn delete_image(&self, reference: &str) -> Result<bool> {
        let Some(rec) = self.get_image(reference)? else {
            return Ok(false);
        };
        let conn = self.db.lock().unwrap();
        let changed = conn.execute(
            "DELETE FROM images WHERE reference = ?1",
            params![rec.reference],
        )?;
        Ok(changed > 0)
    }

    pub fn load_manifest_and_config(
        &self,
        reference: &str,
    ) -> Result<(ImageRecord, ImageManifest, VmConfig)> {
        let rec = self
            .get_image(reference)?
            .with_context(|| format!("image not found: {reference}"))?;
        let manifest: ImageManifest = self.read_json(&rec.manifest_digest)?;
        let config: VmConfig = self.read_json(&manifest.config.digest)?;
        Ok((rec, manifest, config))
    }

    /// Import local kernel and weight files into the CAS as a runnable image.
    pub fn import_local(&self, req: &ImportRequest) -> Result<ImageRecord> {
        let canonical_ref = ImageRef::parse(&req.reference)?.canonical();
        let mut layers = Vec::new();

        if let Some(kernel_path) = &req.kernel_path {
            let (digest, size) = self.put_file(kernel_path)?;
            let mut ann = BTreeMap::new();
            ann.insert(annotations::ROLE.into(), roles::KERNEL.into());
            ann.insert(annotations::ABI.into(), req.config.hypercall_abi.clone());
            if let Some(name) = kernel_path.file_name().and_then(|s| s.to_str()) {
                ann.insert(annotations::FILENAME.into(), name.into());
            }
            layers.push(Descriptor {
                media_type: media_types::RUNBARE_KERNEL_RAW.into(),
                digest,
                size,
                platform: None,
                annotations: ann,
            });
        }

        let (w_digest, w_size) = self.put_file(&req.weights_path)?;
        let weights_media = guess_weights_media_type(&req.weights_path, &req.config.quant);
        let mut w_ann = BTreeMap::new();
        w_ann.insert(annotations::ROLE.into(), roles::WEIGHTS.into());
        w_ann.insert(annotations::ARCH.into(), req.config.model_arch.clone());
        if let Some(name) = req.weights_path.file_name().and_then(|s| s.to_str()) {
            w_ann.insert(annotations::FILENAME.into(), name.into());
        }
        layers.push(Descriptor {
            media_type: weights_media.into(),
            digest: w_digest,
            size: w_size,
            platform: None,
            annotations: w_ann,
        });

        if let Some(spec_path) = &req.speculator_path {
            let (digest, size) = self.put_file(spec_path)?;
            let mut ann = BTreeMap::new();
            ann.insert(annotations::ROLE.into(), roles::SPECULATOR.into());
            if let Some(name) = spec_path.file_name().and_then(|s| s.to_str()) {
                ann.insert(annotations::FILENAME.into(), name.into());
            }
            layers.push(Descriptor {
                media_type: media_types::RUNBARE_EAGLE3_Q4M3.into(),
                digest,
                size,
                platform: None,
                annotations: ann,
            });
        }

        if let Some(ple_path) = &req.ple_path {
            let (digest, size) = self.put_file(ple_path)?;
            let mut ann = BTreeMap::new();
            ann.insert(annotations::ROLE.into(), roles::PLE.into());
            if let Some(name) = ple_path.file_name().and_then(|s| s.to_str()) {
                ann.insert(annotations::FILENAME.into(), name.into());
            }
            layers.push(Descriptor {
                media_type: media_types::RUNBARE_PLE_SAFETENSORS.into(),
                digest,
                size,
                platform: None,
                annotations: ann,
            });
        }

        if let Some(tok_path) = &req.tokenizer_path {
            let (digest, size) = self.put_file(tok_path)?;
            let mut ann = BTreeMap::new();
            ann.insert(annotations::ROLE.into(), roles::TOKENIZER.into());
            if let Some(name) = tok_path.file_name().and_then(|s| s.to_str()) {
                ann.insert(annotations::FILENAME.into(), name.into());
            }
            layers.push(Descriptor {
                media_type: media_types::RUNBARE_TOKENIZER.into(),
                digest,
                size,
                platform: None,
                annotations: ann,
            });
        }

        let (cfg_digest, cfg_size) = self.put_json(&req.config)?;
        let manifest = ImageManifest {
            schema_version: 2,
            media_type: media_types::OCI_IMAGE_MANIFEST.into(),
            config: Descriptor {
                media_type: media_types::RUNBARE_CONFIG.into(),
                digest: cfg_digest,
                size: cfg_size,
                platform: None,
                annotations: BTreeMap::new(),
            },
            layers,
            annotations: BTreeMap::new(),
        };
        let (manifest_digest, _) = self.put_json(&manifest)?;
        self.register_image(&canonical_ref, &manifest, &manifest_digest, &req.config)
    }
}

fn guess_weights_media_type(path: &Path, quant: &str) -> &'static str {
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if name.ends_with(".gguf") {
        media_types::RUNBARE_WEIGHTS_GGUF
    } else if name.contains("q4m3") || quant.eq_ignore_ascii_case("q4m3") {
        media_types::RUNBARE_WEIGHTS_Q4M3
    } else if name.contains("q8m3") || quant.eq_ignore_ascii_case("q8m3") {
        media_types::RUNBARE_WEIGHTS_Q8M3
    } else {
        media_types::RUNBARE_WEIGHTS_RAW
    }
}

fn row_to_image_record(row: &rusqlite::Row<'_>) -> rusqlite::Result<ImageRecord> {
    let platform_json: String = row.get(2)?;
    let platform: Platform = serde_json::from_str(&platform_json).unwrap_or_else(|_| Platform::current());
    let created_str: String = row.get(8)?;
    let created_at = DateTime::parse_from_rfc3339(&created_str)
        .map(|dt| dt.with_timezone(&Utc))
        .unwrap_or_else(|_| Utc::now());

    Ok(ImageRecord {
        reference: row.get(0)?,
        manifest_digest: row.get(1)?,
        platform,
        model_arch: row.get(3)?,
        quant: row.get(4)?,
        total_size: row.get::<_, i64>(5)? as u64,
        has_kernel: row.get::<_, i32>(6)? != 0,
        has_speculator: row.get::<_, i32>(7)? != 0,
        created_at,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn cas_and_import_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();

        let kernel = dir.path().join("qwen3.bin");
        let weights = dir.path().join("model.gguf");
        File::create(&kernel).unwrap().write_all(b"ARM64KERNEL").unwrap();
        File::create(&weights).unwrap().write_all(b"GGUFWEIGHTS").unwrap();

        let rec = store
            .import_local(&ImportRequest {
                reference: "local/qwen3-test:q4m3".into(),
                kernel_path: Some(kernel),
                weights_path: weights,
                speculator_path: None,
                ple_path: None,
                tokenizer_path: None,
                config: VmConfig::default(),
            })
            .unwrap();

        assert_eq!(rec.reference, "local/qwen3-test:q4m3");
        assert!(rec.has_kernel);
        assert!(!rec.has_speculator);

        let list = store.list_images().unwrap();
        assert_eq!(list.len(), 1);

        let (_, manifest, cfg) = store.load_manifest_and_config("local/qwen3-test:q4m3").unwrap();
        assert_eq!(manifest.layers.len(), 2);
        assert_eq!(cfg.model_arch, "qwen3");
    }

    #[test]
    fn short_name_falls_back_to_imported_model() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();
        let weights = dir.path().join("model.gguf");
        File::create(&weights).unwrap().write_all(b"GGUFWEIGHTS").unwrap();
        let import = |reference: &str| {
            store
                .import_local(&ImportRequest {
                    reference: reference.into(),
                    kernel_path: None,
                    weights_path: weights.clone(),
                    speculator_path: None,
                    ple_path: None,
                    tokenizer_path: None,
                    config: VmConfig::default(),
                })
                .unwrap()
        };
        let found = |name: &str| store.get_image(name).unwrap().map(|r| r.reference);

        // Nothing installed, and a different tag must not match.
        import("local/qwen3:14b");
        assert_eq!(found("qwen3:8b"), None);
        assert!(!store.delete_image("qwen3:8b").unwrap());

        // Only the Ollama import is installed.
        import("local/qwen3:8b");
        assert_eq!(found("qwen3:8b").as_deref(), Some("local/qwen3:8b"));

        // Names that aren't runbare aliases work the same way for `bare rmi`.
        assert!(store.delete_image("qwen3:8b").unwrap());
        assert_eq!(found("local/qwen3:8b"), None);

        // The runbare model wins once it is installed, and deleting it leaves the import.
        import("local/qwen3:4b");
        import("hf://tlpinney/runbare-qwen3-4b");
        assert_eq!(found("qwen3:4b").as_deref(), Some("hf://tlpinney/runbare-qwen3-4b"));
        assert!(store.delete_image("qwen3:4b").unwrap());
        assert_eq!(found("qwen3:4b").as_deref(), Some("local/qwen3:4b"));
    }

    #[test]
    fn cas_import_qwen4_ple_sidecar_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();

        let weights = dir.path().join("qwen4.v1.cache");
        let ple = dir.path().join("ngram_embedding.safetensors");
        let tok = dir.path().join("tokenizer.json");
        File::create(&weights).unwrap().write_all(b"QW4M3V1WEIGHTS").unwrap();
        File::create(&ple).unwrap().write_all(b"PLESIDECARDATA").unwrap();
        File::create(&tok).unwrap().write_all(b"{}").unwrap();

        let rec = store
            .import_local(&ImportRequest {
                reference: "local/qwen4-35b-a3b:darwin-arm64-hvf-metal".into(),
                kernel_path: None,
                weights_path: weights,
                speculator_path: None,
                ple_path: Some(ple),
                tokenizer_path: Some(tok),
                config: VmConfig {
                    model_arch: "qwen4_moe".into(),
                    quant: "exl3-2.65bpw".into(),
                    ..VmConfig::default()
                },
            })
            .unwrap();

        assert_eq!(rec.model_arch, "qwen4_moe");
        assert!(!rec.has_kernel);

        let (_, manifest, cfg) = store
            .load_manifest_and_config("local/qwen4-35b-a3b:darwin-arm64-hvf-metal")
            .unwrap();
        assert_eq!(manifest.layers.len(), 3);
        assert_eq!(cfg.model_arch, "qwen4_moe");
        let ple_layer = manifest.layer_by_role(roles::PLE).expect("ple layer missing");
        assert_eq!(ple_layer.media_type, media_types::RUNBARE_PLE_SAFETENSORS);
        assert_eq!(ple_layer.filename(), Some("ngram_embedding.safetensors"));
        assert!(store.blob_path(&ple_layer.digest).unwrap().exists());
    }
}
