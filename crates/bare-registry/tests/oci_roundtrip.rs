use axum::{
    Router,
    body::Bytes,
    extract::{Path, Query, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, head, post, put},
};
use bare_registry::RegistryClient;
use bare_spec::{ImportRequest, Platform, PullRequest, PushRequest, VmConfig, roles};
use bare_store::Store;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs;
use std::sync::{Arc, RwLock};
use tokio::net::TcpListener;

#[derive(Default)]
struct MockOciState {
    blobs: RwLock<HashMap<String, Vec<u8>>>,
    manifests: RwLock<HashMap<String, (String, Vec<u8>)>>,
}

#[derive(Deserialize)]
struct DigestQuery {
    digest: String,
}

async fn v2_ping() -> StatusCode {
    StatusCode::OK
}

async fn head_blob(
    State(st): State<Arc<MockOciState>>,
    Path((_ns, _repo, digest)): Path<(String, String, String)>,
) -> StatusCode {
    if st.blobs.read().unwrap().contains_key(&digest) {
        StatusCode::OK
    } else {
        StatusCode::NOT_FOUND
    }
}

async fn get_blob(
    State(st): State<Arc<MockOciState>>,
    Path((_ns, _repo, digest)): Path<(String, String, String)>,
) -> Response {
    match st.blobs.read().unwrap().get(&digest) {
        Some(data) => (StatusCode::OK, data.clone()).into_response(),
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

async fn start_upload(Path((ns, repo)): Path<(String, String)>) -> Response {
    Response::builder()
        .status(StatusCode::ACCEPTED)
        .header("location", format!("/v2/{ns}/{repo}/blobs/uploads/upload-1"))
        .body(axum::body::Body::empty())
        .unwrap()
}

async fn finish_upload(
    State(st): State<Arc<MockOciState>>,
    Query(q): Query<DigestQuery>,
    body: Bytes,
) -> StatusCode {
    st.blobs.write().unwrap().insert(q.digest, body.to_vec());
    StatusCode::CREATED
}

async fn put_manifest(
    State(st): State<Arc<MockOciState>>,
    Path((_ns, _repo, reference)): Path<(String, String, String)>,
    headers: HeaderMap,
    body: Bytes,
) -> StatusCode {
    let ct = headers
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/vnd.oci.image.manifest.v1+json")
        .to_string();
    st.manifests
        .write()
        .unwrap()
        .insert(reference, (ct, body.to_vec()));
    StatusCode::CREATED
}

async fn get_manifest(
    State(st): State<Arc<MockOciState>>,
    Path((_ns, _repo, reference)): Path<(String, String, String)>,
) -> Response {
    match st.manifests.read().unwrap().get(&reference) {
        Some((ct, data)) => Response::builder()
            .status(StatusCode::OK)
            .header("content-type", ct.as_str())
            .body(axum::body::Body::from(data.clone()))
            .unwrap(),
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

#[tokio::test]
async fn multi_arch_oci_push_and_pull_roundtrip() {
    let state = Arc::new(MockOciState::default());
    let app = Router::new()
        .route("/v2/", get(v2_ping))
        .route("/v2/{ns}/{repo}/blobs/{digest}", head(head_blob).get(get_blob))
        .route("/v2/{ns}/{repo}/blobs/uploads/", post(start_upload))
        .route("/v2/{ns}/{repo}/blobs/uploads/upload-1", put(finish_upload))
        .route(
            "/v2/{ns}/{repo}/manifests/{reference}",
            put(put_manifest).get(get_manifest),
        )
        .with_state(state);

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    // Store A: import two platform-specific bare-metal VM images
    let dir_a = tempfile::tempdir().unwrap();
    let store_a = Store::open(dir_a.path().join("store")).unwrap();
    let fixtures = dir_a.path().join("fixtures");
    fs::create_dir_all(&fixtures).unwrap();

    let arm_kernel = fixtures.join("qwen3-arm64.bin");
    let arm_weights = fixtures.join("qwen3-q4m3.bin");
    fs::write(&arm_kernel, b"ARM64_EL1_KERNEL_BYTES").unwrap();
    fs::write(&arm_weights, b"Q4M3_APPLE_SILICON_WEIGHTS").unwrap();

    let x86_kernel = fixtures.join("qwen3-amd64.bin");
    let x86_weights = fixtures.join("qwen3-kvm.gguf");
    fs::write(&x86_kernel, b"X86_64_KVM_KERNEL_BYTES").unwrap();
    fs::write(&x86_weights, b"X86_KVM_GGUF_WEIGHTS").unwrap();

    store_a
        .import_local(&ImportRequest {
            reference: "local/qwen3:darwin".into(),
            kernel_path: Some(arm_kernel),
            weights_path: arm_weights,
            speculator_path: None,
            ple_path: None,
            tokenizer_path: None,
            config: VmConfig {
                platform: Platform::parse("darwin/arm64/hvf-metal").unwrap(),
                quant: "q4m3".into(),
                ..VmConfig::default()
            },
        })
        .unwrap();

    store_a
        .import_local(&ImportRequest {
            reference: "local/qwen3:linux".into(),
            kernel_path: Some(x86_kernel),
            weights_path: x86_weights,
            speculator_path: None,
            ple_path: None,
            tokenizer_path: None,
            config: VmConfig {
                platform: Platform::parse("linux/amd64/kvm").unwrap(),
                quant: "q8_0".into(),
                ..VmConfig::default()
            },
        })
        .unwrap();

    // Push darwin/arm64 first, then push linux/amd64 with merge=true into the same tag
    let client = RegistryClient::new().unwrap();
    let dest = format!("oci://{addr}/runbare/qwen3:v1");
    let push_arm = client
        .push(
            &store_a,
            &PushRequest {
                sources: vec!["local/qwen3:darwin".into()],
                destination: dest.clone(),
                merge: true,
                readme: None,
            },
        )
        .await
        .unwrap();
    assert_eq!(push_arm.manifests_pushed, 1);
    assert_eq!(push_arm.blobs_uploaded, 3);

    let push_x86 = client
        .push(
            &store_a,
            &PushRequest {
                sources: vec!["local/qwen3:linux".into()],
                destination: dest.clone(),
                merge: true,
                readme: None,
            },
        )
        .await
        .unwrap();
    assert_eq!(push_x86.manifests_pushed, 1);
    assert_eq!(push_x86.blobs_uploaded, 3);

    // Store B: pull darwin/arm64 from the multi-arch index
    let dir_b = tempfile::tempdir().unwrap();
    let store_b = Store::open(dir_b.path()).unwrap();
    let rec_arm = client
        .pull(
            &store_b,
            &PullRequest {
                reference: dest.clone(),
                platform: Some("darwin/arm64".into()),
                kernel_path: None,
                model_arch: None,
            },
        )
        .await
        .unwrap();
    assert_eq!(rec_arm.platform.os, "darwin");
    assert_eq!(rec_arm.quant, "q4m3");
    let (_, m_arm, _) = store_b.load_manifest_and_config(&dest).unwrap();
    let k_arm = fs::read(
        store_b
            .blob_path(&m_arm.layer_by_role(roles::KERNEL).unwrap().digest)
            .unwrap(),
    )
    .unwrap();
    assert_eq!(k_arm, b"ARM64_EL1_KERNEL_BYTES");

    // Store C: pull linux/amd64 from the exact same multi-arch index
    let dir_c = tempfile::tempdir().unwrap();
    let store_c = Store::open(dir_c.path()).unwrap();
    let rec_x86 = client
        .pull(
            &store_c,
            &PullRequest {
                reference: dest.clone(),
                platform: Some("linux/amd64".into()),
                kernel_path: None,
                model_arch: None,
            },
        )
        .await
        .unwrap();
    assert_eq!(rec_x86.platform.os, "linux");
    assert_eq!(rec_x86.quant, "q8_0");
    let (_, m_x86, _) = store_c.load_manifest_and_config(&dest).unwrap();
    let k_x86 = fs::read(
        store_c
            .blob_path(&m_x86.layer_by_role(roles::KERNEL).unwrap().digest)
            .unwrap(),
    )
    .unwrap();
    assert_eq!(k_x86, b"X86_64_KVM_KERNEL_BYTES");
}
