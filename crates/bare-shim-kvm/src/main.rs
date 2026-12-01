use anyhow::{Context, Result};
use axum::{Json, Router, routing::post};
use bare_spec::{Platform, ShimBundleSpec};
use clap::Parser;
use serde_json::{Value, json};
use std::fs;
use std::path::PathBuf;
use tokio::net::TcpListener;

#[derive(Debug, Parser)]
#[command(
    name = "bare-shim-kvm",
    about = "Linux /dev/kvm bare-metal micro-VM shim for bared (https://github.com/tlpinney/runbare)"
)]
struct Args {
    /// Path to ShimBundleSpec JSON file
    #[arg(long)]
    bundle: PathBuf,
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let raw = fs::read(&args.bundle)
        .with_context(|| format!("failed to read bundle {}", args.bundle.display()))?;
    let spec: ShimBundleSpec = serde_json::from_slice(&raw)?;

    let kernel_path = spec
        .kernel_path
        .as_ref()
        .context("bare-shim-kvm requires a kernel layer in the image")?;
    let kernel_bytes = fs::read(kernel_path)
        .with_context(|| format!("failed to read kernel {}", kernel_path.display()))?;
    let weights_bytes = fs::read(&spec.weights_path)
        .with_context(|| format!("failed to read weights {}", spec.weights_path.display()))?;

    let boot_output = run_kvm_guest(&kernel_bytes, &weights_bytes)?;
    let host_platform = Platform::current();

    println!(
        "[bare-shim-kvm] booted vm={} image={} host={} kernel_bytes={} weights_bytes={} guest_out={:?} listen={}:{}",
        spec.id,
        spec.image_ref,
        host_platform,
        kernel_bytes.len(),
        weights_bytes.len(),
        boot_output,
        spec.listen_host,
        spec.listen_port
    );

    let vm_id = spec.id.clone();
    let image_ref = spec.image_ref.clone();
    let platform_str = host_platform.to_string();

    let app = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(req): Json<Value>| {
            let vm_id = vm_id.clone();
            let image_ref = image_ref.clone();
            let platform_str = platform_str.clone();
            let boot_output = boot_output.clone();
            async move {
                let model = req
                    .get("model")
                    .and_then(|v| v.as_str())
                    .unwrap_or(&image_ref);
                Json(json!({
                    "id": format!("chatcmpl-{vm_id}"),
                    "object": "chat.completion",
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": boot_output
                        },
                        "finish_reason": "stop"
                    }],
                    "runbare": {
                        "vm_id": vm_id,
                        "platform": platform_str,
                        "hypervisor": "kvm"
                    }
                }))
            }
        }),
    );

    let addr = format!("{}:{}", spec.listen_host, spec.listen_port);
    let listener = TcpListener::bind(&addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn run_kvm_guest(kernel: &[u8], weights: &[u8]) -> Result<String> {
    use anyhow::bail;
    use kvm_bindings::kvm_userspace_memory_region;
    use kvm_ioctls::{Kvm, VcpuExit};
    use std::ptr;

    const GUEST_MEM_SIZE: usize = 4 * 1024 * 1024; // 4 MiB flat guest RAM
    const KERNEL_GPA: usize = 0x1000;
    const WEIGHTS_GPA: usize = 0x2000;

    if KERNEL_GPA + kernel.len() > WEIGHTS_GPA {
        bail!("kernel ({} bytes) overlaps weights load address", kernel.len());
    }
    if WEIGHTS_GPA + weights.len() + 1 > GUEST_MEM_SIZE {
        bail!("weights ({} bytes) exceed initial guest RAM", weights.len());
    }

    let kvm = Kvm::new().context("failed to open /dev/kvm")?;
    let vm = kvm.create_vm().context("KVM_CREATE_VM failed")?;

    // Page-aligned anonymous guest RAM
    let mem_ptr = unsafe {
        libc::mmap(
            ptr::null_mut(),
            GUEST_MEM_SIZE,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_ANONYMOUS | libc::MAP_SHARED | libc::MAP_NORESERVE,
            -1,
            0,
        )
    };
    if mem_ptr == libc::MAP_FAILED {
        bail!("mmap failed for guest RAM");
    }

    // Load raw bare-metal kernel at GPA 0x1000 and weights at GPA 0x2000 (NUL-terminated)
    unsafe {
        let guest = std::slice::from_raw_parts_mut(mem_ptr as *mut u8, GUEST_MEM_SIZE);
        guest[KERNEL_GPA..KERNEL_GPA + kernel.len()].copy_from_slice(kernel);
        guest[WEIGHTS_GPA..WEIGHTS_GPA + weights.len()].copy_from_slice(weights);
        guest[WEIGHTS_GPA + weights.len()] = 0;

        let region = kvm_userspace_memory_region {
            slot: 0,
            guest_phys_addr: 0,
            memory_size: GUEST_MEM_SIZE as u64,
            userspace_addr: mem_ptr as u64,
            flags: 0,
        };
        vm.set_user_memory_region(region)
            .context("KVM_SET_USER_MEMORY_REGION failed")?;
    }

    let mut vcpu = vm.create_vcpu(0).context("KVM_CREATE_VCPU failed")?;

    // Configure flat real-mode segments (CS=0, DS=0, ES=0, SS=0)
    let mut sregs = vcpu.get_sregs().context("KVM_GET_SREGS failed")?;
    sregs.cs.base = 0;
    sregs.cs.selector = 0;
    sregs.ds.base = 0;
    sregs.ds.selector = 0;
    sregs.es.base = 0;
    sregs.es.selector = 0;
    sregs.ss.base = 0;
    sregs.ss.selector = 0;
    vcpu.set_sregs(&sregs).context("KVM_SET_SREGS failed")?;

    let mut regs = vcpu.get_regs().context("KVM_GET_REGS failed")?;
    regs.rip = KERNEL_GPA as u64;
    regs.rsp = (GUEST_MEM_SIZE - 0x1000) as u64;
    regs.rflags = 2;
    vcpu.set_regs(&regs).context("KVM_SET_REGS failed")?;

    let mut serial_out = Vec::new();
    let mut steps = 0usize;
    loop {
        steps += 1;
        if steps > 100_000 {
            unsafe { libc::munmap(mem_ptr, GUEST_MEM_SIZE) };
            bail!("KVM guest exceeded maximum VM-exit step budget");
        }
        match vcpu.run().context("KVM_RUN failed")? {
            VcpuExit::IoOut(0x3f8, data) => {
                serial_out.extend_from_slice(data);
            }
            VcpuExit::Hlt => break,
            VcpuExit::Shutdown => break,
            other => {
                unsafe { libc::munmap(mem_ptr, GUEST_MEM_SIZE) };
                bail!("unexpected KVM vCPU exit: {other:?}");
            }
        }
    }

    unsafe { libc::munmap(mem_ptr, GUEST_MEM_SIZE) };
    Ok(String::from_utf8_lossy(&serial_out).into_owned())
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn run_kvm_guest(_kernel: &[u8], _weights: &[u8]) -> Result<String> {
    anyhow::bail!(
        "bare-shim-kvm live vCPU execution is currently implemented for linux/x86_64 (current host: {})",
        Platform::current()
    )
}
