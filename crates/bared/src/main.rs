#[tokio::main]
async fn main() -> anyhow::Result<()> {
    bared::run(None).await
}
