//! `rworker catalog` subcommand printing available OpenAI Responses models as JSON.

use std::io::{self, Write};

use anyhow::{Context, Result};
use rworker_core::{build_catalog, extract_default_extra_models, RuntimeOverrides};

use crate::CatalogArgs;

pub fn run_catalog(_args: CatalogArgs) -> Result<()> {
    let extras = extract_default_extra_models(None);
    let catalog = build_catalog(&RuntimeOverrides::default(), &extras);
    let mut bytes =
        serde_json::to_vec_pretty(&catalog).context("failed to serialize catalog")?;
    bytes.push(b'\n');

    let mut stdout = io::stdout().lock();
    match stdout.write_all(&bytes).and_then(|()| stdout.flush()) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == io::ErrorKind::BrokenPipe => Ok(()),
        Err(err) => Err(err).context("failed to write catalog to stdout"),
    }
}
