//! `rworker catalog` subcommand printing available OpenAI Responses models as JSON.

use std::io::{self, Write};

use anyhow::{Context, Result};
use rworker_core::{build_catalog, extract_default_extra_models, RuntimeOverrides};

use crate::CatalogArgs;

pub fn run_catalog(_args: CatalogArgs) -> Result<()> {
    let extras = extract_default_extra_models(None);
    let catalog = build_catalog(&RuntimeOverrides::default(), &extras);
    let mut stdout = io::stdout().lock();
    serde_json::to_writer_pretty(&mut stdout, &catalog).context("failed to serialize catalog")?;
    stdout.write_all(b"\n")?;
    stdout.flush()?;
    Ok(())
}
