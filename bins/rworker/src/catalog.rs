//! `rworker catalog` subcommand printing the resolved model catalog as JSON.

use std::io::{self, Write};

use anyhow::{Context, Result};
use rworker_core::{build_catalog, extract_default_extra_models, RuntimeOverrides};
use rworker_wire::default_config_file;

use crate::CatalogArgs;

pub fn run_catalog(args: CatalogArgs) -> Result<()> {
    let config_file = args.config.unwrap_or_else(default_config_file);
    let overrides = RuntimeOverrides {
        config_file: Some(config_file),
        ..RuntimeOverrides::default()
    };
    let extras = extract_default_extra_models(None);
    let catalog = build_catalog(&overrides, &extras)?;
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
