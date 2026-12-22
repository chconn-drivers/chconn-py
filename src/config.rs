//! A `chconn::Config` from the `Client` arguments.

use std::time::Duration;

use chconn::{Compression, Config, TlsConfig, TlsRoots};
use pyo3::prelude::*;
use pyo3::types::PyMapping;

use crate::errors::{to_py, usage};

/// The connection keyword arguments of `Client`; `None` when not given.
pub struct Args<'py> {
    pub host: Option<String>,
    pub port: Option<u16>,
    pub username: Option<String>,
    pub password: Option<String>,
    pub database: Option<String>,
    pub secure: Option<bool>,
    pub ca_cert: Option<String>,
    pub server_name: Option<String>,
    pub compression: Option<String>,
    pub settings: Option<Bound<'py, PyMapping>>,
    pub connect_timeout: Option<f64>,
    pub query_timeout: Option<f64>,
}

impl Args<'_> {
    fn any_given(&self) -> bool {
        self.host.is_some()
            || self.port.is_some()
            || self.username.is_some()
            || self.password.is_some()
            || self.database.is_some()
            || self.secure.is_some()
            || self.ca_cert.is_some()
            || self.server_name.is_some()
            || self.compression.is_some()
            || self.settings.is_some()
            || self.connect_timeout.is_some()
            || self.query_timeout.is_some()
    }
}

/// The config from `url`, or else from `args`. Both is a `UsageError`.
pub fn build(url: Option<&str>, args: Args<'_>) -> PyResult<Config> {
    if let Some(url) = url {
        if args.any_given() {
            return Err(usage(
                "pass either a URL or connection keyword arguments, not both",
            ));
        }
        return Config::from_url(url).map_err(to_py);
    }
    let mut cfg = Config::default();
    if let Some(v) = args.host {
        cfg.host = v;
    }
    let secure = args.secure == Some(true);
    cfg.port = args.port.unwrap_or(if secure { 9440 } else { 9000 });
    if let Some(v) = args.username {
        cfg.user = v;
    }
    if let Some(v) = args.password {
        cfg.password = v;
    }
    if let Some(v) = args.database {
        cfg.database = v;
    }
    if let Some(s) = &args.settings {
        cfg.settings = pairs(s)?;
    }
    if let Some(v) = args.connect_timeout {
        cfg.connect_timeout = duration(v, "connect_timeout")?;
    }
    if let Some(v) = args.query_timeout {
        cfg.query_timeout = Some(duration(v, "query_timeout")?);
    }
    cfg.compression = match args.compression.as_deref() {
        None | Some("none") => Compression::None,
        Some("lz4") => Compression::Lz4,
        Some("zstd") => Compression::Zstd { level: 1 },
        Some(v) => {
            return Err(usage(format!(
                "compression must be None, 'none', 'lz4' or 'zstd', got {v:?}"
            )));
        }
    };
    if secure {
        let mut tls = TlsConfig::default();
        tls.server_name = args.server_name;
        if let Some(path) = args.ca_cert {
            let pem = std::fs::read(&path)
                .map_err(|e| usage(format!("cannot read ca_cert {path:?}: {e}")))?;
            tls.roots = TlsRoots::Pem(pem);
        }
        cfg.tls = Some(tls);
    } else if args.ca_cert.is_some() || args.server_name.is_some() {
        return Err(usage("ca_cert and server_name need secure=True"));
    }
    Ok(cfg)
}

/// A timeout in seconds.
pub fn duration(secs: f64, what: &str) -> PyResult<Duration> {
    Duration::try_from_secs_f64(secs)
        .map_err(|_| usage(format!("{what} must be a non-negative number of seconds")))
}

/// A dict's items as ClickHouse text.
pub fn pairs(d: &Bound<'_, PyMapping>) -> PyResult<Vec<(String, String)>> {
    d.items()?
        .iter()
        .map(|kv| {
            let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = kv.extract()?;
            Ok((k.str()?.to_string(), text(&v)?))
        })
        .collect()
}

/// A setting or parameter value as ClickHouse text.
fn text(v: &Bound<'_, PyAny>) -> PyResult<String> {
    if let Ok(b) = v.cast::<pyo3::types::PyBool>() {
        return Ok(if b.is_true() { "true" } else { "false" }.into());
    }
    Ok(v.str()?.to_string())
}
