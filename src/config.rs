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
    pub http: Option<bool>,
    pub http_path: Option<String>,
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
            || self.http.is_some()
            || self.http_path.is_some()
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
    // As in a `clickhouse://` URL: port 8123 is HTTP, and port 8443 HTTPS.
    let http = args.http.unwrap_or(matches!(args.port, Some(8123 | 8443)));
    let secure = args.secure.unwrap_or(http && args.port == Some(8443));
    cfg.port = args.port.unwrap_or(match (http, secure) {
        (false, false) => 9000,
        (false, true) => 9440,
        (true, false) => 8123,
        (true, true) => 8443,
    });
    cfg.http = http;
    if let Some(v) = args.http_path {
        if !http && !v.is_empty() {
            return Err(usage("http_path is for HTTP"));
        }
        cfg.http_path = v;
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn args<'py>() -> Args<'py> {
        Args {
            host: None,
            port: None,
            username: None,
            password: None,
            database: None,
            secure: None,
            http: None,
            http_path: None,
            ca_cert: None,
            server_name: None,
            compression: None,
            settings: None,
            connect_timeout: None,
            query_timeout: None,
        }
    }

    #[test]
    fn the_port_says_http_or_native() {
        // port, secure, http: the port, whether HTTP, whether TLS
        let cases = [
            ((None, None, None), (9000, false, false)),
            ((None, Some(true), None), (9440, false, true)),
            ((Some(8123), None, None), (8123, true, false)),
            ((Some(8443), None, None), (8443, true, true)),
            ((Some(8443), Some(false), None), (8443, true, false)),
            ((Some(8123), None, Some(false)), (8123, false, false)),
            ((Some(8443), None, Some(false)), (8443, false, false)),
            ((Some(80), None, Some(true)), (80, true, false)),
            ((None, None, Some(true)), (8123, true, false)),
            ((None, Some(true), Some(true)), (8443, true, true)),
        ];
        for ((port, secure, http), want) in cases {
            let cfg = build(
                None,
                Args {
                    port,
                    secure,
                    http,
                    ..args()
                },
            )
            .unwrap();
            assert_eq!((cfg.port, cfg.http, cfg.tls.is_some()), want, "{port:?}");
        }
    }
}
