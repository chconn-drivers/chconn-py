//! The process-wide tokio runtime, and the sync bridge that waits on it.

use std::future::Future;
use std::ptr;
use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering};
use std::time::Duration;

use pyo3::prelude::*;
use tokio::runtime::Runtime;

/// The longest a wait holds off Python signal handling.
pub const SLICE: Duration = Duration::from_millis(100);

/// The current runtime; null until first use and after a fork.
static RT: AtomicPtr<Runtime> = AtomicPtr::new(ptr::null_mut());
/// Bumped in a forked child; a pool built under an older one is stale.
static GENERATION: AtomicU64 = AtomicU64::new(0);

/// The runtime: created on first use with `min(4, cores)` workers, or
/// `CHCONN_THREADS`.
pub fn rt() -> &'static Runtime {
    let p = RT.load(Ordering::Acquire);
    if !p.is_null() {
        // SAFETY: a published runtime is leaked, never freed.
        return unsafe { &*p };
    }
    let new = Box::into_raw(Box::new(build()));
    match RT.compare_exchange(ptr::null_mut(), new, Ordering::AcqRel, Ordering::Acquire) {
        // SAFETY: just published; never freed.
        Ok(_) => unsafe { &*new },
        Err(won) => {
            // SAFETY: `new` was never published; `won` is never freed.
            drop(unsafe { Box::from_raw(new) });
            unsafe { &*won }
        }
    }
}

fn build() -> Runtime {
    let threads = std::env::var("CHCONN_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or_else(|| {
            let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
            cores.min(4)
        });
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(threads)
        .thread_name("chconn")
        .enable_all()
        .build()
        .expect("build the tokio runtime")
}

/// The fork generation: a pool built under another one belongs to the parent.
pub fn generation() -> u64 {
    GENERATION.load(Ordering::Acquire)
}

/// Runs in a forked child. Its runtime's threads did not survive the fork,
/// so the runtime is leaked, not dropped (dropping would join them), and the
/// next `rt()` builds a new one.
#[pyfunction]
pub fn _after_fork_in_child() {
    RT.store(ptr::null_mut(), Ordering::Release);
    GENERATION.fetch_add(1, Ordering::AcqRel);
}

/// Runs `fut` to its end on the runtime, waiting with the GIL released in
/// slices of at most `SLICE` and checking signals between them. A signal
/// handler's exception (`KeyboardInterrupt`, say) drops `fut`.
pub fn block_on_interruptible<F: Future + Send>(py: Python<'_>, fut: F) -> PyResult<F::Output>
where
    F::Output: Send,
{
    let mut fut = Box::pin(fut);
    loop {
        let slice =
            py.detach(|| rt().block_on(async { tokio::time::timeout(SLICE, fut.as_mut()).await }));
        if let Ok(v) = slice {
            return Ok(v);
        }
        py.check_signals()?;
    }
}
