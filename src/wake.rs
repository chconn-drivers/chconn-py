//! How a finished wait wakes an event loop: with a byte into a socket the loop
//! reads, not with the GIL. A loop that is busy with short steps gives the GIL
//! up and takes it back before a waiting thread gets it, for seconds.

use pyo3::prelude::*;

/// What `notify` does once a wait is done.
pub enum Done {
    /// Wakes the loop of this waker for its wait of this number.
    #[cfg(unix)]
    Wake(std::sync::Arc<socket::Inner>, u64),
    /// Calls a function, with the GIL.
    Call(Py<PyAny>),
}

impl Done {
    /// Whether both are of one wait.
    pub fn same(&self, other: &Done) -> bool {
        match (self, other) {
            #[cfg(unix)]
            (Done::Wake(a, n), Done::Wake(b, m)) => std::sync::Arc::ptr_eq(a, b) && n == m,
            (Done::Call(f), Done::Call(g)) => f.is(g),
            #[cfg(unix)]
            _ => false,
        }
    }
}

/// A pair of a [`Waker`] and a number, or a function.
impl<'a, 'py> FromPyObject<'a, 'py> for Done {
    type Error = PyErr;

    fn extract(o: Borrowed<'a, 'py, PyAny>) -> PyResult<Done> {
        #[cfg(unix)]
        if o.is_instance_of::<pyo3::types::PyTuple>() {
            let (w, n) = o.extract::<(PyRef<'_, socket::Waker>, u64)>()?;
            return Ok(Done::Wake(w.0.clone(), n));
        }
        Ok(Done::Call(o.to_owned().unbind()))
    }
}

#[cfg(unix)]
pub mod socket {
    use std::io::{ErrorKind, Read, Write};
    use std::os::fd::AsRawFd;
    use std::os::unix::net::UnixStream;
    use std::sync::{Arc, Mutex, PoisonError};

    use pyo3::prelude::*;

    use crate::runtime::generation;

    /// Shared with the waits under way, which may outlive the loop: the
    /// sockets are closed after the last of them, so that none writes to a
    /// file that got the same number. It holds no Python object: the loop
    /// would never be collected.
    pub struct Inner {
        rx: UnixStream,
        tx: UnixStream,
        /// The numbers of the waits done since the loop last asked.
        done: Mutex<Vec<u64>>,
        /// The fork generation it was made under.
        generation: u64,
    }

    impl Inner {
        /// Wakes the loop for wait `n`; without the GIL.
        pub fn wake(&self, n: u64) {
            // Before the byte: the loop reads the bytes before the numbers, so
            // a number it misses has its byte still to come.
            self.done
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(n);
            // Full, the loop has bytes to read, which wake it as well.
            while let Err(e) = (&self.tx).write(&[1]) {
                if e.kind() != ErrorKind::Interrupted {
                    break;
                }
            }
        }
    }

    /// What wakes one event loop, which waits for `fileno()` to be readable.
    #[pyclass(module = "chconn", name = "_Waker", frozen)]
    pub struct Waker(pub Arc<Inner>);

    #[pymethods]
    impl Waker {
        #[new]
        fn new() -> PyResult<Waker> {
            let (rx, tx) = UnixStream::pair()?;
            rx.set_nonblocking(true)?;
            tx.set_nonblocking(true)?;
            Ok(Waker(Arc::new(Inner {
                rx,
                tx,
                done: Mutex::default(),
                generation: generation(),
            })))
        }

        fn fileno(&self) -> i32 {
            self.0.rx.as_raw_fd()
        }

        /// The numbers of the waits done since the last call. None in a forked
        /// child: the bytes are for the parent, which shares the socket.
        fn take(&self) -> Vec<u64> {
            if self.0.generation != generation() {
                return Vec::new();
            }
            let mut buf = [0; 256];
            loop {
                match (&self.0.rx).read(&mut buf) {
                    Ok(n) if n == buf.len() => {}
                    Err(e) if e.kind() == ErrorKind::Interrupted => {}
                    // Empty; if not, the loop calls again.
                    _ => break,
                }
            }
            std::mem::take(&mut *self.0.done.lock().unwrap_or_else(PoisonError::into_inner))
        }
    }
}
