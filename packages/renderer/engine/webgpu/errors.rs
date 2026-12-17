//! WebGPU error semantics on top of wgpu's uncaptured-error handler.
//!
//! wgpu's own error scopes are thread-local guards; the WebGPU API needs a stack
//! per device that JavaScript pushes and pops. Every wgpu error is routed here: the
//! innermost scope with a matching filter keeps the first error, everything else is
//! delivered to JavaScript as an `uncapturederror` event through a weak
//! thread-safe function (it never keeps the Node.js event loop alive).

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use napi::Status;
use napi::threadsafe_function::{ThreadsafeFunction, ThreadsafeFunctionCallMode};

pub(super) type EventCallback = ThreadsafeFunction<String, (), String, Status, false, true>;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum ErrorKind {
    Validation,
    OutOfMemory,
    Internal,
}

impl ErrorKind {
    pub fn parse(filter: &str) -> Option<Self> {
        match filter {
            "validation" => Some(Self::Validation),
            "out-of-memory" => Some(Self::OutOfMemory),
            "internal" => Some(Self::Internal),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Validation => "validation",
            Self::OutOfMemory => "out-of-memory",
            Self::Internal => "internal",
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct GpuError {
    pub kind: ErrorKind,
    pub message: String,
}

impl GpuError {
    pub fn to_json(&self) -> String {
        serde_json::json!({ "kind": self.kind.name(), "message": self.message }).to_string()
    }
}

struct Scope {
    filter: ErrorKind,
    error: Option<GpuError>,
}

pub(super) struct ErrorSink {
    scopes: Mutex<Vec<Scope>>,
    events: Mutex<Option<EventCallback>>,
    lost: AtomicBool,
}

impl ErrorSink {
    pub fn new(events: Option<EventCallback>) -> Self {
        Self {
            scopes: Mutex::new(Vec::new()),
            events: Mutex::new(events),
            lost: AtomicBool::new(false),
        }
    }

    pub fn report(&self, kind: ErrorKind, message: String) {
        if self.lost.load(Ordering::Acquire) {
            return;
        }
        {
            let mut scopes = self.scopes.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(scope) = scopes.iter_mut().rev().find(|scope| scope.filter == kind) {
                if scope.error.is_none() {
                    scope.error = Some(GpuError { kind, message });
                }
                return;
            }
        }
        let payload = serde_json::json!({
            "type": "error",
            "kind": kind.name(),
            "message": message,
        });
        self.emit(payload.to_string());
    }

    pub fn validation(&self, message: impl Into<String>) {
        self.report(ErrorKind::Validation, message.into());
    }

    pub fn report_wgpu(&self, error: wgpu::Error) {
        let kind = match &error {
            wgpu::Error::OutOfMemory { .. } => ErrorKind::OutOfMemory,
            wgpu::Error::Validation { .. } => ErrorKind::Validation,
            wgpu::Error::Internal { .. } => ErrorKind::Internal,
        };
        self.report(kind, error.to_string());
    }

    pub fn push(&self, filter: ErrorKind) {
        self.scopes
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(Scope {
                filter,
                error: None,
            });
    }

    /// `Err` when the stack is empty (JavaScript rejects with `OperationError`).
    pub fn pop(&self) -> Result<Option<GpuError>, ()> {
        let mut scopes = self.scopes.lock().unwrap_or_else(|p| p.into_inner());
        scopes.pop().map(|scope| scope.error).ok_or(())
    }

    pub fn mark_lost(&self, reason: &str, message: &str) {
        if self.lost.swap(true, Ordering::AcqRel) {
            return;
        }
        let payload = serde_json::json!({
            "type": "lost",
            "reason": reason,
            "message": message,
        });
        self.emit(payload.to_string());
    }

    pub fn clear_events(&self) {
        self.events.lock().unwrap_or_else(|p| p.into_inner()).take();
    }

    fn emit(&self, payload: String) {
        let events = self.events.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(callback) = events.as_ref() {
            let _ = callback.call(payload, ThreadsafeFunctionCallMode::NonBlocking);
        }
    }
}
