//! Phase 6.2 Persistent Warm-VRAM Worker Daemon client (`src/daemon.rs`).
//!
//! Manages a long-lived `scripts/worker_daemon.py` subprocess communicating over `stdin`/`stdout`
//! JSON-Lines (`NDJSON`) so `FLUX.2`, `BiRefNet`, and `Hunyuan3D-2` remain warm in GPU/unified
//! memory across consecutive Stage 1 / Stage 2 runs (especially multi-asset Game Idea Packs),
//! while streaming real-time `[PROGRESS]` / `tqdm` updates over `stderr` and supporting instant
//! process-group cancellation.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::pipeline::PipelineCancelHandle;
use crate::progress::{StreamSegment, read_progress_and_lines};
use crate::state::{AppEvent, LogLevel};

/// Errors returned by [`WarmWorkerManager`].
#[derive(Debug, Error)]
pub enum DaemonError {
    #[error("Failed to spawn or communicate with warm worker daemon: {0}")]
    Io(String),
    #[error("Warm worker daemon returned error: {0}")]
    Remote(String),
    #[error("Cancelled")]
    Cancelled,
}

/// Stage 1 (`image_gen`) JSON request sent to `scripts/worker_daemon.py`.
#[derive(Debug, Clone, Serialize)]
pub struct WarmImageGenRequest<'a> {
    pub op: &'static str,
    pub prompt: &'a str,
    pub output: &'a Path,
    pub raw_output: Option<&'a Path>,
    pub model_id: &'a str,
    pub steps: u32,
    pub guidance_scale: f32,
    pub seed: u64,
    pub no_pose_wrapper: bool,
    pub seamless: &'a str,
    pub skip_isolation: bool,
}

/// Stage 2 (`image_to_3d`) JSON request sent to `scripts/worker_daemon.py`.
#[derive(Debug, Clone, Serialize)]
pub struct WarmImageTo3DRequest<'a> {
    pub op: &'static str,
    pub input: &'a Path,
    pub output: &'a Path,
}

/// Parsed JSON reply from `scripts/worker_daemon.py`.
#[derive(Debug, Clone, Deserialize)]
pub struct WarmDaemonReply {
    #[serde(default)]
    pub ok: bool,
    #[serde(default)]
    pub pid: u32,
    #[serde(default)]
    pub output: Option<String>,
    #[serde(default)]
    pub warm_hit: bool,
    #[serde(default)]
    pub unloaded: usize,
    #[serde(default)]
    pub loaded_models: Vec<String>,
    #[serde(default)]
    pub error: Option<String>,
}

type EventHook = (Sender<AppEvent>, Arc<dyn Fn() + Send + Sync>);

struct EventSinkSlot {
    active: Mutex<Option<EventHook>>,
}

impl EventSinkSlot {
    fn new() -> Self {
        Self {
            active: Mutex::new(None),
        }
    }

    fn emit(&self, evt: AppEvent) {
        if let Ok(guard) = self.active.lock()
            && let Some((ref tx, ref wake)) = *guard
        {
            let _ = tx.send(evt);
            wake();
        }
    }
}

fn worker_scripts_mtime(script_path: &Path) -> Option<std::time::SystemTime> {
    let mut latest = std::fs::metadata(script_path)
        .and_then(|m| m.modified())
        .ok();
    if let Some(dir) = script_path.parent() {
        for sibling in ["image_creator.py", "image_to_3d.py", "memory_utils.py"] {
            if let Ok(mtime) = std::fs::metadata(dir.join(sibling)).and_then(|m| m.modified()) {
                latest = Some(match latest {
                    Some(prev) => prev.max(mtime),
                    None => mtime,
                });
            }
        }
    }
    latest
}

struct RunningDaemon {
    child: Child,
    stdin: ChildStdin,
    reply_rx: Receiver<Result<String, String>>,
    sink: Arc<EventSinkSlot>,
    python_bin: PathBuf,
    script_path: PathBuf,
    script_mtime: Option<std::time::SystemTime>,
    idle_timeout_secs: u64,
    pid: u32,
}

impl RunningDaemon {
    fn spawn(
        python_bin: &Path,
        script_path: &Path,
        idle_timeout_secs: u64,
    ) -> Result<Self, DaemonError> {
        let mut cmd = Command::new(python_bin);
        cmd.arg("-B")
            .arg("-u")
            .arg(script_path)
            .arg("--idle-timeout")
            .arg(idle_timeout_secs.to_string())
            .env("PYTHONUNBUFFERED", "1")
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .env("SAFETENSORS_FAST_GPU", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }

        let mut child = cmd.spawn().map_err(|e| {
            DaemonError::Io(format!(
                "Could not start '{}' with '{}': {e}",
                script_path.display(),
                python_bin.display()
            ))
        })?;
        let pid = child.id();
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| DaemonError::Io("Missing child stdin pipe".to_string()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| DaemonError::Io("Missing child stdout pipe".to_string()))?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| DaemonError::Io("Missing child stderr pipe".to_string()))?;

        // Background stdout JSON-line reader
        let (reply_tx, reply_rx) = mpsc::channel();
        thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            loop {
                let mut line = String::new();
                match reader.read_line(&mut line) {
                    Ok(0) => break,
                    Ok(_) => {
                        let trimmed = line.trim().to_string();
                        if !trimmed.is_empty() && reply_tx.send(Ok(trimmed)).is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        let _ = reply_tx.send(Err(e.to_string()));
                        break;
                    }
                }
            }
        });

        // Background stderr `[PROGRESS]` / `tqdm` / stage log forwarder
        let sink = Arc::new(EventSinkSlot::new());
        let sink_bg = Arc::clone(&sink);
        thread::spawn(move || {
            read_progress_and_lines(stderr, |seg| match seg {
                StreamSegment::Progress(m) => {
                    sink_bg.emit(AppEvent::StageProgress(m));
                }
                StreamSegment::Line(line) => {
                    let lower = line.to_ascii_lowercase();
                    let (level, msg) = if let Some(rest) = line.strip_prefix("[STAGE]") {
                        (LogLevel::Stage, rest.trim_start().to_string())
                    } else if let Some(rest) = line.strip_prefix("[WARN]") {
                        (LogLevel::Warn, rest.trim_start().to_string())
                    } else if let Some(rest) = line.strip_prefix("[INFO]") {
                        (LogLevel::Info, rest.trim_start().to_string())
                    } else if lower.starts_with("error:")
                        || lower.starts_with("traceback")
                        || lower.contains("runtimeerror:")
                        || lower.contains("valueerror:")
                        || lower.contains("typeerror:")
                        || lower.contains("cuda out of memory")
                        || lower.contains("hip out of memory")
                    {
                        (LogLevel::Error, line)
                    } else {
                        (LogLevel::Info, line)
                    };
                    sink_bg.emit(AppEvent::Log(level, msg));
                }
            });
        });

        let script_mtime = worker_scripts_mtime(script_path);

        Ok(Self {
            child,
            stdin,
            reply_rx,
            sink,
            python_bin: python_bin.to_path_buf(),
            script_path: script_path.to_path_buf(),
            script_mtime,
            idle_timeout_secs,
            pid,
        })
    }

    fn is_alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    fn force_kill_group(&mut self) {
        #[cfg(unix)]
        {
            unsafe extern "C" {
                fn kill(pid: i32, sig: i32) -> i32;
            }
            if self.pid > 0 {
                // SAFETY: `self.child` was spawned with `process_group(0)`, making `-pgid` its group.
                unsafe {
                    let _ = kill(-(self.pid as i32), 9);
                }
            }
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Cloneable thread-safe handle to the persistent warm-VRAM Python worker daemon.
#[derive(Clone, Default)]
pub struct WarmWorkerManager {
    inner: Arc<Mutex<Option<RunningDaemon>>>,
}

impl std::fmt::Debug for WarmWorkerManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WarmWorkerManager").finish()
    }
}

impl WarmWorkerManager {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the OS PID of the currently live warm daemon process, if running.
    pub fn active_pid(&self) -> Option<u32> {
        let mut guard = self.inner.lock().ok()?;
        let d = guard.as_mut()?;
        if d.is_alive() {
            Some(d.pid)
        } else {
            *guard = None;
            None
        }
    }

    /// Pings (or starts) the warm daemon, returning its `pid` and currently resident model IDs.
    pub fn ping(
        &self,
        python_bin: &Path,
        script_path: &Path,
        idle_timeout_secs: u64,
    ) -> Result<WarmDaemonReply, DaemonError> {
        let payload = serde_json::json!({"op": "ping"}).to_string();
        self.execute_raw_json(
            python_bin,
            script_path,
            idle_timeout_secs,
            &payload,
            None,
            None,
        )
    }

    /// Executes a Stage 1 `image_gen` request on the persistent warm worker.
    pub fn run_image_gen(
        &self,
        python_bin: &Path,
        script_path: &Path,
        idle_timeout_secs: u64,
        req: &WarmImageGenRequest<'_>,
        cancel: &PipelineCancelHandle,
        event_hook: EventHook,
    ) -> Result<WarmDaemonReply, DaemonError> {
        let payload = serde_json::to_string(req).map_err(|e| DaemonError::Io(e.to_string()))?;
        self.execute_raw_json(
            python_bin,
            script_path,
            idle_timeout_secs,
            &payload,
            Some(cancel),
            Some(event_hook),
        )
    }

    /// Executes a Stage 2 `image_to_3d` request on the persistent warm worker.
    pub fn run_image_to_3d(
        &self,
        python_bin: &Path,
        script_path: &Path,
        idle_timeout_secs: u64,
        req: &WarmImageTo3DRequest<'_>,
        cancel: &PipelineCancelHandle,
        event_hook: EventHook,
    ) -> Result<WarmDaemonReply, DaemonError> {
        let payload = serde_json::to_string(req).map_err(|e| DaemonError::Io(e.to_string()))?;
        self.execute_raw_json(
            python_bin,
            script_path,
            idle_timeout_secs,
            &payload,
            Some(cancel),
            Some(event_hook),
        )
    }

    /// Explicitly unloads cached VRAM weights inside the running daemon without killing Python.
    pub fn unload_vram(&self) -> Result<usize, DaemonError> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| DaemonError::Io("Poisoned daemon mutex".to_string()))?;
        let Some(daemon) = guard.as_mut() else {
            return Ok(0);
        };
        if !daemon.is_alive() {
            *guard = None;
            return Ok(0);
        }
        writeln!(daemon.stdin, "{{\"op\":\"unload\"}}")
            .and_then(|_| daemon.stdin.flush())
            .map_err(|e| DaemonError::Io(e.to_string()))?;
        match daemon.reply_rx.recv_timeout(Duration::from_secs(15)) {
            Ok(Ok(line)) => {
                let rep: WarmDaemonReply =
                    serde_json::from_str(&line).map_err(|e| DaemonError::Io(e.to_string()))?;
                Ok(rep.unloaded)
            }
            _ => {
                daemon.force_kill_group();
                *guard = None;
                Ok(0)
            }
        }
    }

    /// Gracefully shuts down the warm worker daemon (and force-kills its process group if needed).
    pub fn shutdown(&self) {
        if let Ok(mut guard) = self.inner.lock()
            && let Some(mut daemon) = guard.take()
        {
            if daemon.is_alive() {
                let _ = writeln!(daemon.stdin, "{{\"op\":\"shutdown\"}}");
                let _ = daemon.stdin.flush();
                let _ = daemon.reply_rx.recv_timeout(Duration::from_millis(400));
            }
            daemon.force_kill_group();
        }
    }

    fn execute_raw_json(
        &self,
        python_bin: &Path,
        script_path: &Path,
        idle_timeout_secs: u64,
        json_line: &str,
        cancel: Option<&PipelineCancelHandle>,
        event_hook: Option<EventHook>,
    ) -> Result<WarmDaemonReply, DaemonError> {
        if cancel.is_some_and(PipelineCancelHandle::is_cancelled) {
            return Err(DaemonError::Cancelled);
        }

        let mut guard = self
            .inner
            .lock()
            .map_err(|_| DaemonError::Io("Poisoned daemon mutex".to_string()))?;

        let current_mtime = worker_scripts_mtime(script_path);

        // Respawn if not running, exited, updated on disk, or configured with a different Python interpreter / script
        let needs_respawn = match guard.as_mut() {
            None => true,
            Some(d) => {
                !d.is_alive()
                    || d.python_bin != python_bin
                    || d.script_path != script_path
                    || d.script_mtime != current_mtime
                    || d.idle_timeout_secs != idle_timeout_secs
            }
        };
        if needs_respawn {
            if let Some(mut old) = guard.take() {
                old.force_kill_group();
            }
            *guard = Some(RunningDaemon::spawn(
                python_bin,
                script_path,
                idle_timeout_secs,
            )?);
        }

        let daemon = guard.as_mut().expect("daemon initialized");
        if let Ok(mut slot) = daemon.sink.active.lock() {
            *slot = event_hook;
        }

        if let Err(e) = writeln!(daemon.stdin, "{json_line}").and_then(|_| daemon.stdin.flush()) {
            daemon.force_kill_group();
            *guard = None;
            return Err(DaemonError::Io(format!(
                "Failed sending request to warm daemon: {e}"
            )));
        }

        let outcome = loop {
            if cancel.is_some_and(PipelineCancelHandle::is_cancelled) {
                break Err(DaemonError::Cancelled);
            }
            match daemon.reply_rx.recv_timeout(Duration::from_millis(35)) {
                Ok(Ok(line)) => {
                    let parsed: WarmDaemonReply = serde_json::from_str(&line).map_err(|e| {
                        DaemonError::Io(format!("Invalid JSON reply from warm daemon '{line}': {e}"))
                    })?;
                    if parsed.ok {
                        break Ok(parsed);
                    } else {
                        break Err(DaemonError::Remote(
                            parsed
                                .error
                                .unwrap_or_else(|| "Unknown daemon error".to_string()),
                        ));
                    }
                }
                Ok(Err(err)) => {
                    break Err(DaemonError::Io(format!(
                        "Warm daemon stdout error: {err}"
                    )));
                }
                Err(RecvTimeoutError::Timeout) => {
                    if !daemon.is_alive() {
                        break Err(DaemonError::Io(
                            "Warm worker daemon exited unexpectedly during inference.".to_string(),
                        ));
                    }
                }
                Err(RecvTimeoutError::Disconnected) => {
                    break Err(DaemonError::Io(
                        "Warm worker daemon closed stdout unexpectedly.".to_string(),
                    ));
                }
            }
        };

        if let Ok(mut slot) = daemon.sink.active.lock() {
            *slot = None;
        }

        if matches!(outcome, Err(DaemonError::Cancelled | DaemonError::Io(_)))
            && let Some(mut dead) = guard.take()
        {
            dead.force_kill_group();
        }

        outcome
    }
}
