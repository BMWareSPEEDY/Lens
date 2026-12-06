//! Desktop shell.
//!
//! The Rust side does only three things: find the Python engine, start it on a
//! private loopback port with a one-time token, and make sure it is stopped
//! when the window closes. All analysis lives in the engine; keeping this file
//! thin means the pipeline can be run and tested without building the app.

use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;
use tauri::{Manager, RunEvent};

struct EngineState {
    base_url: String,
    token: String,
    python: Option<PathBuf>,
    error: Option<String>,
    child: Mutex<Option<Child>>,
}

#[derive(Serialize)]
struct EngineInfo {
    base_url: String,
    token: String,
    error: Option<String>,
    python: Option<String>,
}

#[tauri::command]
fn engine_info(state: tauri::State<'_, EngineState>) -> EngineInfo {
    EngineInfo {
        base_url: state.base_url.clone(),
        token: state.token.clone(),
        error: state.error.clone(),
        python: state
            .python
            .as_ref()
            .map(|p| p.display().to_string()),
    }
}

impl EngineState {
    fn start() -> Self {
        let token = random_token();
        let port = free_port();
        let base_url = format!("http://127.0.0.1:{port}");

        let python = match find_python() {
            Some(path) => path,
            None => {
                return Self {
                    base_url,
                    token,
                    python: None,
                    error: Some(
                        "Could not find the Python engine environment. Expected \
                         engine/.venv/bin/python in the project, or set \
                         LVB_ENGINE_PYTHON to a Python 3.13 interpreter with the \
                         engine dependencies installed."
                            .to_string(),
                    ),
                    child: Mutex::new(None),
                };
            }
        };

        match spawn_engine(&python, port, &token) {
            Ok(child) => {
                eprintln!("[lvb] engine started on {base_url} using {}", python.display());
                Self {
                    base_url,
                    token,
                    python: Some(python),
                    error: None,
                    child: Mutex::new(Some(child)),
                }
            }
            Err(err) => Self {
                base_url,
                token,
                python: Some(python),
                error: Some(format!("The Python engine could not be started: {err}")),
                child: Mutex::new(None),
            },
        }
    }

    fn stop(&self) {
        if let Ok(mut guard) = self.child.lock() {
            if let Some(mut child) = guard.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }
}

/// A one-time token for this run. Not cryptographic, but it is only a guard
/// against *other local processes* driving a loopback port, not a secret.
fn random_token() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("{:x}{:x}", std::process::id(), nanos)
}

/// Ask the OS for an unused loopback port, then release it for uvicorn.
/// The race window between this call and the bind is microseconds and the
/// failure mode (engine exits, app shows "not responding") is recoverable.
fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .and_then(|listener| listener.local_addr())
        .map(|addr| addr.port())
        .unwrap_or(8765)
}

fn project_engine_dir() -> Option<PathBuf> {
    // CARGO_MANIFEST_DIR is apps/desktop/src-tauri during development.
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo = manifest.parent()?.parent()?.parent()?;
    Some(repo.join("engine"))
}

fn python_in(engine: &Path) -> Option<PathBuf> {
    for candidate in ["bin/python", "bin/python3", "Scripts/python.exe"] {
        let path = engine.join(".venv").join(candidate);
        if path.is_file() {
            return Some(path);
        }
    }
    None
}

fn find_python() -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("LVB_ENGINE_PYTHON") {
        let path = PathBuf::from(explicit);
        if path.is_file() {
            return Some(path);
        }
        eprintln!(
            "[lvb] LVB_ENGINE_PYTHON is set but does not point at a file: {}",
            path.display()
        );
    }

    if let Some(engine) = project_engine_dir() {
        if let Some(python) = python_in(&engine) {
            return Some(python);
        }
    }

    // A bundled build will eventually ship the engine as a resource; the
    // packaging step can drop it here without changing this file.
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            if let Some(python) = python_in(&dir.join("engine")) {
                return Some(python);
            }
            if let Some(python) = python_in(&dir.join("../Resources/engine")) {
                return Some(python);
            }
        }
    }

    None
}

fn spawn_engine(python: &Path, port: u16, token: &str) -> std::io::Result<Child> {
    let mut command = Command::new(python);
    command
        .args(["-m", "lvb.cli", "serve", "--port", &port.to_string()])
        .env("LVB_API_TOKEN", token)
        .env("PYTHONUNBUFFERED", "1")
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .stdin(Stdio::null());

    if let Some(engine) = project_engine_dir() {
        command.current_dir(engine);
    }

    // Keep the engine's output somewhere inspectable instead of swallowing it.
    let log_path = std::env::temp_dir().join("lvb-engine.log");
    match std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
    {
        Ok(log) => {
            let err_log = log.try_clone()?;
            command.stdout(Stdio::from(log)).stderr(Stdio::from(err_log));
        }
        Err(_) => {
            command.stdout(Stdio::null()).stderr(Stdio::null());
        }
    }

    command.spawn()
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .setup(|app| {
            app.manage(EngineState::start());
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![engine_info])
        .build(tauri::generate_context!())
        .expect("failed to build the Local Vision Bridge window");

    app.run(|handle, event| {
        if let RunEvent::ExitRequested { .. } = event {
            if let Some(state) = handle.try_state::<EngineState>() {
                state.stop();
            }
        }
    });
}
