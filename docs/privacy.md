# Privacy

The claim on the tin is "on this Mac only". This page says exactly what that
means, including the parts that are not absolute.

## What never happens

- No image, thumbnail, OCR text or result is sent to a remote server.
- No account, API key, telemetry, analytics or crash reporting.
- No automatic model download at analysis time.
- The webview has no filesystem or shell permission, so UI code cannot read
  arbitrary files.

## What touches the disk

| Item | Where | Lifetime |
| --- | --- | --- |
| Uploaded image | `tempfile.mkdtemp("lvb-session-")` (mode 0700) | Until **Clear**, session end, or engine stop |
| Rotated copy | same session directory | same |
| Preview | generated in memory per request | not stored |
| Result / Markdown | in memory in the engine and the webview | until the app closes |
| Engine log | `$TMPDIR/lvb-engine.log` | append-only; startup line and server warnings |

The session directory is created with the OS temp-directory helper and is
removed by the service's lifespan shutdown. **Clear** deletes every file in it
immediately, even if the app stays open.

Nothing is written to Documents, Desktop, caches or a database. Export is the
only time content is written somewhere permanent, and the destination is chosen
by the user in the save dialog.

## Network activity

| Destination | When | Data |
| --- | --- | --- |
| `127.0.0.1:<random port>` (engine) | always | image bytes, settings, Markdown result |
| `127.0.0.1:11434` (Ollama) | when the local page reader is on (default when the model is installed) | downscaled PNG (≤1600 px) |
| PyPI / npm / crates.io | only when you install or update | package downloads |

The engine binds to loopback only. It never binds `0.0.0.0`, so it is not
reachable from the LAN.

The desktop shell mints a random token per run and passes it to the engine in
`LVB_API_TOKEN`; the UI sends it on every request. This stops other local pages
or processes from driving the engine through its port. If you run
`lvb serve` yourself, no token is required — that is your choice for a
development session.

## Logs

The engine log contains the startup line (`Local Vision Bridge API on …`) and
server warnings. It does not log request bodies, extracted text or results.
Unexpected server exceptions may appear as tracebacks; those can include file
paths from the session temp directory, not image content.

The Tauri shell writes its own process line (`engine started on …`) to stderr.

## The page reader

When a vision model is installed, the engine sends a downscaled copy of the image
(no OCR text) to the configured Ollama URL — by default `http://127.0.0.1:11434`,
i.e. this machine. It is on by default because it is what makes the output
understandable; `LVB_ENABLE_VLM=0`, `lvb process --no-vlm`, or `use_vlm: false`
on a job turns it off. If you point `LVB_OLLAMA_URL` at another host, that host
receives the image; that is the only way image bytes can leave the machine.

Model output is stored as a separate `Reading` and rendered under **What this
image shows**, never as extracted text or a relationship. A failed model call is
a warning, not a failed analysis.

## Redaction and sharing

- The textarea is the redaction tool: delete or rewrite anything before copying.
  What is in the box is exactly what is copied.
- Copy puts the text on the system clipboard, where other apps can read it —
  the same as any copy action.
- Export writes a `.md` file to the location you choose.
- The app does not talk to ChatGPT, Claude, Gemini or any other assistant. You
  paste the context yourself.

## Threat model and limits

Covered:

- Another web page in a browser cannot read the engine (CORS allowlist, token).
- Another local process cannot silently use the engine without the token.
- Images do not linger after **Clear** or app exit.
- The LAN cannot reach the service.

Not covered:

- A process running as your user can read the session temp directory while the
  session is open. OS user isolation is the boundary, not this app.
- A compromised local Ollama, or a remote `LVB_OLLAMA_URL`, sees what you send
  it.
- Screen-recording malware, clipboard managers and backup software see what
  they normally see.
- The original file you dropped is untouched; if it was sensitive, it remains
  sensitive wherever you keep it.
