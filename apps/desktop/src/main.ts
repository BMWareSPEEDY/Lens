import { invoke } from "@tauri-apps/api/core";
import "./styles.css";

/* The desktop shell runs the webview under the traffic lights, so the header
   needs room for them. Browser mode (UI work against `lvb serve`) does not. */
if ("__TAURI_INTERNALS__" in window) {
  document.documentElement.dataset.shell = "tauri";
}

/* ------------------------------------------------------------------ types */

type Stage = { id: string; label: string };

type EngineInfo = {
  base_url: string;
  token: string;
  error: string | null;
  python: string | null;
};

type ImageInfo = {
  image_id: string;
  filename: string;
  width: number;
  height: number;
  preview_url: string;
};

type JobStatus = {
  job_id: string;
  status: "queued" | "running" | "done" | "failed" | "cancelled";
  stage: string;
  stage_label: string;
  message: string;
  progress: number;
  error: string | null;
};

type Uncertainty = { text: string; severity: "low" | "medium" | "high" };

type JobResult = {
  job_id: string;
  markdown: string;
  mode: string;
  outputs: Record<string, string>;
  token_estimate: number;
  document: {
    image_types: string[];
    type_confidence: number | null;
    uncertainties: Uncertainty[];
    timings: { stage: string; ms: number }[];
    overview: string | null;
  };
};

/* -------------------------------------------------------------------- api */

class ApiError extends Error {
  constructor(message: string, readonly status: number) {
    super(message);
  }
}

class Api {
  constructor(readonly base: string, readonly token: string) {}

  async request<T>(path: string, init: RequestInit = {}): Promise<T> {
    const headers = new Headers(init.headers);
    if (this.token) headers.set("X-LVB-Token", this.token);
    const response = await fetch(this.base + path, { ...init, headers });
    if (!response.ok) {
      const body = await response.json().catch(() => null);
      const detail =
        (body && (body.detail || body.message)) || response.statusText;
      throw new ApiError(String(detail), response.status);
    }
    return (await response.json()) as T;
  }

  json<T>(path: string, body: unknown, method = "POST"): Promise<T> {
    return this.request<T>(path, {
      method,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  }

  upload(file: File): Promise<ImageInfo> {
    const form = new FormData();
    form.append("file", file, file.name || "pasted.png");
    return this.request<ImageInfo>("/api/images", { method: "POST", body: form });
  }

  previewUrl(info: ImageInfo): string {
    const query = new URLSearchParams({ max_px: "1400" });
    if (this.token) query.set("token", this.token);
    return `${this.base}${info.preview_url}?${query.toString()}`;
  }
}

/* ------------------------------------------------------------------ state */

const $ = <T extends HTMLElement>(id: string): T => {
  const node = document.getElementById(id);
  if (!node) throw new Error(`missing #${id}`);
  return node as T;
};

const el = {
  engineStatus: $("engine-status"),
  engineText: $("engine-text"),
  workspace: $("workspace"),
  dropzone: $("dropzone"),
  choose: $<HTMLButtonElement>("choose-image"),
  replace: $<HTMLButtonElement>("replace-image"),
  rotate: $<HTMLButtonElement>("rotate-image"),
  fileInput: $<HTMLInputElement>("file-input"),
  preview: $<HTMLImageElement>("preview"),
  previewWrap: $("preview-wrap"),
  previewMeta: $("preview-meta"),
  samples: $("samples"),
  sampleRow: $("sample-row"),
  emptyResult: $("empty-result"),
  work: $("work"),
  stages: $<HTMLOListElement>("stages"),
  typeChips: $("type-chips"),
  errorBox: $("error-box"),
  errorTitle: $("error-title"),
  errorBody: $("error-body"),
  errorRetry: $<HTMLButtonElement>("error-retry"),
  uncertainties: $("uncertainties"),
  uncertaintyList: $<HTMLUListElement>("uncertainty-list"),
  modeGroup: $("mode-group"),
  typeSelect: $<HTMLSelectElement>("type-select"),
  question: $<HTMLInputElement>("question"),
  rerun: $<HTMLButtonElement>("rerun"),
  output: $<HTMLTextAreaElement>("output"),
  outputMeta: $("output-meta"),
  copy: $<HTMLButtonElement>("copy"),
  copyLabel: $("copy-label"),
  cancel: $<HTMLButtonElement>("cancel"),
  export: $<HTMLButtonElement>("export"),
  clear: $<HTMLButtonElement>("clear"),
  toast: $("toast"),
};

let api: Api | null = null;
let stages: Stage[] = [];
let image: ImageInfo | null = null;
let outputs: Record<string, string> = {};
let mode = "detailed";
let edited = false;
let lastQuestion = "";
let runToken = 0;
let busy = false;
let currentJobId: string | null = null;

const TYPE_LABELS: Record<string, string> = {
  diagram: "Diagram",
  chart: "Chart",
  table: "Table",
  worksheet: "Worksheet",
  document: "Document",
  screenshot: "Screenshot",
  unknown: "Unclassified",
};

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

/* ------------------------------------------------------------------- boot */

async function boot(): Promise<void> {
  try {
    const info = await engineInfo();
    if (info.error) {
      setEngine("error", "Engine unavailable");
      el.engineStatus.title = info.error;
      showError("The local engine did not start", info.error);
      return;
    }
    api = new Api(info.base_url, info.token);
  } catch (error) {
    setEngine("error", "Engine unavailable");
    showError(
      "The local engine did not start",
      error instanceof Error ? error.message : String(error),
    );
    return;
  }

  setEngine("waiting", "Starting engine…");
  const health = await waitForHealth();
  if (!health) {
    setEngine("error", "Engine not responding");
    showError(
      "The local engine is not responding",
      "It should be running on 127.0.0.1. Check the terminal for the Python process, then reopen the app.",
    );
    return;
  }

  stages = health.stages;
  if (health.vlm_available && health.vlm_model) {
    setEngine("ready", `Engine ready · reading with ${health.vlm_model}`);
    el.engineStatus.title =
      `Local page reader: ${health.vlm_model} (Ollama, this machine)`;
  } else {
    setEngine("ready", "Engine ready · text only");
    el.engineStatus.title =
      "No local page reader found. Install a vision model in Ollama for a " +
      "semantic reading of the page; text and geometry still work.";
  }
  await loadSamples();
}

async function engineInfo(): Promise<EngineInfo> {
  if ("__TAURI_INTERNALS__" in window) {
    return await invoke<EngineInfo>("engine_info");
  }
  // Plain browser mode: useful for UI work against `lvb serve`.
  return {
    base_url: "http://127.0.0.1:8765",
    token: "",
    error: null,
    python: "system",
  };
}

type Health = {
  status: string;
  stages: Stage[];
  vlm_available?: boolean;
  vlm_model?: string | null;
};

async function waitForHealth(): Promise<Health | null> {
  const deadline = Date.now() + 90_000;
  while (Date.now() < deadline) {
    try {
      const body = await api!.request<Health>("/api/health");
      if (body.status === "ok") return body;
    } catch {
      /* not up yet */
    }
    await sleep(400);
  }
  return null;
}

function setEngine(state: "waiting" | "ready" | "error", text: string): void {
  el.engineStatus.dataset.state = state;
  el.engineText.textContent = text;
}

/* --------------------------------------------------------------- samples */

async function loadSamples(): Promise<void> {
  try {
    const body = await api!.request<{ samples: { name: string; url: string }[] }>(
      "/api/samples",
    );
    if (!body.samples.length) return;
    el.sampleRow.replaceChildren(
      ...body.samples.map((sample) => {
        const button = document.createElement("button");
        button.type = "button";
        button.textContent = sampleLabel(sample.name);
        button.addEventListener("click", () => void useSample(sample.name, button));
        return button;
      }),
    );
    el.samples.hidden = false;
  } catch {
    /* samples are a convenience, never a requirement */
  }
}

function sampleLabel(name: string): string {
  const known: Record<string, string> = {
    "diagram_plant_cell.png": "Biology diagram",
    "chart_temperature.png": "Line chart",
    "worksheet_science.png": "Science worksheet",
    "screenshot_error.png": "Error screenshot",
  };
  return (
    known[name] ??
    name.replace(/\.[a-z0-9]+$/i, "").replace(/[_-]+/g, " ")
  );
}

async function useSample(name: string, button: HTMLButtonElement): Promise<void> {
  if (!api || busy) return;
  button.disabled = true;
  try {
    const response = await fetch(`${api.base}/api/samples/${encodeURIComponent(name)}`, {
      headers: api.token ? { "X-LVB-Token": api.token } : {},
    });
    if (!response.ok) throw new ApiError("sample could not be loaded", response.status);
    const blob = await response.blob();
    await useFile(new File([blob], name, { type: blob.type || "image/png" }));
  } catch (error) {
    showError("That sample could not be opened", messageOf(error));
  } finally {
    button.disabled = false;
  }
}

/* ------------------------------------------------------------------ image */

async function useFile(file: File): Promise<void> {
  if (!api) return;
  if (!file.type.startsWith("image/")) {
    showError("That file is not an image", `${file.name} (${file.type || "unknown type"})`);
    return;
  }
  clearError();
  try {
    const info = await api.upload(file);
    setImage(info);
    await analyse();
  } catch (error) {
    showError("The image could not be opened", messageOf(error));
  }
}

function setImage(info: ImageInfo, keepSettings = false): void {
  image = info;
  el.workspace.dataset.hasImage = "true";
  el.dropzone.hidden = true;
  el.previewWrap.hidden = false;
  el.preview.src = api!.previewUrl(info);
  el.previewMeta.textContent = `${info.filename} · ${info.width} × ${info.height}`;
  el.replace.hidden = false;
  el.rotate.hidden = false;
  el.samples.hidden = true;
  el.emptyResult.hidden = true;
  el.work.hidden = false;
  outputs = {};
  edited = false;
  lastQuestion = "";
  el.output.value = "";
  el.typeChips.replaceChildren();
  el.uncertainties.hidden = true;
  el.outputMeta.textContent = "";
  if (!keepSettings) {
    el.question.value = "";
    el.typeSelect.value = "";
  }
  el.rerun.hidden = true;
}

function resetToEmpty(): void {
  image = null;
  resetCopyLabel();
  el.workspace.dataset.hasImage = "false";
  el.dropzone.hidden = false;
  el.previewWrap.hidden = true;
  el.preview.removeAttribute("src");
  el.previewMeta.textContent = "";
  el.replace.hidden = true;
  el.rotate.hidden = true;
  el.cancel.hidden = true;
  el.samples.hidden = el.sampleRow.childElementCount === 0;
  el.emptyResult.hidden = false;
  el.work.hidden = true;
  el.stages.replaceChildren();
  el.typeChips.replaceChildren();
  el.uncertainties.hidden = true;
  el.output.value = "";
  el.outputMeta.textContent = "";
  el.rerun.hidden = true;
  clearError();
}

/* -------------------------------------------------------------- analysis */

async function analyse(): Promise<void> {
  if (!api || !image || busy) return;
  const token = ++runToken;
  busy = true;
  document.body.dataset.busy = "true";
  el.copy.disabled = true;
  clearError();
  edited = false;
  lastQuestion = el.question.value.trim();
  el.rerun.hidden = true;
  el.stages.hidden = false;
  el.cancel.hidden = false;
  el.rotate.disabled = true;
  el.replace.disabled = true;
  renderStages(-1, true);

  try {
    const job = await api.json<{ job_id: string }>("/api/jobs", {
      image_id: image.image_id,
      question: lastQuestion || null,
      type_override: el.typeSelect.value || null,
      mode,
    });
    currentJobId = job.job_id;
    await follow(job.job_id, token);
  } catch (error) {
    if (token === runToken) {
      showError("Analysis could not start", messageOf(error));
      renderStages(-1, false);
    }
  } finally {
    if (token === runToken) {
      busy = false;
      currentJobId = null;
      document.body.dataset.busy = "false";
      el.copy.disabled = false;
      el.cancel.hidden = true;
      el.rotate.disabled = false;
      el.replace.disabled = false;
    }
  }
}

async function follow(jobId: string, token: number): Promise<void> {
  let announced = -2;
  while (token === runToken) {
    const status = await api!.request<JobStatus>(`/api/jobs/${jobId}`);
    if (token !== runToken) return;

    const index = stages.findIndex((s) => s.id === status.stage);
    if (index !== announced) {
      announced = index;
      renderStages(index, status.status === "running" || status.status === "queued");
    }

    if (status.status === "done") {
      await showResult(jobId);
      return;
    }
    if (status.status === "failed") {
      renderStages(index, false);
      showError("Analysis failed", status.error || status.message || "unknown error");
      return;
    }
    if (status.status === "cancelled") {
      el.stages.hidden = true;
      toast("Analysis cancelled");
      return;
    }
    await sleep(180);
  }
}

async function showResult(jobId: string): Promise<void> {
  const body = await api!.request<JobResult>(`/api/jobs/${jobId}/result`);
  outputs = body.outputs;
  edited = false;
  setOutput(mode);
  renderTypeChips(body.document.image_types, body.document.type_confidence);
  renderUncertainties(body.document.uncertainties ?? []);
  renderStages(stages.length - 1, false);
  // A finished stage list is history, not information: give the space to the
  // output. It comes back the moment a new run starts.
  el.stages.hidden = true;
  const total = body.document.timings.reduce((sum, t) => sum + t.ms, 0);
  el.outputMeta.dataset.totalMs = String(Math.round(total));
  updateMeta();
}

function setOutput(next: string): void {
  mode = next;
  resetCopyLabel();
  el.output.value = outputs[next] ?? "";
  edited = false;
  for (const button of el.modeGroup.querySelectorAll<HTMLButtonElement>("button")) {
    button.setAttribute("aria-checked", String(button.dataset.mode === next));
  }
  updateMeta();
}

function updateMeta(): void {
  const text = el.output.value;
  const tokens = Math.max(0, Math.round(text.length / 4));
  const total = el.outputMeta.dataset.totalMs;
  const parts = [
    `${tokens.toLocaleString()} tokens (estimated)`,
    mode === "text_only" ? "text only" : mode,
  ];
  if (total) parts.push(`${(Number(total) / 1000).toFixed(1)} s`);
  el.outputMeta.textContent = parts.join(" · ");
}

/* ------------------------------------------------------------- rendering */

function renderStages(active: number, running: boolean): void {
  el.stages.replaceChildren(
    ...stages.map((stage, index) => {
      const item = document.createElement("li");
      let state = "idle";
      if (running) {
        if (index < active) state = "done";
        else if (index === active) state = "active";
      } else if (index <= active) {
        state = "done";
      }
      item.dataset.state = state;
      const dot = document.createElement("span");
      dot.className = "stage-dot";
      const label = document.createElement("span");
      label.textContent = stage.label;
      item.append(dot, label);
      return item;
    }),
  );
}

function renderTypeChips(types: string[], confidence: number | null): void {
  const chips: HTMLElement[] = types.map((type) => {
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.textContent = TYPE_LABELS[type] ?? type;
    return chip;
  });
  if (confidence !== null) {
    const chip = document.createElement("span");
    chip.className = "chip neutral";
    chip.textContent = `type confidence ${Math.round(confidence * 100)}%`;
    chip.title = "Classification confidence. Review the result if it looks wrong.";
    chips.push(chip);
  }
  el.typeChips.replaceChildren(...chips);
}

function renderUncertainties(items: Uncertainty[]): void {
  if (!items.length) {
    el.uncertainties.hidden = true;
    el.uncertaintyList.replaceChildren();
    return;
  }
  el.uncertaintyList.replaceChildren(
    ...items.map((item) => {
      const li = document.createElement("li");
      li.dataset.severity = item.severity;
      li.textContent = item.text;
      return li;
    }),
  );
  el.uncertainties.hidden = false;
}

function showError(title: string, body: string): void {
  el.errorTitle.textContent = title;
  el.errorBody.textContent = body;
  el.errorBox.hidden = false;
}

function clearError(): void {
  el.errorBox.hidden = true;
}

let toastTimer: number | undefined;
let copiedTimer: number | undefined;

function toast(text: string): void {
  el.toast.textContent = text;
  el.toast.hidden = false;
  window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => {
    el.toast.hidden = true;
  }, 1800);
}

function flashCopied(): void {
  el.copy.classList.add("is-copied");
  el.copyLabel.textContent = "Copied";
  window.clearTimeout(copiedTimer);
  copiedTimer = window.setTimeout(resetCopyLabel, 1400);
}

function resetCopyLabel(): void {
  window.clearTimeout(copiedTimer);
  el.copy.classList.remove("is-copied");
  el.copyLabel.textContent = "Copy context";
}

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

/* ---------------------------------------------------------------- actions */

async function copyContext(): Promise<void> {
  const text = el.output.value;
  if (!text.trim()) return;
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    el.output.select();
    document.execCommand("copy");
    el.output.setSelectionRange(0, 0);
  }
  toast("Context copied — paste it into your AI chat");
  flashCopied();
}

function exportMarkdown(): void {
  const text = el.output.value;
  if (!text.trim()) return;
  const base = (image?.filename ?? "image").replace(/\.[a-z0-9]+$/i, "");
  const blob = new Blob([text], { type: "text/markdown;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `${base}-context.md`;
  link.click();
  URL.revokeObjectURL(url);
}

async function clearSession(): Promise<void> {
  if (!api) return;
  runToken++;
  busy = false;
  try {
    await api.request("/api/session", { method: "DELETE" });
  } catch {
    /* the local session may already be empty */
  }
  outputs = {};
  edited = false;
  resetToEmpty();
  el.modeGroup.querySelectorAll<HTMLButtonElement>("button").forEach((b) => {
    b.setAttribute("aria-checked", String(b.dataset.mode === "detailed"));
  });
  mode = "detailed";
  toast("Session cleared — images deleted from disk");
}

async function rotateImage(): Promise<void> {
  if (!api || !image || busy) return;
  el.rotate.disabled = true;
  const question = el.question.value;
  const typeOverride = el.typeSelect.value;
  try {
    const info = await api.request<ImageInfo>(
      `/api/images/${image.image_id}/rotate`,
      { method: "POST" },
    );
    setImage(info, true);
    el.question.value = question;
    el.typeSelect.value = typeOverride;
    await analyse();
  } catch (error) {
    showError("The image could not be rotated", messageOf(error));
  } finally {
    el.rotate.disabled = false;
  }
}

async function cancelRun(): Promise<void> {
  if (!api || !currentJobId) return;
  el.cancel.disabled = true;
  try {
    await api.request(`/api/jobs/${currentJobId}/cancel`, { method: "POST" });
  } catch (error) {
    showError("The analysis could not be cancelled", messageOf(error));
  } finally {
    el.cancel.disabled = false;
  }
}

/* ----------------------------------------------------------------- events */

el.choose.addEventListener("click", (event) => {
  event.stopPropagation();
  el.fileInput.click();
});

el.replace.addEventListener("click", () => el.fileInput.click());

el.dropzone.addEventListener("click", () => el.fileInput.click());

el.dropzone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    el.fileInput.click();
  }
});

el.fileInput.addEventListener("change", () => {
  const file = el.fileInput.files?.[0];
  if (file) void useFile(file);
  el.fileInput.value = "";
});

for (const event of ["dragenter", "dragover"]) {
  el.dropzone.addEventListener(event, (e) => {
    e.preventDefault();
    el.dropzone.classList.add("is-over");
  });
}

for (const event of ["dragleave", "drop"]) {
  el.dropzone.addEventListener(event, (e) => {
    e.preventDefault();
    el.dropzone.classList.remove("is-over");
  });
}

el.dropzone.addEventListener("drop", (event) => {
  const file = event.dataTransfer?.files?.[0];
  if (file) void useFile(file);
});

document.addEventListener("paste", (event) => {
  const items = event.clipboardData?.items;
  if (!items) return;
  for (const item of items) {
    if (item.kind === "file" && item.type.startsWith("image/")) {
      const file = item.getAsFile();
      if (file) {
        event.preventDefault();
        void useFile(file);
      }
      return;
    }
  }
});

el.modeGroup.addEventListener("click", (event) => {
  const button = (event.target as HTMLElement).closest<HTMLButtonElement>("button");
  if (!button || !button.dataset.mode) return;
  const next = button.dataset.mode;
  if (next === mode) return;
  if (edited && !window.confirm("Replace your edits with the other output mode?")) {
    return;
  }
  setOutput(next);
});

el.typeSelect.addEventListener("change", () => {
  if (image) void analyse();
});

el.question.addEventListener("input", () => {
  el.rerun.hidden = !image || el.question.value.trim() === lastQuestion;
});

el.rerun.addEventListener("click", () => void analyse());

el.output.addEventListener("input", () => {
  edited = true;
  updateMeta();
});

el.copy.addEventListener("click", () => void copyContext());
el.export.addEventListener("click", exportMarkdown);
el.clear.addEventListener("click", () => void clearSession());
el.rotate.addEventListener("click", () => void rotateImage());
el.cancel.addEventListener("click", () => void cancelRun());
el.preview.addEventListener("click", () => {
  const zoomed = el.preview.classList.toggle("is-zoomed");
  if (!zoomed) {
    el.preview.closest(".source-pane")?.scrollTo({ top: 0 });
  }
});
el.errorRetry.addEventListener("click", clearError);

document.addEventListener("keydown", (event) => {
  const meta = event.metaKey || event.ctrlKey;
  if (!meta) return;
  if (event.key.toLowerCase() === "c") {
    const active = document.activeElement;
    if (active === el.output || active instanceof HTMLInputElement) return;
    if (el.output.value.trim()) {
      event.preventDefault();
      void copyContext();
    }
  }
});

void boot();
