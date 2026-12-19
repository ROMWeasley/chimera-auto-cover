/* Hardened 127.0.0.1 API client with X-Chimera-Token, streaming upload, and SSE. */

import { asciiSafeFilename } from "./dom.js";

let apiToken = "";

const JOB_EVENT_NAMES = [
  "status",
  "stage_start",
  "stage_cached",
  "stage_done",
  "progress",
  "step",
  "warning",
  "job_result",
  "job_error",
  "done",
  "error",
  "cancelled",
];

const TERMINAL_JOB_EVENTS = new Set(["done", "error", "cancelled"]);
const TERMINAL_JOB_STATUSES = new Set(["done", "failed", "cancelled"]);

async function requestJson(url, options = {}) {
  const method = (options.method || "GET").toUpperCase();
  const headers = new Headers(options.headers || {});
  if (method !== "GET" && method !== "HEAD" && apiToken) {
    headers.set("X-Chimera-Token", apiToken);
  }
  if (options.json !== undefined) {
    headers.set("Content-Type", "application/json");
  }

  const resp = await fetch(url, {
    method,
    headers,
    body: options.json !== undefined ? JSON.stringify(options.json) : options.body,
    credentials: "same-origin",
  });

  const text = await resp.text();
  let data = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = { detail: text };
    }
  }
  if (!resp.ok) {
    const err = new Error((data && data.detail) || `HTTP ${resp.status}`);
    err.status = resp.status;
    err.payload = data;
    throw err;
  }
  return data;
}

export async function initSession() {
  const data = await requestJson("/api/session");
  apiToken = String(data.token || "");
  return data;
}

export function getHealth() {
  return requestJson("/api/health");
}

export function getWorkspace() {
  return requestJson("/api/workspace");
}

export function deleteWorkspace() {
  return requestJson("/api/workspace", { method: "DELETE" });
}

export function getLyrics() {
  return requestJson("/api/workspace/lyrics");
}

export function putLyrics(text) {
  return requestJson("/api/workspace/lyrics", { method: "PUT", json: { text } });
}

export function getTimeline() {
  return requestJson("/api/workspace/timeline");
}

export function getAnatomy(params = {}) {
  const qs = new URLSearchParams();
  for (const [key, val] of Object.entries(params)) {
    if (val !== undefined && val !== null) {
      qs.set(key, String(val));
    }
  }
  const suffix = qs.toString();
  return requestJson(suffix ? `/api/workspace/anatomy?${suffix}` : "/api/workspace/anatomy");
}

export function getModels() {
  return requestJson("/api/models");
}

export function getNotices() {
  return requestJson("/api/notices");
}

export function postPreflight(payload) {
  return requestJson("/api/preflight", { method: "POST", json: payload });
}

export function getJobs() {
  return requestJson("/api/jobs");
}

export function getJob(jobId) {
  return requestJson(`/api/jobs/${encodeURIComponent(jobId)}`);
}

export function submitJob(payload) {
  return requestJson("/api/jobs", { method: "POST", json: payload });
}

export function cancelJob(jobId) {
  return requestJson(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" });
}

export function downloadModel(modelId, force = false) {
  return requestJson(`/api/models/${encodeURIComponent(modelId)}/download`, {
    method: "POST",
    json: { force: Boolean(force) },
  });
}

export function verifyModel(modelId) {
  return requestJson(`/api/models/${encodeURIComponent(modelId)}/verify`, { method: "POST" });
}

export function uploadMedia(file, onProgress) {
  const xhr = new XMLHttpRequest();
  const promise = new Promise((resolve, reject) => {
    xhr.open("PUT", "/api/workspace/media");
    xhr.withCredentials = true;
    xhr.setRequestHeader("X-Chimera-Token", apiToken);
    xhr.setRequestHeader("X-Filename", asciiSafeFilename(file.name));

    xhr.upload.addEventListener("progress", (evt) => {
      if (onProgress) {
        onProgress(evt.loaded, evt.lengthComputable ? evt.total : file.size);
      }
    });

    xhr.addEventListener("load", () => {
      let parsed = null;
      try {
        parsed = xhr.responseText ? JSON.parse(xhr.responseText) : null;
      } catch {
        parsed = { detail: xhr.responseText };
      }
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(parsed);
      } else {
        const err = new Error((parsed && parsed.detail) || `Upload failed (HTTP ${xhr.status})`);
        err.status = xhr.status;
        reject(err);
      }
    });

    xhr.addEventListener("error", () => reject(new Error("Network error during upload")));
    xhr.addEventListener("abort", () => {
      const err = new Error("Upload cancelled");
      err.aborted = true;
      reject(err);
    });

    xhr.send(file);
  });

  return { promise, abort: () => xhr.abort() };
}

export function subscribeJobEvents(jobId, onEvent, onStreamError) {
  const es = new EventSource(`/api/jobs/${encodeURIComponent(jobId)}/events`);
  let closed = false;

  const close = () => {
    if (!closed) {
      closed = true;
      es.close();
    }
  };

  for (const eventName of JOB_EVENT_NAMES) {
    es.addEventListener(eventName, (evt) => {
      let snapshot = null;
      try {
        snapshot = evt.data ? JSON.parse(evt.data) : null;
      } catch {
        return;
      }
      onEvent(eventName, snapshot);
      if (TERMINAL_JOB_EVENTS.has(eventName) || (snapshot && TERMINAL_JOB_STATUSES.has(snapshot.status))) {
        close();
      }
    });
  }

  es.addEventListener("error", () => {
    if (!closed && onStreamError) {
      onStreamError(jobId);
    }
  });

  return close;
}

export async function fetchArtifactText(name, maxBytes = 24576) {
  const resp = await fetch(`/api/workspace/artifacts/${encodeURIComponent(name)}`, {
    headers: { Range: `bytes=0-${maxBytes - 1}` },
    credentials: "same-origin",
  });
  if (!resp.ok && resp.status !== 206) {
    throw new Error(`Could not load ${name} (HTTP ${resp.status})`);
  }
  const text = await resp.text();
  const rangeHdr = resp.headers.get("content-range") || "";
  let totalBytes = text.length;
  const match = rangeHdr.match(/\/(\d+)$/);
  if (match) {
    totalBytes = Number(match[1]);
  }
  const truncated = resp.status === 206 && totalBytes > maxBytes;
  return { text, truncated, totalBytes };
}
