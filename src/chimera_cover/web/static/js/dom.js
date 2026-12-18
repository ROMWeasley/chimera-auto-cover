/* Safe DOM creation helpers and formatting utilities (textContent-only, no HTML injection). */

export function el(tag, props = null, ...children) {
  const node = document.createElement(tag);
  if (props) {
    for (const [key, val] of Object.entries(props)) {
      if (val === undefined || val === null) {
        continue;
      }
      const lower = key.toLowerCase();
      if (lower === "style" || lower.endsWith("html") || (lower.startsWith("on") && typeof val !== "function")) {
        continue;
      }
      if (key === "className") {
        node.className = String(val);
      } else if (key === "textContent") {
        node.textContent = String(val);
      } else if (key === "dataset" && typeof val === "object") {
        for (const [dk, dv] of Object.entries(val)) {
          if (dv !== undefined && dv !== null) {
            node.dataset[dk] = String(dv);
          }
        }
      } else if (key.startsWith("on") && typeof val === "function") {
        node.addEventListener(key.slice(2).toLowerCase(), val);
      } else if (typeof val === "boolean") {
        if (val) {
          node.setAttribute(key, "");
        }
        if (key in node) {
          node[key] = val;
        }
      } else if (key === "value" && ("value" in node)) {
        node.value = String(val);
      } else {
        node.setAttribute(key, String(val));
      }
    }
  }
  appendChildren(node, children);
  return node;
}

export function setChildren(parent, ...items) {
  const clean = [];
  const collect = (arr) => {
    for (const item of arr) {
      if (item === undefined || item === null || item === false) {
        continue;
      }
      if (Array.isArray(item)) {
        collect(item);
      } else if (item instanceof Node) {
        clean.push(item);
      } else {
        clean.push(document.createTextNode(String(item)));
      }
    }
  };
  collect(items);
  parent.replaceChildren(...clean);
}

function appendChildren(parent, items) {
  for (const item of items) {
    if (item === undefined || item === null || item === false) {
      continue;
    }
    if (Array.isArray(item)) {
      appendChildren(parent, item);
    } else if (item instanceof Node) {
      parent.appendChild(item);
    } else {
      parent.appendChild(document.createTextNode(String(item)));
    }
  }
}

export function formatBytes(bytes) {
  const num = Number(bytes);
  if (!Number.isFinite(num) || num < 0) {
    return "0 B";
  }
  const units = ["B", "KB", "MB", "GB", "TB"];
  let value = num;
  let idx = 0;
  while (value >= 1024 && idx < units.length - 1) {
    value /= 1024;
    idx += 1;
  }
  return idx === 0 ? `${Math.round(value)} B` : `${value.toFixed(value >= 100 ? 0 : 1)} ${units[idx]}`;
}

export function formatDuration(seconds) {
  const sec = Number(seconds);
  if (!Number.isFinite(sec) || sec < 0) {
    return "0:00";
  }
  const mins = Math.floor(sec / 60);
  const rem = sec - mins * 60;
  return `${mins}:${rem.toFixed(1).padStart(4, "0")}`;
}

export function asciiSafeFilename(name) {
  if (!name) {
    return "media.bin";
  }
  const cleaned = String(name).replace(/[^\x20-\x7e]/g, "_").trim();
  return cleaned || "media.bin";
}

export function utf8ByteLength(text) {
  return new TextEncoder().encode(String(text || "")).length;
}
