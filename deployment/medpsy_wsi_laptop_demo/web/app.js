const byId = (id) => document.getElementById(id);
const form = byId("run-form");
const status = byId("status");
const submit = byId("submit");
let preview = null;
let busy = false;
let activeRun = null;
let pendingCancel = false;
let steps = 7;
const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function jsonRequest(path, settings = {}) {
  const response = await fetch(path, settings);
  const value = await response.json();
  if (!response.ok) throw new Error(value.error || "The local request failed.");
  return value;
}

function post(path, data) {
  return jsonRequest(path, {
    method: "POST", body: JSON.stringify(data),
    headers: {"Content-Type": "application/json", "X-WSI-Local": "1"}
  });
}

function sourceFields() {
  const source = form.elements.source.value;
  byId("upload-fields").hidden = source !== "upload";
  byId("path-fields").hidden = source !== "path";
}

function showStatus(text, error = false) {
  status.textContent = text;
  status.classList.toggle("error", error);
}

function zoom(url, caption) {
  byId("viewer-image").src = url;
  byId("viewer-image").alt = caption;
  byId("viewer-caption").textContent = caption;
  byId("viewer").showModal();
}

function displayResult(job) {
  const result = job.result;
  const paths = job.files;
  byId("empty").hidden = true;
  byId("result").hidden = false;
  byId("result-title").textContent = result.file_name;
  byId("result-question").textContent = result.question;
  byId("summary-link").href = paths + "summary.png";
  byId("json-link").href = paths + "result.json";
  byId("overview").src = paths + "overview.jpg";
  byId("overview-button").onclick = () => zoom(paths + "overview.jpg", "Slide overview");
  byId("overview-caption").textContent = result.candidates + " candidate crops";

  const isLive = result.status === "OK";
  byId("answer").textContent = isLive ? result.answer :
    (result.status === "OFFLINE_VERIFIED" ? "Offline preview" : "GPT unavailable");
  byId("answer").classList.toggle("offline", !isLive);
  byId("explanation").textContent = result.explanation || result.error || "The crop packet was verified locally.";
  const cited = new Set(result.patch_ids || []);
  byId("citations").textContent = cited.size ? "Cited crops: " + [...cited].join(", ") : "";
  byId("cues").replaceChildren();
  for (const cue of result.cues) {
    const item = document.createElement("li");
    item.textContent = cue;
    byId("cues").append(item);
  }

  byId("crop-note").textContent = result.patches.length + " crops" + (cited.size ? " · Green outline marks GPT citations" : "");
  const grid = byId("crops");
  grid.replaceChildren();
  for (const crop of result.patches) {
    const card = document.createElement("article");
    const isCited = cited.has(crop.id);
    card.className = isCited ? "panel crop-card cited" : "panel crop-card";
    const top = document.createElement("div");
    top.className = "crop-top";
    top.textContent = crop.id;
    if (isCited) {
      const badge = document.createElement("span");
      badge.textContent = "Cited by GPT";
      top.append(badge);
    }
    const url = paths + crop.id + ".jpg";
    const button = document.createElement("button");
    button.type = "button";
    button.className = "image-button";
    button.setAttribute("aria-label", "Enlarge crop " + crop.id);
    button.onclick = () => zoom(url, crop.id + " · " + crop.cue);
    const img = document.createElement("img");
    img.src = url;
    img.alt = "Selected crop " + crop.id;
    button.append(img);
    const description = document.createElement("p");
    description.textContent = crop.cue;
    card.append(top, button, description);
    grid.append(card);
  }
}

function confirmControls() {
  const disabled = busy || activeRun !== null;
  for (const input of form.querySelectorAll("input, textarea")) input.disabled = disabled;
  byId("preview-button").disabled = disabled;
  byId("preview-image-button").disabled = disabled;
  byId("clear-button").disabled = disabled;
  submit.disabled = disabled || preview === null;
}

function showPreview(value) {
  byId("empty").hidden = false;
  byId("result").hidden = true;
  byId("preview-name").textContent = value.file_name;
  const description = value.dimensions.map((size) => size.toLocaleString()).join(" × ") + " pixels";
  byId("preview-meta").textContent = description;
  const thumb = byId("slide-preview");
  thumb.src = value.thumbnail;
  thumb.alt = "Whole-slide thumbnail of " + value.file_name;
  byId("preview-image-button").hidden = false;
  byId("preview-image-button").onclick = () => zoom(value.thumbnail, value.file_name);
  return thumb.decode();
}

function clearPreview(message = true, clearFile = false) {
  const old = preview;
  preview = null;
  if (clearFile) byId("slide-file").value = "";
  byId("result").hidden = true;
  byId("empty").hidden = false;
  byId("preview-name").textContent = "Preview a slide";
  byId("preview-meta").textContent = "Choose a source to show its whole-slide thumbnail.";
  byId("preview-image-button").hidden = true;
  byId("slide-preview").removeAttribute("src");
  byId("progress-panel").hidden = true;
  if (message) showStatus("");
  confirmControls();
  if (old) post("/api/previews/discard", {preview_id: old.preview_id}).catch(() => {});
}

async function preparePreview() {
  if (busy || activeRun) return;
  clearPreview(false);
  busy = true;
  confirmControls();
  byId("progress-panel").hidden = false;
  byId("progress-bar").removeAttribute("value");
  byId("progress-note").textContent = "Preparing thumbnail";
  byId("elapsed").textContent = "";
  byId("gpt-elapsed").textContent = "";
  let value;
  try {
    const source = form.elements.source.value;
    if (source === "upload") {
      const file = byId("slide-file").files[0];
      if (!file) throw new Error("Choose a whole-slide file.");
      showStatus("Preparing the slide thumbnail…");
      value = await jsonRequest("/api/uploads", {
        method: "POST",
        body: file,
        headers: {"Content-Type": "application/octet-stream", "X-WSI-Local": "1",
                  "X-File-Name": encodeURIComponent(file.name)}
      });
    } else {
      showStatus("Reading the whole-slide thumbnail…");
      value = await post("/api/previews", {source, path: byId("slide-path").value});
    }
    await showPreview(value);
    preview = value;
    showStatus("Thumbnail ready. Check the slide and question, then confirm.");
  } catch (error) {
    if (value) post("/api/previews/discard", {preview_id: value.preview_id}).catch(() => {});
    clearPreview(false);
    showStatus(error.message, true);
  } finally {
    busy = false;
    byId("progress-panel").hidden = true;
    confirmControls();
  }
}

function showProgress(job) {
  byId("progress-bar").value = job.progress;
  byId("progress-note").textContent = job.state === "done" ? "Complete" : job.state === "cancelled"
    ? "Cancelled" : job.state === "error" ? "Stopped" : "Step " + job.step + " of " + steps;
  const elapsed = job.result?.total_run_seconds ?? job.elapsed_seconds;
  byId("elapsed").textContent = "Total elapsed " + elapsed.toFixed(1) + " s";
  byId("gpt-elapsed").textContent = typeof job.gpt_elapsed_seconds === "number"
    ? "GPT request " + job.gpt_elapsed_seconds.toFixed(1) + " s" : "";
  const cancel = byId("cancel-button");
  const active = job.state === "running" || job.state === "cancelling";
  cancel.hidden = !active;
  cancel.disabled = pendingCancel || !job.cancellable;
  cancel.textContent = job.state === "cancelling" ? "Cancelling…" :
    !job.cancellable && typeof job.gpt_elapsed_seconds === "number" && job.step < steps
      ? "GPT in flight" : "Cancel review";
  showStatus(job.message, job.state === "error");
}

function inputChanged() {
  clearPreview(true);
  sourceFields();
}

form.elements.source.forEach((choice) => choice.addEventListener("change", inputChanged));
byId("slide-file").addEventListener("change", () => {
  clearPreview();
  if (byId("slide-file").files.length) preparePreview();
});
byId("slide-path").addEventListener("input", () => clearPreview());
byId("preview-button").addEventListener("click", preparePreview);
byId("clear-button").addEventListener("click", () => {
  clearPreview(true, true);
  byId("slide-path").value = "";
  sourceFields();
});
byId("new-review").addEventListener("click", () => {
  clearPreview(true, true);
  byId("slide-path").value = "";
  sourceFields();
  byId("preview-button").focus();
});

byId("cancel-button").addEventListener("click", async () => {
  if (!activeRun || pendingCancel) return;
  pendingCancel = true;
  const jobId = activeRun;
  byId("cancel-button").disabled = true;
  try {
    const job = await post("/api/runs/" + jobId + "/cancel", {});
    if (activeRun === jobId) showProgress(job);
  } catch (error) {
    showStatus(error.message, true);
  } finally {
    pendingCancel = false;
  }
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!preview || busy || activeRun) return;
  busy = true;
  const clicked = performance.now();
  const data = {preview_id: preview.preview_id, question: byId("question").value,
                live: byId("ask-gpt").checked};
  confirmControls();
  byId("progress-panel").hidden = false;
  byId("progress-bar").value = 0;
  byId("progress-note").textContent = "Starting";
  byId("elapsed").textContent = "Total elapsed 0.0 s";
  byId("gpt-elapsed").textContent = "";
  const ticker = setInterval(() => {
    if (!activeRun) byId("elapsed").textContent = "Total elapsed " + ((performance.now() - clicked) / 1000).toFixed(1) + " s";
  }, 250);
  try {
    const {job_id} = await post("/api/runs", data);
    activeRun = job_id;
    preview = null;
    showStatus("Preparing slide review…");
    let job;
    do {
      job = await jsonRequest("/api/runs/" + job_id);
      showProgress(job);
      if (job.state === "running" || job.state === "cancelling") await delay(450);
    } while (job.state === "running" || job.state === "cancelling");
    if (job.state === "done") displayResult(job);
    else {
      byId("preview-name").textContent = "Preview a slide";
      byId("preview-meta").textContent = "Choose a source to start another review.";
      byId("preview-image-button").hidden = true;
    }
  } catch (error) {
    showStatus(error.message, true);
  } finally {
    clearInterval(ticker);
    activeRun = null;
    busy = false;
    byId("cancel-button").hidden = true;
    confirmControls();
  }
});

jsonRequest("/api/config").then((config) => {
  byId("question").value = config.question;
  byId("gpt-options").hidden = !config.live_enabled;
  byId("mode").textContent = config.live_enabled ? "GPT available" : "Offline review";
  steps = config.steps;
  byId("progress-bar").max = steps;
  sourceFields();
  confirmControls();
}).catch((error) => showStatus(error.message, true));
