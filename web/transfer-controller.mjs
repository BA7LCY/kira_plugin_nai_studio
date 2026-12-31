/* Copyright (c) 2026 BA7LCY. MIT License. */
// The transfer panel is only a view over TransferClient. All durable state and
// network work stay in the client so a refresh can always rebuild this view.

const ACTIVE = new Set(["uploading", "ready", "committing", "building", "downloading", "saving"]);
const PAUSABLE = new Set(["uploading", "ready", "building", "downloading"]);
const KIND_KEYS = {
  presets: "transferKindPresets",
  asset: "transferKindAsset",
  backup: "transferKindBackup",
  gallery: "transferKindGallery",
};

export function transferProgress(record) {
  const upload = record.type === "upload";
  const total = Number(record.size) || 0;
  let done = upload ? Number(record.uploadedBytes) || 0 : Number(record.downloadedBytes) || 0;
  if (!upload && record.state === "done") done = total;
  if (!upload && ["saving", "downloaded"].includes(record.state) && total) done = total;
  if (!upload && record.state === "building" && !total) {
    return { done: Number(record.builtBytes) || 0, total: 0, percent: null, unknown: true };
  }
  const percent = total > 0 ? Math.max(0, Math.min(100, Math.round((done / total) * 100))) : null;
  return { done, total, percent, unknown: percent === null };
}

export function transferStateKey(record) {
  if (record.state === "failed") return record.serverState === "failed" ? "transferStateFailedServer" : "transferStateFailed";
  return "transferState_" + record.state;
}

export function formatTransferBytes(value) {
  const bytes = Number(value) || 0;
  if (bytes >= 1024 * 1024 * 1024) return (bytes / (1024 * 1024 * 1024)).toFixed(2) + " GB";
  if (bytes >= 1024 * 1024) return (bytes / (1024 * 1024)).toFixed(1) + " MB";
  if (bytes >= 1024) return (bytes / 1024).toFixed(1) + " KB";
  return bytes + " B";
}

export function createTransferController({ root, dialog, client, t, onCompleted = () => {}, onChanged = () => {}, confirm = async () => true, toast = () => {} }) {
  if (!root || !dialog || !client) throw new TypeError("传输面板需要页面、对话框和传输客户端");
  const get = id => root.querySelector("#" + id);
  const list = get("transfer-list");
  const badge = get("transfer-badge");
  const statusLine = get("transfer-status");
  const sourceInput = get("transfer-source");
  let records = [];
  let previous = new Map();
  let initialized = false;
  let sourceFor = null;

  function status(message) {
    if (statusLine) statusLine.textContent = message || "";
    if (message) toast(message);
  }

  function stateText(record) {
    return t(transferStateKey(record));
  }

  function actionButton(action, label, id, tone = "") {
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.transferAction = action;
    button.dataset.id = id;
    button.textContent = label;
    if (tone) button.className = tone;
    return button;
  }

  function renderCard(record) {
    const card = document.createElement("article");
    card.className = "transfer-card";
    card.dataset.id = record.id;
    const head = document.createElement("div");
    head.className = "transfer-card-head";
    const title = document.createElement("div");
    title.className = "transfer-title";
    const name = document.createElement("strong");
    name.textContent = record.filename || "transfer";
    name.title = record.filename || "";
    const kind = document.createElement("span");
    kind.className = "transfer-kind";
    kind.textContent = t(KIND_KEYS[record.kind] || "transferKindFile");
    title.append(name, kind);
    const state = document.createElement("span");
    state.className = "transfer-state" + (record.state === "failed" ? " failed" : record.state === "done" || record.state === "committed" ? " done" : "");
    state.textContent = stateText(record);
    head.append(title, state);

    const progress = transferProgress(record);
    const track = document.createElement("div");
    track.className = "transfer-progress" + (progress.unknown ? " unknown" : "");
    track.setAttribute("role", "progressbar");
    track.setAttribute("aria-label", name.textContent);
    track.setAttribute("aria-valuemin", "0");
    track.setAttribute("aria-valuemax", "100");
    if (progress.percent !== null) track.setAttribute("aria-valuenow", String(progress.percent));
    const fill = document.createElement("span");
    fill.style.width = (progress.percent ?? 35) + "%";
    track.append(fill);

    const meta = document.createElement("div");
    meta.className = "transfer-meta";
    const amount = document.createElement("span");
    if (progress.total > 0) {
      amount.textContent = formatTransferBytes(progress.done) + " / " + formatTransferBytes(progress.total);
    } else if (progress.done > 0) {
      amount.textContent = t("transferBuilt") + " " + formatTransferBytes(progress.done);
    } else {
      amount.textContent = record.type === "upload" ? t("transferWaiting") : t("transferBuilding");
    }
    const percent = document.createElement("span");
    percent.textContent = progress.percent === null ? (progress.unknown ? "…" : "") : progress.percent + "%";
    meta.append(amount, percent);

    const error = document.createElement("p");
    error.className = "transfer-error";
    error.textContent = record.error || "";
    error.hidden = !record.error;

    const actions = document.createElement("div");
    actions.className = "transfer-card-actions";
    const id = record.id;
    if (PAUSABLE.has(record.state)) actions.append(actionButton("pause", t("transferPause"), id));
    if (record.state === "paused") actions.append(actionButton("resume", t("transferResume"), id));
    if (record.state === "needs-source") actions.append(actionButton("source", t("transferPickSource"), id));
    if (record.state === "failed") {
      if (record.type === "upload" && record.serverState === "failed") {
        actions.append(actionButton("restart", t("transferRestart"), id, "danger"));
      } else {
        actions.append(actionButton("retry", t("transferRetry"), id));
      }
    }
    if (record.state === "downloaded") actions.append(actionButton("save", t("transferSave"), id, "primary"));
    if (record.state === "committing") {
      // The server commit is durable and cannot be cancelled by deleting a
      // session. Keep the card so the result remains visible after a reload.
    } else if (record.state === "done" || record.state === "committed") {
      actions.append(actionButton("remove", t("transferRemove"), id));
    } else {
      actions.append(actionButton("remove", t("transferDelete"), id, "danger"));
    }
    card.append(head, track, meta, error, actions);
    return card;
  }

  function render() {
    if (!initialized) return;
    list.replaceChildren(...records.map(renderCard));
    const empty = get("transfer-empty");
    if (empty) empty.hidden = records.length > 0;
    const opener = get("transfer-open");
    if (opener) opener.hidden = records.every(({ state }) => state === "done" || state === "committed");
    const active = records.filter(record => ACTIVE.has(record.state)).length;
    if (badge) {
      badge.hidden = active === 0;
      badge.textContent = String(active);
    }
    const count = get("transfer-count");
    if (count) count.textContent = records.length ? t("transferCount").replace("{count}", String(records.length)) : "";
    const clean = get("transfer-clean");
    if (clean) clean.disabled = !records.some(record => record.state === "done" || record.state === "committed");
  }

  function update(next) {
    records = Array.isArray(next) ? next : client.sorted();
    const completed = [];
    for (const record of records) {
      const before = previous.get(record.id);
      if (before && before !== "committed" && record.state === "committed") completed.push(record);
      previous.set(record.id, record.state);
    }
    render();
    try { onChanged(records); } catch (_) { /* observers must not break the panel */ }
    if (completed.length) {
      Promise.resolve().then(() => onCompleted(completed)).catch(() => {});
    }
  }

  async function init() {
    try {
      await client.init();
      initialized = true;
      update(client.sorted());
      await client.cleanup();
      await client.resumeIncomplete();
      update(client.sorted());
    } catch (error) {
      initialized = true;
      update(client.sorted());
      status(error.message || t("transferFailed"));
    }
  }

  async function act(action, id) {
    const record = records.find(item => item.id === id);
    if (!record) return;
    try {
      if (action === "pause") await client.pause(id);
      else if (action === "resume") await client.resume(id);
      else if (action === "retry") await client.retry(id);
      else if (action === "save") await client.saveDownload(id);
      else if (action === "remove") {
        if (record.state === "committing") { status(t("transferCommittingLocked")); return; }
        const text = record.state === "done" || record.state === "committed" ? t("transferRemoveHint") : t("transferDeleteHint");
        if (!await confirm(t("transferDelete"), text)) return;
        await client.remove(id);
      } else if (action === "restart") {
        if (!await confirm(t("transferRestart"), t("transferRestartHint"))) return;
        await client.restart(id);
      } else if (action === "source") {
        sourceFor = id;
        sourceInput.value = "";
        sourceInput.click();
      }
    } catch (error) {
      status(error.message || t("transferFailed"));
    }
  }

  if (list) list.addEventListener("click", event => {
    const button = event.target.closest("[data-transfer-action]");
    if (!button) return;
    void act(button.dataset.transferAction, button.dataset.id);
  });
  if (sourceInput) sourceInput.addEventListener("change", async () => {
    const file = sourceInput.files?.[0];
    const id = sourceFor;
    sourceFor = null;
    if (!file || !id) return;
    try { await client.attachSource(id, file); }
    catch (error) { status(error.message || t("transferSourceError")); }
  });
  const close = () => { if (dialog.open) dialog.close(); };
  get("transfer-close")?.addEventListener("click", close);
  get("transfer-done")?.addEventListener("click", close);
  dialog.addEventListener("click", event => { if (event.target === dialog) close(); });
  get("transfer-clean")?.addEventListener("click", async () => {
    try { await client.clearFinished(); status(t("transferCleaned")); }
    catch (error) { status(error.message || t("transferFailed")); }
  });
  get("transfer-open")?.addEventListener("click", () => {
    if (!dialog.open) dialog.showModal();
    update(client.sorted());
  });

  client.onChange = next => update(next);
  return { init, open: () => { if (!dialog.open) dialog.showModal(); update(client.sorted()); }, close, update, render, client };
}
