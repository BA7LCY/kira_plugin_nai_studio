export const BACKUP_FILENAME = "nai-studio-creation.zip";

// 只接受已知格式和有限容量，不由文件名称或返回内容选择写入位置。
export function validBackupInfo(value) {
  return Boolean(value && value.version === 2 && value.mode === "append"
    && ["archive_bytes", "total_bytes", "document_bytes", "entries", "compression_ratio"]
      .every(key => Number.isSafeInteger(value[key]) && value[key] > 0));
}

export function backupFile(file, maximum) {
  if (!file || !Number.isSafeInteger(file.size) || file.size < 1 || file.size > maximum) throw new Error("backupFileError");
  return file;
}

export function validBackupOutcome(value) {
  if (!value || !Number.isSafeInteger(value.assets) || value.assets < 0 || !Number.isSafeInteger(value.recipes) || value.recipes < 0) return false;
  const identity = value => typeof value === "string" && /^[A-Za-z0-9_-]{1,80}$/.test(value);
  const gallery = Object.hasOwn(value, "gallery") || Object.hasOwn(value, "gallery_ids");
  if (gallery && (!Number.isSafeInteger(value.gallery) || value.gallery < 0)) return false;
  const groups = [[value.asset_ids, value.assets], [value.recipe_ids, value.recipes]];
  if (gallery) groups.push([value.gallery_ids, value.gallery]);
  return groups.every(([mapping, count]) =>
    mapping && typeof mapping === "object" && !Array.isArray(mapping) && Object.keys(mapping).length === count
    && Object.entries(mapping).every(([source, target]) => identity(source) && identity(target)))
    && (!gallery || new Set(Object.values(value.gallery_ids)).size === value.gallery);
}

export function downloadBackup(blob, filename = BACKUP_FILENAME) {
  const url = URL.createObjectURL(blob), link = document.createElement("a");
  try { link.href = url; link.download = filename; document.body.append(link); link.click(); }
  finally { link.remove(); setTimeout(() => URL.revokeObjectURL(url), 30000); }
}

export function createBackupController({ root, request, t, setBusy, isBusy, imported, download = downloadBackup }) {
  const get = id => root.querySelector(`#${id}`);
  let limits = null, operation = false, loading = null, importBlocked = false;
  function status(text) {
    const warning = t("backupImportUncertain");
    get("backup-status").textContent = importBlocked && !text.includes(warning)
      ? [text, warning].filter(Boolean).join(" — ") : text;
  }
  const hasGallery = () => typeof limits?.sections?.gallery === "string";
  function render() {
    get("backup-export").disabled = operation || isBusy() || !limits;
    get("backup-import").disabled = operation || isBusy() || !limits || importBlocked;
    get("backup-file").disabled = operation || isBusy() || importBlocked;
    get("backup-scope").textContent = t(hasGallery() ? "backupScopeGallery" : "backupScope");
    get("backup-limit").textContent = limits ? `${t("backupLimit")} ${limits.archive_bytes / 1048576} MB` : "";
  }
  async function load() {
    if (loading) return loading;
    loading = Promise.resolve().then(async () => {
      try {
        const value = await request("/creation-backup/info");
        if (!validBackupInfo(value)) throw new Error(t("backupResponseError"));
        limits = value; status(importBlocked ? t("backupImportUncertain") : "");
      } catch (error) { limits = null; status(error.message); }
      finally { loading = null; render(); }
    });
    return loading;
  }
  async function run(action) {
    if (operation || isBusy() || !limits) return;
    operation = true; setBusy(true); render(); status(t("backupWorking"));
    try { await action(); }
    catch (error) { status(error.message); }
    finally { operation = false; setBusy(false); render(); }
  }
  async function exportArchive() {
    await run(async () => {
      // 连接清单不含密钥；图库原图按原字节保存，只在后台声明能力后加入。
      const sections = ["assets", "recipes", "presets", "settings", "connections"];
      if (hasGallery()) sections.push("gallery");
      const value = await request(`/creation-backup/export?sections=${sections.join(",")}`, { responseType:"blob" });
      if (!(value instanceof Blob) || value.type !== "application/zip" || !value.size || value.size > limits.archive_bytes) throw new Error(t("backupResponseError"));
      await download(value, BACKUP_FILENAME); status(t("backupDownloaded"));
    });
  }
  function unconfirmed(error) {
    importBlocked = true;
    return new Error(`${t("backupImportUncertain")}: ${error.message || t("backupResponseError")}`);
  }
  async function importArchive() {
    if (operation || isBusy() || !limits || importBlocked) return;
    let file;
    try { file = backupFile(get("backup-file").files?.[0], limits.archive_bytes); }
    catch (error) { status(t(error.message)); return; }
    await run(async () => {
      let value;
      try { value = await request("/creation-backup/import", { method:"POST", headers:{ "Content-Type":"application/zip" }, body:file }); }
      catch (error) {
        // 冲突可能在部分段已提交后返回；断连、网关失败和未知结果都不能重放整库。
        const code = error.status;
        if (!Number.isSafeInteger(code) || code <= 0 || code === 409 || code >= 500) throw unconfirmed(error);
        throw error;
      }
      if (!validBackupOutcome(value)) throw unconfirmed(new Error(t("backupResponseError")));
      get("backup-file").value = "";
      const counts = [`${value.recipes} ${t("recipeCount")}`, `${value.assets} ${t("assetCount")}`];
      if (Object.hasOwn(value, "gallery")) counts.push(`${value.gallery} ${t("galleryCount")}`);
      const warning = value.applied?.applied === false ? ` — ${t("backupSettingsNotApplied")}` : "";
      const done = `${t("backupImported")}: ${counts.join(" / ")}${warning}`;
      status(done);
      try { await imported?.(value); }
      catch (error) { status(`${done} — ${t("backupRefreshFailed")}: ${error.message}`); }
    });
  }
  get("backup-export").onclick = exportArchive;
  get("backup-import").onclick = importArchive;
  render();
  return { load, render, exportArchive, importArchive };
}
