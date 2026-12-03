#!/usr/bin/env node
/**
 * Prune the vendored Lucide bundle down to the icons this page actually uses.
 *
 * The plugin ships `web/vendor/lucide.min.js` (lucide 1.8.0, UMD, 388 KB, ~1600
 * icons) but the WebUI references a few dozen of them. The plugin page serves
 * assets with `cache-control: no-store` and without compression, so the full
 * table is paid on every single page view.
 *
 * This script strips the unused entries from the three places where the bundle
 * repeats icon data:
 *   1. the `const` chain of icon nodes,
 *   2. the `Object.freeze({...})` name table that `createIcons()` looks up,
 *   3. the `a.<Name>=<ident>` export list.
 *
 * The library code itself (createElement, createIcons and helpers) is copied
 * byte for byte, so rendering behaviour cannot drift. The rebuild is verified by
 * comparing every kept icon node against the untouched upstream build.
 *
 * Rebuild from the untouched upstream build kept in git:
 *   node web/vendor/prune-lucide.mjs            # rewrite web/vendor/lucide.min.js
 *   node web/vendor/prune-lucide.mjs --check    # fail when the subset is stale
 *   node web/vendor/prune-lucide.mjs --source <path-to-full-lucide.min.js>
 *
 * Add an icon to the page -> rerun this script, otherwise --check reports it.
 */

import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

const ROOT = path.resolve(import.meta.dirname, "../..");
const BUNDLE = path.join(ROOT, "web/vendor/lucide.min.js");
const INDEX = path.join(ROOT, "web/index.html");
const STUDIO = path.join(ROOT, "web/studio.js");
// Commit that vendored the untouched lucide 1.8.0 bundle ("本地开发基线").
const BASELINE = "b258042";
const UPSTREAM = "web/vendor/lucide.min.js";
const EXTRA_EXPORTS = ["createElement", "createIcons", "icons"];
const NOTE = [
  "/* Pruned build: only the icons referenced by web/index.html and web/studio.js are kept.",
  "   Renderer code is copied verbatim from lucide 1.8.0 (ISC, see lucide.LICENSE).",
  "   Rebuild with `node web/vendor/prune-lucide.mjs`. */",
].join("\n");

/** Split a minified expression list on commas that are not nested in code or strings. */
function splitTop(text) {
  const parts = [];
  let depth = 0;
  let quote = "";
  let start = 0;
  for (let index = 0; index < text.length; index += 1) {
    const char = text[index];
    if (quote) {
      if (char === "\\") index += 1;
      else if (char === quote) quote = "";
      continue;
    }
    if (char === '"' || char === "'" || char === "`") {
      quote = char;
      continue;
    }
    if (char === "(" || char === "[" || char === "{") depth += 1;
    else if (char === ")" || char === "]" || char === "}") depth -= 1;
    else if (char === "," && depth === 0) {
      parts.push(text.slice(start, index));
      start = index + 1;
    }
  }
  parts.push(text.slice(start));
  return parts;
}

/** Index of the bracket that closes the one at `open`. */
function findClosing(text, open, opener, closer) {
  let depth = 0;
  let quote = "";
  for (let index = open; index < text.length; index += 1) {
    const char = text[index];
    if (quote) {
      if (char === "\\") index += 1;
      else if (char === quote) quote = "";
      continue;
    }
    if (char === '"' || char === "'" || char === "`") {
      quote = char;
      continue;
    }
    if (char === opener) depth += 1;
    else if (char === closer && (depth -= 1) === 0) return index;
  }
  throw new Error(`unbalanced ${opener} at ${open}`);
}

/** lucide's own kebab-case -> PascalCase conversion; createIcons looks names up this way. */
function pascal(name) {
  return name
    .replace(/^([A-Z])|[\s-_]+(\w)/g, (_, head, tail) => (tail ? tail.toUpperCase() : head.toLowerCase()))
    .replace(/^./, (char) => char.toUpperCase());
}

/** Evaluate a UMD bundle and return the `lucide` global it installs. */
function evaluate(source, label) {
  const context = vm.createContext({});
  try {
    vm.runInContext(source, context, { filename: label, timeout: 10_000 });
  } catch (error) {
    throw new Error(`evaluating ${label} failed: ${error.message}`);
  }
  if (!context.lucide) throw new Error(`${label} did not expose a lucide global`);
  return context.lucide;
}

function upstreamSource(explicit) {
  if (explicit) return fs.readFileSync(explicit, "utf8");
  try {
    return execFileSync("git", ["-C", ROOT, "show", `${BASELINE}:${UPSTREAM}`], {
      encoding: "utf8",
      maxBuffer: 16 * 1024 * 1024,
    });
  } catch (error) {
    throw new Error(
      `cannot read the untouched bundle from git (${BASELINE}:${UPSTREAM}); ` +
        `pass --source <file> instead: ${error.message}`,
    );
  }
}

/** Every icon name the page can render, collected from the two static sources. */
function usedIconNames() {
  const html = fs.readFileSync(INDEX, "utf8");
  const studio = fs.readFileSync(STUDIO, "utf8");
  const names = new Set();
  for (const match of html.matchAll(/data-lucide="([^"]+)"/g)) names.add(match[1]);
  // icon("name") builds <i data-lucide="name"> at runtime.
  for (const match of studio.matchAll(/icon\("([^"]+)"\)/g)) names.add(match[1]);
  // button(action, iconName, id) and its ternaries.
  for (const match of studio.matchAll(/button\("[^"]*",\s*([^,]+),/g)) {
    for (const quoted of match[1].matchAll(/"([a-z0-9-]+)"/g)) names.add(quoted[1]);
  }
  // Category buttons pick their icon from this table, so icon() sees a variable.
  const table = studio.match(/const CATEGORY_ICONS = \{([^}]*)\}/);
  if (!table) throw new Error("category icon table (const CATEGORY_ICONS = {...}) not found");
  for (const quoted of table[1].matchAll(/"([^"]+)"/g)) names.add(quoted[1]);
  return names;
}

/** Build the pruned bundle text and verify it against the upstream build. */
function prune(source, required) {
  const full = evaluate(source, "upstream lucide");
  const missing = [...required].filter((name) => !full.icons[pascal(name)]);
  if (missing.length) throw new Error(`the page references unknown lucide icons: ${missing.join(", ")}`);
  const keepNames = new Set([...required].map(pascal));

  const firstIcon = source.search(/[,;]\s*[A-Za-z_$][\w$]*=\[\["/);
  if (firstIcon < 0) throw new Error("icon node table not found in the bundle");
  const chainStart = firstIcon + 1;
  const mapStart = source.indexOf("var Tu=Object.freeze({");
  if (mapStart < 0) throw new Error("icon name table not found in the bundle");
  const mapOpen = source.indexOf("{", source.indexOf("Object.freeze(", mapStart));
  const mapClose = findClosing(source, mapOpen, "{", "}");
  const exportStart = source.indexOf("a.", mapClose);
  if (exportStart < 0) throw new Error("export list not found in the bundle");
  const exportEnd = source.indexOf("}))", exportStart);
  if (exportEnd < 0) throw new Error("bundle epilogue not found");

  // The export list maps every icon name to the identifier that declares it.
  const exportItems = splitTop(source.slice(exportStart, exportEnd)).map((item) => item.trim());
  const identOf = new Map();
  for (const item of exportItems) {
    const match = /^a\.([A-Za-z_$][\w$]*)=([A-Za-z_$][\w$]*)$/.exec(item);
    if (match) identOf.set(match[1], match[2]);
  }
  const keepIdents = new Set();
  for (const name of keepNames) {
    const ident = identOf.get(name);
    if (!ident) throw new Error(`export list has no entry for icon ${name}`);
    keepIdents.add(ident);
  }

  const declarations = splitTop(source.slice(chainStart, mapStart).replace(/;$/, "")).map((part) => {
    const match = /^([A-Za-z_$][\w$]*)=/.exec(part.trim());
    if (!match) throw new Error(`unexpected icon declaration: ${part.slice(0, 60)}`);
    return { ident: match[1], text: part.trim() };
  });
  const kept = declarations.filter((item) => keepIdents.has(item.ident));
  if (kept.length !== keepIdents.size) {
    throw new Error(`kept ${kept.length} declarations for ${keepIdents.size} icons`);
  }

  const entries = splitTop(source.slice(mapOpen + 1, mapClose))
    .map((entry) => entry.trim())
    .filter((entry) => {
      if (entry === "__proto__:null") return true;
      const match = /^([A-Za-z_$][\w$]*):/.exec(entry);
      return Boolean(match && keepNames.has(match[1]));
    });
  if (entries.length !== keepNames.size + 1) {
    throw new Error(`name table kept ${entries.length} entries for ${keepNames.size} icons`);
  }

  const exports = exportItems.filter((item) => {
    const match = /^a\.([A-Za-z_$][\w$]*)=([A-Za-z_$][\w$]*)$/.exec(item);
    if (!match) throw new Error(`unexpected export entry: ${item.slice(0, 60)}`);
    return keepIdents.has(match[2]) || EXTRA_EXPORTS.includes(match[1]);
  });
  const exportNames = new Set(exports.map((item) => /^a\.([A-Za-z_$][\w$]*)=/.exec(item)[1]));
  for (const name of EXTRA_EXPORTS) {
    if (!exportNames.has(name)) throw new Error(`export ${name} was pruned`);
  }

  const licenseEnd = source.indexOf("*/") + 2;
  const pruned =
    source.slice(0, licenseEnd) +
    "\n" +
    NOTE +
    "\n" +
    source.slice(licenseEnd, chainStart) +
    kept.map((item) => item.text).join(",") +
    ";" +
    source.slice(mapStart, mapOpen) +
    "{" +
    entries.join(",") +
    "}" +
    source.slice(mapClose + 1, exportStart) +
    exports.join(",") +
    source.slice(exportEnd);

  // Prove the pruned bundle renders exactly the same icon nodes as upstream.
  const subset = evaluate(pruned, "pruned lucide");
  const keptCount = Object.keys(subset.icons).length;
  if (keptCount !== keepNames.size) {
    throw new Error(`pruned bundle exposes ${keptCount} icons, expected ${keepNames.size}`);
  }
  for (const name of keepNames) {
    const expected = JSON.stringify(full.icons[name]);
    const actual = JSON.stringify(subset.icons[name]);
    if (expected !== actual) throw new Error(`icon data changed while pruning: ${name}`);
  }
  if (typeof subset.createIcons !== "function" || typeof subset.createElement !== "function") {
    throw new Error("renderer exports are missing from the pruned bundle");
  }
  return { pruned, icons: keepNames.size };
}

/** Compare the bundle on disk with what the page currently needs. */
function check() {
  const required = usedIconNames();
  const keys = new Set([...required].map(pascal));
  const bundleText = fs.readFileSync(BUNDLE, "utf8");
  const current = evaluate(bundleText, "web/vendor/lucide.min.js");
  const full = evaluate(upstreamSource(), "upstream lucide");
  const problems = [];
  for (const key of keys) {
    if (!current.icons?.[key]) problems.push(`missing icon: ${key}`);
    else if (JSON.stringify(current.icons[key]) !== JSON.stringify(full.icons[key])) {
      problems.push(`icon data differs from upstream: ${key}`);
    }
  }
  for (const key of Object.keys(current.icons ?? {})) {
    if (!keys.has(key)) problems.push(`unused icon kept: ${key}`);
  }
  if (typeof current.createIcons !== "function") problems.push("createIcons export missing");
  if (typeof current.createElement !== "function") problems.push("createElement export missing");
  if (problems.length) {
    console.error(problems.join("\n"));
    process.exit(1);
  }
  console.log(
    `OK: ${required.size} icon names, ${Object.keys(current.icons).length} in the subset, ` +
      `${bundleText.length} bytes (upstream ${full.icons ? Object.keys(full.icons).length : "?"} icons)`,
  );
}

function main() {
  const args = process.argv.slice(2);
  if (args.includes("--check")) return check();
  const sourceIndex = args.indexOf("--source");
  const source = upstreamSource(sourceIndex >= 0 ? args[sourceIndex + 1] : "");
  const { pruned, icons } = prune(source, usedIconNames());
  fs.writeFileSync(BUNDLE, pruned, "utf8");
  console.log(
    `pruned ${icons} icons: ${source.length} -> ${pruned.length} bytes ` +
      `(${(100 * pruned.length / source.length).toFixed(1)}% of upstream)`,
  );
}

main();
