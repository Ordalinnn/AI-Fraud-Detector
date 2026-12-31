"use strict";

// What the extension keeps of the last checked text: only in
// chrome.storage.session, until the "clear" button or the end of the browser.
// Runs the real popup.html scripts and background.js on small stand-ins for
// the page and for chrome.* (no jsdom needed).
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const EXT = path.join(__dirname, "..");
const read = (f) => fs.readFileSync(path.join(EXT, f), "utf8");
const HTML = read("popup.html");
const TEXT = "Срочно! Ваша карта заблокирована, назовите код из SMS http://secure-login.xyz";
const MARKS = ["Срочно", "secure-login"]; // parts of TEXT to look for
const OLD = { lastText: TEXT, lastResult: { pct: 90 } };
const settle = () => new Promise((r) => setTimeout(r, 5));
const has = (value) => MARKS.some((m) => JSON.stringify(value).includes(m));

function area(data) {
  return {
    data,
    get(keys, cb) {
      const defaults = typeof keys === "object" && !Array.isArray(keys) ? keys : {};
      const names = typeof keys === "string" ? [keys] : Array.isArray(keys) ? keys : Object.keys(keys);
      const out = { ...defaults };
      for (const k of names) if (k in data) out[k] = structuredClone(data[k]);
      cb(out);
    },
    set(values, cb) { Object.assign(data, JSON.parse(JSON.stringify(values))); if (cb) cb(); },
    remove(keys, cb) { for (const k of [].concat(keys)) delete data[k]; if (cb) cb(); },
  };
}

// session: false = Chrome before 102
function browser({ local = {}, session = true } = {}) {
  const on = {};
  const event = (name) => ({ addListener: (f) => { on[name] = f; } });
  const shown = [];
  const storage = { local: area({ lang: "ru", ...local }), onChanged: event("changed") };
  if (session) storage.session = area({});
  const chrome = {
    storage,
    runtime: { getURL: (f) => f, getManifest: () => JSON.parse(read("manifest.json")), onInstalled: event("installed"), onMessage: event("message") },
    contextMenus: { onClicked: event("menu"), removeAll: (cb) => cb(), create() {}, update() {} },
    notifications: { create: (id, n) => shown.push(n) },
    tabs: { query: (q, cb) => cb([]) },
  };
  return { chrome, on, shown, storage };
}

function run(files, b, extra = {}) {
  const ctx = vm.createContext({ chrome: b.chrome, console: { warn() {} }, setTimeout, URL, fetch: () => Promise.reject(new Error("no model")), ...extra });
  vm.runInContext("self = globalThis", ctx);
  const load = (...names) => names.forEach((f) => vm.runInContext(read(f), ctx, { filename: f }));
  ctx.importScripts = load;
  load(...files);
}

class El {
  constructor(tag, cls = "") { this.tag = tag; this.className = cls; this.children = []; this.own = ""; this.value = ""; this.on = {}; }
  get classList() {
    const names = () => new Set(this.className.split(" ").filter(Boolean));
    const put = (s) => { this.className = [...s].join(" "); };
    return {
      contains: (c) => names().has(c),
      add: (c) => put(names().add(c)),
      remove: (c) => { const s = names(); s.delete(c); put(s); },
      toggle: (c, on) => { const s = names(); if (on) s.add(c); else s.delete(c); put(s); },
    };
  }
  get textContent() { return this.own + this.children.map((c) => c.textContent).join(""); }
  set textContent(v) { this.children = v === "" ? [] : [{ textContent: String(v) }]; }
  get firstChild() { return this.children[0]; }
  appendChild(c) { this.children.push(c); }
  removeChild(c) { this.children.splice(this.children.indexOf(c), 1); }
  addEventListener(type, f) { this.on[type] = f; }
  focus() { El.focused = this; }
}

async function openPopup(b) {
  const els = {};
  for (const [, tag, attrs] of HTML.matchAll(/<(\w+)((?:\s[^<>]*)?)>/g)) {
    const id = /\bid="(\w+)"/.exec(attrs);
    if (id) els[id[1]] = new El(tag, (/class="([^"]*)"/.exec(attrs) || [])[1]);
  }
  const document = {
    documentElement: {}, body: new El("body", "loading"),
    getElementById: (id) => els[id] || null,
    createElement: (tag) => new El(tag),
    createTextNode: (t) => ({ textContent: t }),
  };
  run([...HTML.matchAll(/<script src="([^"]+)"/g)].map((m) => m[1]), b, { document });
  await settle();
  const popup = {
    els,
    fire: async (id, type = "click") => { await els[id].on[type](); await settle(); },
    check: async (text) => { els.input.value = text; await popup.fire("analyzeBtn"); },
    shows: () => !els.result.classList.contains("hidden"),
    allText: () => Object.values(els).map((e) => e.textContent + e.value),
  };
  return popup;
}

async function rightClick(b) {
  run(["background.js"], b);
  await b.on.menu({ menuItemId: "check-fraud-selection", selectionText: TEXT });
  await settle();
}

test("popup: the last check is kept for the session only, never in storage.local", async () => {
  const b = browser();
  const popup = await openPopup(b);
  await popup.check(TEXT);
  assert.ok(popup.shows());
  assert.equal(b.storage.session.data.lastText, TEXT);
  assert.deepEqual(Object.keys(b.storage.local.data), ["lang"]);

  const again = await openPopup(b);
  assert.equal(again.els.input.value, TEXT);
  assert.ok(again.shows());
});

test("right-click: the popup gets the result, storage.local gets nothing", async () => {
  const b = browser();
  await rightClick(b);
  assert.equal(b.shown.length, 1);
  assert.deepEqual(Object.keys(b.storage.local.data), ["lang"]);
  const popup = await openPopup(b);
  assert.equal(popup.els.input.value, TEXT);
  assert.ok(popup.shows());
});

test("a browser without storage.session: checks work, the text is not kept at all", async () => {
  const b = browser({ session: false });
  await rightClick(b);
  assert.equal(b.shown.length, 1);
  const popup = await openPopup(b);
  assert.ok(!popup.shows());
  await popup.check(TEXT);
  assert.ok(popup.shows());
  assert.deepEqual(Object.keys(b.storage.local.data), ["lang"]);
  await popup.fire("clearCheckBtn");
  assert.ok(!popup.shows());
});

test("the background worker deletes the text older versions left in storage.local", () => {
  const mistakes = [{ text: "marked", label: 0 }];
  const b = browser({ local: { ...OLD, mistakes, autoscan: false } });
  run(["background.js"], b);
  assert.deepEqual(b.storage.local.data, { lang: "ru", mistakes, autoscan: false });
});

test("the clear button empties the storage, the text box and the shown result", async () => {
  const b = browser();
  const popup = await openPopup(b);
  await popup.check(TEXT);
  assert.ok(has(popup.allText()));
  await popup.fire("clearCheckBtn");
  assert.deepEqual(b.storage.session.data, {});
  assert.equal(popup.els.input.value, "");
  assert.ok(!popup.shows());
  assert.ok(!has(popup.allText()), "no part of the message is left in the popup");
  assert.equal(El.focused, popup.els.input, "the keyboard focus is not lost with the hidden button");

  // Nothing brings it back: neither a language switch nor opening the popup again.
  popup.els.langSelect.value = "kz";
  await popup.fire("langSelect", "change");
  assert.ok(!popup.shows());
  const again = await openPopup(b);
  assert.equal(again.els.input.value, "");
  assert.ok(!again.shows());
});

test("the clear button is a real button inside the result, named in all three languages", async () => {
  const result = HTML.slice(HTML.indexOf('id="result"'), HTML.indexOf('class="autoscan"'));
  assert.match(result, /<button id="clearCheckBtn" class="secondary-btn" type="button">/);
  const popup = await openPopup(browser());
  const names = [];
  for (const lang of ["kz", "ru", "en"]) {
    popup.els.langSelect.value = lang;
    await popup.fire("langSelect", "change");
    names.push(popup.els.clearCheckBtn.textContent);
  }
  assert.deepEqual(names, ["Мәтін мен нәтижені жою", "Удалить текст и результат", "Clear text and result"]);
});
