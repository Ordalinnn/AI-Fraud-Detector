// normalize.js detransliterate() must turn every text into exactly what
// translit.py does (translit_golden.json, scripts/write_translit_js.py):
// tricky cases, every training message (none may change) and Latin-script
// copies of training messages in six spellings.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { normalizeText, detransliterate, analyseTranslit } = require("../normalize.js");
const { extractFeatures, analyzeText, isCodeNotification, hasWarningLanguage } = require("../detector.js");

const golden = JSON.parse(fs.readFileSync(path.join(__dirname, "translit_golden.json"), "utf8"));

test("golden file covers the training messages and the six spellings", () => {
  assert.ok(golden.texts.length >= 3000, String(golden.texts.length));
  assert.equal(golden.conventions.length, 6);
  assert.ok(golden.analysis.filter((a) => a.convert).length >= 500);
});

test("same text as translit.py on every golden text", () => {
  const bad = [];
  golden.texts.forEach((t, i) => {
    const norm = normalizeText(t);
    if (norm !== golden.normalized[i]) bad.push(`normalize: ${JSON.stringify(t).slice(0, 80)}`);
    const got = detransliterate(golden.normalized[i]);
    if (got !== golden.expected[i]) bad.push(`${JSON.stringify(t).slice(0, 80)}: ${JSON.stringify(got).slice(0, 80)} != ${JSON.stringify(golden.expected[i]).slice(0, 80)}`);
    const a = analyseTranslit(golden.normalized[i]);
    for (const k of Object.keys(golden.analysis[i])) {
      if (a[k] !== golden.analysis[i][k]) bad.push(`${k} on ${JSON.stringify(t).slice(0, 60)}: ${a[k]} != ${golden.analysis[i][k]}`);
    }
  });
  assert.deepEqual(bad.slice(0, 10), []);
});

test("English is left alone, Latin-letter Russian and Kazakh are read as Cyrillic", () => {
  for (const t of ["Sorry, I'll call later", "URGENT! Your Kaspi card is blocked, send the code now"]) {
    assert.equal(detransliterate(t), t);
  }
  assert.equal(detransliterate("Vasha karta zablokirovana, srochno soobshchite kod"),
    "Ваша карта заблокирована, срочно сообщите код");
  assert.equal(detransliterate("Sizdiñ kartañız buğattaldı"), "Сіздің картаңыз бұғатталды");
  // links and brand names stay as they are
  assert.match(detransliterate("Vasha karta zablokirovana, srochno: kaspi-help.xyz/login"), /kaspi-help\.xyz\/login$/);
  assert.match(detransliterate("Pozvonite v Kaspi Bank srochno, vasha karta"), /Kaspi Bank/);
});

test("the rule features read a Latin-letter scam like the Cyrillic one", () => {
  const cyr = extractFeatures("Срочно! Ваша карта заблокирована, назовите код");
  const lat = extractFeatures("Srochno! Vasha karta zablokirovana, nazovite kod");
  for (const k of ["urgentCount", "secretCount", "moneyCount", "threatCount"]) assert.equal(lat[k], cyr[k], k);
  assert.ok(analyzeText("Srochno! Vasha karta zablokirovana, nazovite kod").reasons.includes("urgentCount"));
});

test("the code-SMS and warning checks read Latin letters like Cyrillic", () => {
  assert.ok(isCodeNotification("Kod podtverzhdeniya: 482910. Nikomu ne soobshchayte etot kod."));
  assert.ok(isCodeNotification("Rastau kody: 482910. Bul kodty eshkimge aitpanyz."));
  assert.ok(!isCodeNotification("Kod: 4821. Nazovite ego operatoru banka dlya otmeny operatsii."));
  assert.ok(hasWarningLanguage("Ostorozhno, moshenniki! Nikomu ne soobshchayte kod iz SMS."));
  assert.ok(analyzeText("Kod podtverzhdeniya: 482910. Nikomu ne soobshchayte etot kod.").codeNotification);
});
