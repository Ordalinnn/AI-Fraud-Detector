// scorer.js (the character n-gram model: the site's "char" member inside
// ensemble.js, and the Android app's whole model) must give the SAME
// probabilities as scikit-learn (golden.tsv, shared with the Android test).
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const { CharScorer } = require("../scorer.js");

const ROOT = path.join(__dirname, "..", "..");
const MODEL = path.join(ROOT, "android/app/src/main/assets/char_model.tsv");
const scorer = CharScorer.parse(fs.readFileSync(MODEL, "utf8"));

function unescape(s) {
  return s.replace(/\\(.)/g, (_, c) => ({ t: "\t", n: "\n", r: "\r", "\\": "\\" }[c] ?? "\\" + c));
}

test("matches scikit-learn on the golden texts", () => {
  const lines = fs.readFileSync(path.join(ROOT, "android/app/src/test/resources/golden.tsv"), "utf8")
    .split("\n").filter((l) => l && !l.startsWith("# "));
  assert.ok(lines.length >= 300);
  let worst = 0;
  let worstText = "";
  for (const line of lines) {
    const tab = line.lastIndexOf("\t");
    const text = unescape(line.slice(0, tab));
    const diff = Math.abs(scorer.probability(text) - parseFloat(line.slice(tab + 1)));
    if (diff > worst) { worst = diff; worstText = text; }
  }
  assert.ok(worst < 1e-6, `max difference ${worst} on ${JSON.stringify(worstText)}`);
});

test("char_wb n-grams match scikit-learn", () => {
  assert.deepStrictEqual(scorer.ngrams("x"), [" x", "x ", " x "]);
  assert.deepStrictEqual(scorer.ngrams("Ab").slice(0, 6), [" a", "ab", "b ", " ab", "ab ", " ab "]);
});

test("scam is flagged, ordinary message is not, words explain why", () => {
  const scam = scorer.analyze("Срочно! Ваша карта заблокирована. Назовите код из SMS http://kaspi-login.xyz");
  const ok = scorer.analyze("Привет, урок математики перенесли на пятницу, не забудь тетрадь");
  assert.ok(scam.probability > 0.5, String(scam.probability));
  assert.ok(ok.probability < 0.5, String(ok.probability));
  assert.ok(scam.suspiciousWords.length > 0);
});

test("greetings and function words are not shown as suspicious, the score is untouched", () => {
  const text = "Здравствуйте, это служба безопасности банка. Срочно назовите код из SMS, чтобы отменить перевод.";
  const all = scorer.analyze(text, 50);
  for (const w of ["здравствуйте", "это", "из", "чтобы"]) assert.ok(!all.suspiciousWords.includes(w), w);
  assert.ok(all.suspiciousWords.includes("назовите"));
  assert.equal(scorer.analyze(text, 3).suspiciousWords.length, 3); // the next real words move up
  assert.equal(all.probability, scorer.probability(text));
  for (const t of ["Сәлеметсіз бе, сіздің картаңыз бұғатталды, үшін кодты айтыңыз", "Hello, please verify your account with the code"]) {
    const { suspiciousWords } = scorer.analyze(t, 50);
    for (const w of ["сәлеметсіз", "сіздің", "үшін", "бе", "hello", "please", "your", "with", "the"]) assert.ok(!suspiciousWords.includes(w), w);
  }
});
