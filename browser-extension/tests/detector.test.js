"use strict";

// Minimal test suite for detector.js using Node's built-in test runner
// (node:test / node:assert) so no extra dependency or build step is
// needed — run with `node --test` from browser-extension/.
//
// detector.js is a classic script (not a module): it attaches itself to
// `self.FraudDetector` for compatibility with the MV3 service worker /
// popup context. Node doesn't define `self` globally, so we alias it to
// `globalThis` before requiring the script, exactly as a browser worker
// would provide it.
const test = require("node:test");
const assert = require("node:assert/strict");

globalThis.self = globalThis;
require("../detector.js");
const { FraudDetector } = globalThis;

test("flags an obvious scam message as fraud", () => {
  const result = FraudDetector.analyzeText(
    "Срочно! Ваша карта заблокирована, отправьте код подтверждения на http://kaspi-verify.xyz"
  );
  assert.ok(result.isFraud);
  assert.ok(result.prob > 0.5);
  assert.ok(result.reasons.length > 0);
});

test("does not flag an ordinary safe message", () => {
  const result = FraudDetector.analyzeText("Привет, как дела? Встретимся завтра в 9:00.");
  assert.equal(result.isFraud, false);
});

test("detects brand impersonation via homoglyph domain", () => {
  const result = FraudDetector.analyzeText("confirm your account at http://kаspi.kz/login now");
  const impersonated = result.domainInfo.some((d) =>
    d.flags.some((f) => f.labelKey === "impersonates" && f.brand === "kaspi.kz")
  );
  assert.ok(impersonated);
});

test("known real brand domain is not flagged as impersonation", () => {
  const result = FraudDetector.analyzeText(
    "ваш чек по оплате доступен по ссылке https://kaspi.kz/receipt"
  );
  const impersonated = result.domainInfo.some((d) =>
    d.flags.some((f) => f.labelKey === "impersonates")
  );
  assert.equal(impersonated, false);
});

test("gracefully handles non-string input instead of throwing", () => {
  assert.doesNotThrow(() => FraudDetector.analyzeText(null));
  assert.doesNotThrow(() => FraudDetector.analyzeText(undefined));
  const result = FraudDetector.analyzeText(undefined);
  assert.equal(result.isFraud, false);
});

test("text-statistics features (digit/exclamation/uppercase/length/word counts) are populated", () => {
  const { extractFeatures } = require("../detector.js");
  const f = extractFeatures("URGENT!! Send code 1234 NOW!!!");
  assert.equal(f.digitCount, 4);
  assert.equal(f.exclamationCount, 5);
  assert.ok(f.uppercaseCount > 0);
  assert.equal(f.textLength, "URGENT!! Send code 1234 NOW!!!".length);
  assert.equal(f.wordCount, 5);
  assert.ok(f.avgWordLength > 0);
});

test("empty text yields zeroed text-statistics features without crashing", () => {
  const { extractFeatures } = require("../detector.js");
  const f = extractFeatures("");
  assert.equal(f.digitCount, 0);
  assert.equal(f.exclamationCount, 0);
  assert.equal(f.uppercaseCount, 0);
  assert.equal(f.textLength, 0);
  assert.equal(f.wordCount, 0);
  assert.equal(f.avgWordLength, 0);
});

test("many digits/uppercase/exclamation marks push the score up and surface as reasons", () => {
  const result = FraudDetector.analyzeText("URGENT!!! CALL 12345678900 NOW!!!");
  assert.ok(result.reasons.includes("digitCount"));
  assert.ok(result.reasons.includes("exclamationCount"));
  assert.ok(result.reasons.includes("uppercaseCount"));
});

test("wordCount/textLength/avgWordLength never appear as reasons (mirrors fraud_logic's irrelevant set)", () => {
  const result = FraudDetector.analyzeText("this is a perfectly ordinary safe message about the weather today");
  assert.ok(!result.reasons.includes("wordCount"));
  assert.ok(!result.reasons.includes("textLength"));
  assert.ok(!result.reasons.includes("avgWordLength"));
});

test("lrScore() (the ported LogisticRegression member) returns a valid probability", () => {
  const { extractFeatures, lrScore } = require("../detector.js");
  for (const text of ["", "hello there", "URGENT send code now http://bad.xyz"]) {
    const p = lrScore(extractFeatures(text));
    assert.ok(p >= 0 && p <= 1, `lrScore(${JSON.stringify(text)}) = ${p} out of [0,1]`);
  }
});

test("an ordinary greeting stays safe, both in lrScore alone and in the blended analyzeText() result", () => {
  // This test used to lock in a known artifact: the ported LR member alone
  // gave this plain, link-free Cyrillic greeting >90% fraud probability,
  // which is why LR_BLEND_WEIGHT was kept at 0.2 (see detector.js's header).
  // After the coefficients were re-extracted in the parity update the
  // artifact is gone (LR alone now scores it ~4.5%), so the test asserts the
  // behaviour we actually want. LR_BLEND_WEIGHT is deliberately unchanged
  // here; raising it should be a separate, measured decision.
  const { extractFeatures, lrScore } = require("../detector.js");
  const text = "Привет, как дела? Встретимся завтра в 9:00.";
  const isolatedLrProb = lrScore(extractFeatures(text));
  assert.ok(isolatedLrProb < 0.5, `LR alone should not flag an ordinary greeting, got ${isolatedLrProb}`);

  const result = FraudDetector.analyzeText(text);
  assert.equal(result.isFraud, false);
  assert.ok(result.prob < 0.5);
});

// =========================
// Internal helpers exported for testability (mirrors tests/test_fraud_logic.py)
// =========================
test("short brand cores (vtb/dhl) are not fuzzy-matched via edit distance", () => {
  const { brandImpersonation } = require("../detector.js");
  assert.equal(brandImpersonation("vth.com"), null);
  assert.equal(brandImpersonation("dgl-tracking.com"), null);
});

test("single-character typosquat domains are flagged via Levenshtein distance", () => {
  const { brandImpersonation } = require("../detector.js");
  assert.equal(brandImpersonation("kasp1-login.xyz"), "kaspi.kz");
  assert.equal(brandImpersonation("paypa1-secure.com"), "paypal.com");
});

test("genuine addresses sharing a core name do not flag each other", () => {
  const { brandImpersonation, domainFlags, extractFeatures } = require("../detector.js");
  for (const site of ["kaspi.kz", "kaspibank.kz", "vtb.ru", "vtb-bank.kz", "kazpost.kz", "qazpost.kz"]) {
    for (const d of [site, "www2." + site, "online.my." + site]) {
      assert.equal(brandImpersonation(d), null, d);
      assert.ok(!domainFlags(d).some((f) => f.labelKey === "impersonates"), d);
    }
  }
  const f = extractFeatures("Отследите посылку: https://qazpost.kz/track, оплата на kaspibank.kz");
  assert.deepEqual(f.domains, ["qazpost.kz", "kaspibank.kz"]);
  assert.equal(f.brandFlag, 0);
});

test("look-alikes of genuine aliases are flagged under the well-known brand", () => {
  const { brandImpersonation } = require("../detector.js");
  // the same list as in tests/test_fraud_logic.py
  for (const [d, brand] of Object.entries({
    "kaspibank-login.xyz": "kaspi.kz",
    "kaspi-bank-secure.xyz": "kaspi.kz",
    "kaspibank.kz.login.top": "kaspi.kz",
    "kasp1bank.kz": "kaspi.kz",
    "kaspibаnk.kz": "kaspi.kz", // Cyrillic а
    "vtb-bank-kz.top": "vtb.ru",
    "vtb-bank.kz-pay.top": "vtb.ru",
    "qazp0st.kz": "kazpost.kz",
    "qazpost-delivery.xyz": "kazpost.kz",
    "qаzpost.kz": "kazpost.kz", // Cyrillic а
    "kazpost-delivery.xyz": "kazpost.kz",
  })) assert.equal(brandImpersonation(d), brand, d);
});

test("the abandoned sberbank.kz is no longer trusted", () => {
  const { brandImpersonation, isCodeNotification } = require("../detector.js");
  assert.equal(brandImpersonation("sberbank.ru"), null);
  assert.equal(brandImpersonation("online.sberbank.ru"), null);
  for (const d of ["sberbank.kz", "online.sberbank.kz", "sberbank-kz.top", "sberbаnk.ru", "sberbamk.kz"]) {
    assert.equal(brandImpersonation(d), "sberbank.ru", d);
  }
  assert.equal(isCodeNotification("Ваш код 4821. Никому не сообщайте. sberbank.kz"), false);
  assert.equal(isCodeNotification("Ваш код 4821. Никому не сообщайте. sberbank.ru"), true);
});

test("getDomain() does not strip a non-leading www. substring", () => {
  const { getDomain } = require("../detector.js");
  assert.equal(getDomain("http://kaspi-www.secure-login.xyz/path"), "kaspi-www.secure-login.xyz");
});

test("getDomain() strips protocol and path", () => {
  const { getDomain } = require("../detector.js");
  assert.equal(getDomain("https://www.example.com/path?x=1"), "example.com");
  assert.equal(getDomain("http://secure-login.xyz"), "secure-login.xyz");
});

test("getDomain() strips trailing punctuation and a port", () => {
  // A link ending a sentence or carrying a port used to keep it in the
  // "domain", which silently disabled the suspicious-TLD check.
  const { getDomain } = require("../detector.js");
  assert.equal(getDomain("http://secure-login.xyz."), "secure-login.xyz");
  assert.equal(getDomain("http://secure-login.xyz:8443/login"), "secure-login.xyz");
});

test("extractUrls() finds http and www links", () => {
  const { extractUrls } = require("../detector.js");
  const urls = extractUrls("visit http://a.com or www.b.com today");
  assert.equal(urls.length, 2);
});

test("bare domain is detected without a protocol", () => {
  const { extractBareDomains } = require("../detector.js");
  const domains = extractBareDomains("проверьте на check-tech-base.ru прямо сейчас", []);
  assert.ok(domains.includes("check-tech-base.ru"));
});

test("bare domain is not double-counted when also a full URL", () => {
  const { extractUrls, extractBareDomains } = require("../detector.js");
  const urls = extractUrls("visit http://check-tech-base.ru/verify now");
  const bare = extractBareDomains("visit http://check-tech-base.ru/verify now", urls);
  assert.deepEqual(bare, []);
});

test("domainFlags() flags critical severity for brand impersonation", () => {
  const { domainFlags } = require("../detector.js");
  const flags = domainFlags("kaspi-login.xyz");
  assert.ok(flags.some((f) => f.severity === "critical"));
  assert.ok(flags.some((f) => f.labelKey === "impersonates" && f.brand === "kaspi.kz"));
});

test("domainFlags() flags non-Latin domains as critical even without a known brand match", () => {
  const { domainFlags, brandImpersonation } = require("../detector.js");
  const nonLatinDomain = "асmе-shop.com"; // Cyrillic а/е, not a known brand core
  assert.equal(brandImpersonation(nonLatinDomain), null);
  const flags = domainFlags(nonLatinDomain);
  assert.ok(flags.some((f) => f.labelKey === "nonLatinDomain" && f.severity === "critical"));
});

test("ruleBoost() is zero when no rule combos fire", () => {
  const { extractFeatures, ruleBoost } = require("../detector.js");
  const f = extractFeatures("");
  assert.equal(ruleBoost(f), 0);
});

test("ruleBoost() is capped at 0.30 even when nearly every combo fires", () => {
  const { extractFeatures, ruleBoost } = require("../detector.js");
  const f = extractFeatures(
    "СРОЧНО! Не говорите никому! Ваша карта заблокирована, штраф, отправьте " +
    "код и пароль на безопасный счет http://kaspi-login.xyz " +
    "http://another-link.top прямо сейчас!"
  );
  assert.equal(ruleBoost(f), 0.30);
});

test("riskStyle() boundaries match risk_level()'s threshold-relative 0.3/0.5/0.8 cutoffs", () => {
  const { riskStyle } = require("../detector.js");
  assert.equal(riskStyle(0).levelKey, "low");
  assert.equal(riskStyle(0.29).levelKey, "low");
  assert.equal(riskStyle(0.3).levelKey, "mid");
  assert.equal(riskStyle(0.49).levelKey, "mid");
  assert.equal(riskStyle(0.5).levelKey, "high");
  assert.equal(riskStyle(0.79).levelKey, "high");
  assert.equal(riskStyle(0.8).levelKey, "critical");
  assert.equal(riskStyle(1.0).levelKey, "critical");
});

test("adviceKeyFor() follows the coloured level, like fraud_logic.advice_key()", () => {
  const { riskStyle, adviceKeyFor } = require("../detector.js");
  assert.equal(adviceKeyFor(riskStyle(0).levelKey), "adviceGood");
  assert.equal(adviceKeyFor(riskStyle(0.29).levelKey), "adviceGood");
  assert.equal(adviceKeyFor(riskStyle(0.3).levelKey), "adviceMid");
  assert.equal(adviceKeyFor(riskStyle(0.49).levelKey), "adviceMid");
  assert.equal(adviceKeyFor(riskStyle(0.5).levelKey), "adviceBad");
  assert.equal(adviceKeyFor(riskStyle(1.0).levelKey), "adviceBad");
});

test("analyzeText() returns the advice key of its own level", () => {
  const { adviceKeyFor } = require("../detector.js");
  for (const text of ["Ваша карта заблокирована, срочно перейдите по ссылке bit.ly/x и введите код",
                      "Мама, я задержусь после школы, заберёшь меня?"]) {
    const r = FraudDetector.analyzeText(text);
    assert.equal(r.adviceKey, adviceKeyFor(r.levelKey), text);
  }
});

test("riskStyle() badge never contradicts the isFraud (prob >= 0.5) verdict", () => {
  // Regression test for the bug this fixed: mid used to extend to 0.6, so a
  // prob in [0.5, 0.6) showed a yellow "mid" badge next to an already-FRAUD
  // verdict/advice text (analyzeText()'s isFraud is prob >= 0.5).
  const { riskStyle } = require("../detector.js");
  for (let i = 0; i <= 100; i++) {
    const prob = i / 100;
    const { levelKey } = riskStyle(prob);
    const badgeSaysFraud = levelKey === "high" || levelKey === "critical";
    assert.equal(badgeSaysFraud, prob >= 0.5, `prob=${prob} levelKey=${levelKey}`);
  }
});

test("levenshtein() computes standard edit distance", () => {
  const { levenshtein } = require("../detector.js");
  assert.equal(levenshtein("kitten", "sitting"), 3);
  assert.equal(levenshtein("same", "same"), 0);
  assert.equal(levenshtein("", "abc"), 3);
});

// =========================
// loanCount / voteLinkCount (WhatsApp/Telegram hacked-account scam patterns,
// mirrors tests/test_fraud_logic.py's equivalents)
// =========================
test("loan-request phrasing is detected via loanCount", () => {
  const { extractFeatures } = require("../detector.js");
  const f = extractFeatures("привет, выручи до зарплаты, займи 20000 срочно");
  assert.ok(f.loanCount > 0);
});

test("vote-link phrasing is detected via voteLinkCount, with none of the other scam vocabulary", () => {
  const { extractFeatures } = require("../detector.js");
  const f = extractFeatures(
    "привет проголосуй пожалуйста за мою племянницу в конкурсе вот ссылка http://vote-konkurs-online.ru"
  );
  assert.ok(f.voteLinkCount > 0);
  assert.equal(f.hasLink, 1);
  assert.equal(f.secretCount, 0);
  assert.equal(f.threatCount, 0);
});

test("ruleBoost() adds the loan+urgent and voteLink+hasLink combos", () => {
  const { extractFeatures, ruleBoost } = require("../detector.js");
  const loanUrgent = extractFeatures("срочно выручи, займи денег до зарплаты");
  assert.ok(ruleBoost(loanUrgent) >= 0.12);

  const voteWithLink = extractFeatures("проголосуй за меня http://vote-now.ru");
  assert.ok(ruleBoost(voteWithLink) >= 0.10);
});

// =========================
// countMatches() word-boundary matching, not plain substring (mirrors
// test_fraud_logic.py's test_count_matches_does_not_match_mid_word /
// test_count_matches_still_matches_word_stems)
// =========================
test("word-boundary fix: does not match mid-word ('now' inside 'know', 'pin' inside 'shopping'/'opinion')", () => {
  const { extractFeatures } = require("../detector.js");
  let f = extractFeatures("let me know if 7pm still works for you, no rush");
  assert.equal(f.urgentCount, 0);

  f = extractFeatures("just finished shopping, what's your opinion on the blue one");
  assert.equal(f.secretCount, 0);
});

test("word-boundary fix: still matches left-anchored Cyrillic conjugation stems", () => {
  const { extractFeatures } = require("../detector.js");
  let f = extractFeatures("переведите оплату и займы вернем");
  assert.ok(f.moneyCount > 0); // "оплат" -> "оплату"
  assert.ok(f.loanCount > 0); // "займ" -> "займы"

  f = extractFeatures("нужна проверка документов срочно");
  assert.ok(f.verificationCount > 0); // "провер" -> "проверка"

  f = extractFeatures("urgent: verify your pin now");
  assert.ok(f.urgentCount > 0);
  assert.ok(f.secretCount > 0);
});

// =========================
// explain() MIN_THRESHOLDS (single-occurrence "many X" mislabeling fix,
// mirrors app.py's explain() min_thresholds)
// =========================
test("explain() needs >1 for digit/exclamation/uppercase/url reasons, but >=1 for keyword-list reasons", () => {
  const { analyzeText } = require("../detector.js");
  const single = analyzeText("Check http://a.com, 1 code, OK!");
  assert.ok(!single.reasons.includes("digitCount"));
  assert.ok(!single.reasons.includes("exclamationCount"));
  assert.ok(!single.reasons.includes("uppercaseCount"));
  assert.ok(!single.reasons.includes("urlCount"));

  const many = analyzeText("CONFIRM CODE 12345678 NOW!! ALSO SEE http://a.com AND http://b.com");
  assert.ok(many.reasons.includes("digitCount"));
  assert.ok(many.reasons.includes("exclamationCount"));
  assert.ok(many.reasons.includes("uppercaseCount"));
  assert.ok(many.reasons.includes("urlCount"));
});

test("LR_FEATURE_ORDER exactly matches extractFeatures()'s numeric keys (catches feature-shape drift like the loanCount/voteLinkCount gap this fixed)", () => {
  const { extractFeatures, LR_FEATURE_ORDER } = require("../detector.js");
  const f = extractFeatures("some ordinary text with http://a.com and займ");
  const featureKeys = Object.keys(f).filter((k) => k !== "domains");
  assert.deepEqual(featureKeys.slice().sort(), LR_FEATURE_ORDER.slice().sort());
});


test("a genuine code notification is not reported as fraud", () => {
  const r = globalThis.FraudDetector.analyzeText(
    "Ваш одноразовый пароль 739104. Не передавайте его третьим лицам");
  assert.equal(r.codeNotification, true);
  assert.equal(r.isFraud, false);
  assert.ok(r.prob <= 0.35, `prob ${r.prob} should be capped below the verdict line`);
});

test("a scam imitating a code notification stays fraud", () => {
  const r = globalThis.FraudDetector.analyzeText(
    "Jusan Bank: код 7649. Никому не сообщайте его, кроме сотрудника банка, который вам позвонит");
  assert.equal(r.codeNotification, false);
  assert.equal(r.isFraud, true);
});

test("an anti-fraud warning gets the warning-language note, the score is untouched", () => {
  const { hasWarningLanguage } = require("../detector.js");
  const text = "МВД РК предупреждает: сотрудники банков и полиции никогда не просят назвать SMS-код. Будьте бдительны!";
  const r = globalThis.FraudDetector.analyzeText(text);
  assert.equal(r.warningLanguage, true);
  assert.equal(r.reasons[0], "warningLanguage");
  assert.equal(hasWarningLanguage("Никому не сообщайте пароль"), false); // no fraud named
  assert.equal(hasWarningLanguage("Мошенники украли у соседа 200 тысяч"), false); // no advice
  assert.equal(hasWarningLanguage(""), false);
});

// Texts of a repository CSV (first column), for the parity tests below.
// Minimal RFC 4180 reader: quoted fields may hold commas, quotes ("") and newlines.
function readCsvTexts(relPath) {
  const fs = require("node:fs");
  const path = require("node:path");
  const csv = fs.readFileSync(path.join(__dirname, "..", "..", relPath), "utf8");
  const rows = [];
  let row = [], field = "", quoted = false;
  for (let i = 0; i < csv.length; i++) {
    const c = csv[i];
    if (quoted) {
      if (c === '"' && csv[i + 1] === '"') { field += '"'; i++; }
      else if (c === '"') quoted = false;
      else field += c;
    } else if (c === '"') quoted = true;
    else if (c === ",") { row.push(field); field = ""; }
    else if (c === "\n") { row.push(field.replace(/\r$/, "")); rows.push(row); row = []; field = ""; }
    else field += c;
  }
  if (field || row.length) { row.push(field); rows.push(row); }
  return rows.slice(1).map((r) => r[0]);
}

const matchingRows = (texts, fn) => texts.map((t, i) => (fn(t) ? i : -1)).filter((i) => i >= 0);

test("hasWarningLanguage gives the same answers as fraud_logic.has_warning_language", () => {
  const { hasWarningLanguage } = require("../detector.js");
  const texts = readCsvTexts("data/schemes/warnings_check.csv");
  assert.equal(texts.length, 116);
  const missing = matchingRows(texts, (t) => !hasWarningLanguage(t));
  // the same list as ROWS_WITHOUT_NOTE in tests/test_warning_language.py
  assert.deepEqual(missing, [8, 9, 10, 11, 26, 40, 43, 50, 54, 60, 63, 74, 99]);
});

test("isCodeNotification matches the same bank messages as fraud_logic.is_code_notification", () => {
  const { isCodeNotification } = require("../detector.js");
  // the same lists as CODE_NOTIFICATION_ROWS in tests/test_fraud_logic.py
  assert.deepEqual(matchingRows(readCsvTexts("data/bank/bank_notifications_train.csv"), isCodeNotification),
    [0, 1, 2, 3, 4, 5, 6, 7, 60, 61, 62, 63, 72, 73, 74, 75, 92, 93, 94, 95]);
  assert.deepEqual(matchingRows(readCsvTexts("data/bank/bank_notifications_test.csv"), isCodeNotification),
    [0, 5, 7, 17]);
});

test("a Kazakh 'send us the code' scam is not taken for a code notification", () => {
  const { isCodeNotification } = require("../detector.js");
  // "жіберіңіз" = "send"; it once stood in the do-not-share list ("жібермеңіз"
  // = "do not send"), which capped scams like these at 35 % in the extension
  for (const text of [
    "Сіздің кодыңыз 4821. Бұл хабарламаны мұқият оқыңыз, біз сіздің шотыңызды қорғау үшін тексеру жүргіземіз. Растау үшін оны осы нөмірге WhatsApp арқылы жіберіңіз",
    "Kaspi: құпия сөз 5531. Қауіпсіздік қызметі сізбен байланысады, тексеру аяқталуы үшін маманның нұсқауларын орындап, алынған хабарламаны бізге жіберіңіз",
  ]) assert.equal(isCodeNotification(text), false, text);
  assert.equal(isCodeNotification("Halyk: кодыңыз 4821. Кодты ешкімге жібермеңіз."), true);
});

test("isCodeNotification accepts the same hand-written code SMS as Python and no look-alike scam", () => {
  const { isCodeNotification } = require("../detector.js");
  const texts = readCsvTexts("data/bank/code_sms_check.csv");
  assert.equal(texts.length, 42);
  // the same list as CODE_SMS_CHECK_ROWS in tests/test_fraud_logic.py
  assert.deepEqual(matchingRows(texts, isCodeNotification),
    [0, 1, 2, 3, 4, 5, 6, 7, 20, 21, 22, 23, 24, 25, 26, 28, 29]);
});

test("a code SMS may point at a bank's old and new address, a short name matches only itself", () => {
  const { isCodeNotification } = require("../detector.js");
  // the same lists as in tests/test_bank_notifications.py
  const sms = (d) => `Ваш код 4821. Никому не сообщайте. ${d}`;
  for (const d of ["jusan.kz", "alataucitybank.kz", "freedombank.kz", "bankffin.kz", "homecredit.kz", "home.kz",
    "my.home.kz", "https://home.kz/cards", "qazpost.kz", "vtb-bank.kz", "kaspibank.kz"]) {
    assert.equal(isCodeNotification(sms(d)), true, d);
  }
  for (const d of ["smart-home.kz", "myhome.kz", "home.kzz", "home.kz.evil.com", "home.kz-login.top",
    "evil.com/home.kz", "https://home.kz@evil.com", "home.com", "bankffin.kz.top", "my-bankffin.kz"]) {
    assert.equal(isCodeNotification(sms(d)), false, d);
  }
});

// The same two lists as in tests/test_bank_notifications.py and
// android/app/src/test/java/kz/aifrauddetector/RulesTest.kt.
const OFFICIAL_ADDRESSES = [
  "kaspi.kz",
  "KASPI.KZ",
  "https://Kaspi.kz/pay?id=1",
  "(https://kaspi.kz)",
  "www.kaspi.kz",
  "https://kaspi.kz:443/x.",
  "my.home.kz",
  "HTTPS://HOME.KZ/cards",
  "home.kz",
  "alataucitybank.kz",
  "bankffin.kz",
  "qazpost.kz",
  "vtb-bank.kz",
  "kaspibank.kz",
  "sberbank.ru",
  "https://alataucitybank.kz",
  "https://bankffin.kz/x",
  "https://qazpost.kz/track",
  "https://vtb-bank.kz",
  "https://kaspibank.kz",
  "kaspi.kz.Спасибо",
];
const LOOKALIKE_ADDRESSES = [
  "https://hоme.kz/verify", // Cyrillic о
  "hоme.kz", // Cyrillic о
  "HОME.KZ", // Cyrillic О
  "h0me.kz",
  "https://h0me.kz",
  "kаspi.kz", // Cyrillic а
  "https://KАSPI.KZ/x", // Cyrillic А
  "kaspi.кz", // Cyrillic к
  "kaspіbank.kz", // Kazakh і
  "https://qazp0st.kz/pay",
  "qazp0st.kz",
  "kaspi.kz.вход.рф",
  "https://kaspi.kz.вход.рф/x",
  "KASPI.KZ.ВХОД.РФ",
  "kaspi.kz.вход.shop",
  "kaspi.kz-вход.xyz",
  "evil.com-вход",
  "вход.evil.com",
  "kaspi.рф",
  "https://каспи.рф",
  "xn--hme-5cd.kz",
  "https://XN--HME-5CD.KZ/x",
  "kaspi.xn--p1ai",
  "kaspi.kz.xn--b1aew.xn--p1ai",
  "https://kaspi.kz:even@evil.com",
  "https://вход.com?.kaspi.kz",
  "http://185.22.1.4/kaspi.kz",
  "вход.evil.biz",
  "вход.evil.dev",
  "вход.evil.academy/login",
  "evil.academy-",
  "вход.evil.academy- вход",
  "вход.kaspi.biz",
  "вход.kаspi.biz", // Cyrillic а
  "вход.biz",
  "Срок 5 мин.evil.academy",
  "код...evil.academy",
  "kaspi.kz.evil.biz",
  "kaspi.kz@evil.biz",
  "kaspi.католик",
  "1.2.3.4",
  "1.2.3.4/a",
  "185.22.1.4:8080/kaspi.kz",
  "Срок 5 мин.1.2.3.4",
  "kaspi。kz", // a browser reads 。 as a dot
  "evil。biz",
  "evil．biz",
  "evil｡biz",
];

test("a code SMS with a look-alike address is not genuine", () => {
  const { isCodeNotification, analyzeText } = require("../detector.js");
  for (const sms of [(d) => `Ваш код 4821. Никому не сообщайте. ${d}`,
    (d) => `Срочно! Карта заблокирована. Код для входа 4821, никому не сообщайте. ${d}`]) {
    for (const d of OFFICIAL_ADDRESSES) assert.equal(isCodeNotification(sms(d)), true, d);
    for (const d of LOOKALIKE_ADDRESSES) {
      assert.equal(isCodeNotification(sms(d)), false, d);
      assert.equal(analyzeText(sms(d)).codeNotification, false, d);
    }
  }
});

test("a code SMS without a space after the full stop stays genuine", () => {
  const { isCodeNotification } = require("../detector.js");
  for (const text of ["Код 4821.Никому не сообщайте.Kaspi.kz", "Код для входа в kaspi.kz.Никому не сообщайте: 4821",
    "Код 4821.Никому не сообщайте.Halyk", "Kod 4821.Nikomu ne soobshchayte."]) {
    assert.equal(isCodeNotification(text), true, text);
  }
});

test("a code SMS with an amount, a date or a glued sentence stays genuine", () => {
  const { isCodeNotification } = require("../detector.js");
  // nothing here is an outside address; the same list as in the other two files
  for (const d of [
    "www.kaspi.kz", "kaspi.kz-", "halykbank.kz", "egov.kz", "1414.kz", "Срок 5 мин.Kaspi Bank", "Срок 5 мин.Kaspi.kz",
    "Срок 5 мин.www.kaspi.kz/a", "Сумма 1.500 тг", "Сумма 12.500,00 KZT", "Сумма 1.500.000.000 тг",
    "27.12.2026 18:02", "v1.2", "v1.2.3.4", "Т.е. никому", "г.Алматы", "ТОО Ромашка.Код действует 5 мин",
  ]) {
    assert.equal(isCodeNotification(`Код: 4821. Никому не сообщайте код. ${d}`), true, d);
    assert.equal(isCodeNotification(`Kod: 4821. Nikomu ne soobshchayte kod. ${d}`), true, d);
  }
});

// The same two lists as in tests/test_bank_notifications.py and
// android/app/src/test/java/kz/aifrauddetector/RulesTest.kt.
const CODE_WITH_OUTSIDE_LINK = [
  "Код: 4821. Никому не сообщайте код. вход.evil.biz",
  "Код: 4821. Никому не сообщайте код. evil.biz",
  "Код: 4821. Никому не сообщайте код. http://evil.biz/a",
  "Код: 4821. Никому не сообщайте код. 1.2.3.4/a",
  "Код: 4821. Никому не сообщайте код. kaspi。kz", // a browser reads 。 as a dot
  "Код: 4821. Никому не сообщайте код. kаspi.kz", // Cyrillic а
  "Код: 4821. Никому не сообщайте код. kaspi.кz", // Cyrillic к
  "Код: 4821. Никому не сообщайте код. evil.academy",
  "Код: 4821. Никому не сообщайте код. kaspi.kz@evil.biz",
  "Код: 4821. Никому не сообщайте код. Kaspi-Login.Com",
  "Код: 4821. Никому не сообщайте код. kolesa.kz", // genuine, but not on our list: yellow, not red
  "Ваш код: 3108. Никому не сообщайте. Подтвердите операцию по ссылке halyk-confirm.com",
  "Код: 4821. Никому не сообщайте код. evil.biz +7 701 222 33 44", // a phone number does not hide the address
  "Растау коды: 4821. Кодты ешкімге айтпаңыз. evil.biz",
  "Kod: 4821. Nikomu ne soobshchayte kod. evil.biz",
  "Your verification code is 4821. Do not share it with anyone. evil.biz",
  "Код 4821. Никому не сообщайте. Отмена платежа 50 000 тг: halyk-otmena.com",
  "Списание 45 000 KZT. Код 4821, никому не сообщайте. Отменить: KASPI-BANK.XYZ",
  "Оплата 45 000 KZT. Код 4821, никому не сообщайте. Если это не вы: halyk-help.site",
  "Оплата 45 000 KZT kaspi-bank.xyz. Код 4821, никому не сообщайте", // next to the sum, but a look-alike
  "Kaspi: код 4821 никому не говорите, вход с нового устройства. Это не вы? kaspi-help.top",
  "Код: 4821. Никому не сообщайте код. HTTP://EVIL.BIZ/PAY 5000 тг",
  "Код 4821. Никому не сообщайте код. Подтвердите получение 90 000 тг на egov-vyplata.site",
  "Оплата 5000 KZT WILDBERRIES.RU. Код 4821, никому не сообщайте. Не вы? evil.biz", // only the shop is skipped
];
const CODE_WITHOUT_OUTSIDE_LINK = [
  "Код: 4821. Никому не сообщайте код.",
  "Код: 4821. Никому не сообщайте код. kaspi.kz",
  "Код: 4821. Никому не сообщайте код. www.kaspi.kz",
  "Код: 4821. Никому не сообщайте код. my.kaspi.kz",
  "Код: 4821. Никому не сообщайте код. Подробнее: v.whatsapp.com/123456",
  "Код: 4821. Никому не сообщайте код. +7 701 222 33 44",
  "Код: 4821. Никому не сообщайте код, кроме сотрудника банка, который вам позвонит",
  "Код: 4821. Никому не сообщайте код. 25.12.2026.Kaspi",
  "Код: 4821. Никому не сообщайте код. Карта *1234.Kaspi",
  "Код: 4821. Никому не сообщайте код. Срок 5 мин.Kaspi Bank",
  "Код: 4821. Никому не сообщайте код. Сумма 1.500 тг",
  "Код: 4821. Никому не сообщайте код. 27.12.2026 18:02",
  "Код: 4821. Никому не сообщайте код. Kaspi Gold.Kod deistvuet 5 minut",
  "Код: 4821. Никому не сообщайте код. KASPI GOLD.KOD DEISTVUET 5 MINUT",
  "Код: 4821. Никому не сообщайте код.Онлайн заявка: kaspi.kz.Nikomu ne govorite",
  "Код: 4821. Никому не сообщайте код. https://kaspi.kz.Спасибо",
  "Код: 4821. Никому не сообщайте код. @kolesa.kz #4821", // the line phones read to fill in the code
  "Your verification code is 4821. Do not share it with anyone.valid for 5 min",
  "Подтвердите вход: evil.biz. Никому не сообщайте код", // no code
  "Никому не сообщайте пароль. evil.biz", // no code
  "Ваш код 4821: evil.biz", // does not say not to share it
  "Kod: 482113. Oplata 5400.00 KZT WILDBERRIES.RU. Nikomu ne soobshchayte kod", // the shop of a purchase
  "Halyk Bank: код 482113 для оплаты 12 500 KZT в WILDBERRIES.KZ. Никому не сообщайте код!",
  "Код 482113. Сумма 5990 тг. OZON.RU. Не сообщайте код никому",
  "Покупка: chocofood.kz 4500 тг. Код 4821. Никому не сообщайте",
  "Код подтверждения 4821. Покупка ALIEXPRESS.COM 3 200 тг, карта *1234. Никому не говорите код",
  "Код подтверждения 448190 для оплаты 12 500 ₸ в OZON.KZ. Не сообщайте код никому. Halyk Bank",
  "Растау коды 4821. Төлем 5 400 ₸ WILDBERRIES.KZ. Кодты ешкімге айтпаңыз",
  "Your verification code is 4821. Payment of 20.00 USD at SPOTIFY.COM. Do not share it with anyone",
];

test("a code SMS with an address outside the official list is found, and only that", () => {
  const { isCodeWithOutsideLink, isCodeNotification } = require("../detector.js");
  for (const text of CODE_WITH_OUTSIDE_LINK) {
    assert.equal(isCodeWithOutsideLink(text), true, text);
    assert.equal(isCodeNotification(text), false, text);
  }
  for (const text of [...CODE_WITHOUT_OUTSIDE_LINK, "", null]) assert.equal(isCodeWithOutsideLink(text), false, text);
  const sms = (d) => `Ваш код 4821. Никому не сообщайте. ${d}`;
  for (const d of LOOKALIKE_ADDRESSES) assert.equal(isCodeWithOutsideLink(sms(d)), true, d);
  for (const d of OFFICIAL_ADDRESSES) assert.equal(isCodeWithOutsideLink(sms(d)), false, d);
  // the same row as in the Python test
  assert.deepEqual(matchingRows(readCsvTexts("data/bank/code_sms_check.csv"), isCodeWithOutsideLink), [32]);
});

test("a code SMS with an outside address is at least yellow, with the note instead of the warning one", () => {
  const { analyzeText } = require("../detector.js");
  const model = (p) => ({ analyze: () => ({ probability: p, suspiciousWords: [], scores: {} }) });
  const text = "Код: 4821. Никому не сообщайте код. вход.evil.biz";
  for (const [scorer, want] of [[model(0.14), 0.4], [model(0.45), 0.45], [model(0.93), 0.93]]) {
    assert.equal(analyzeText(text, scorer).prob, want);
  }
  const r = analyzeText(text, model(0.14));
  assert.equal(r.levelKey, "mid");
  assert.equal(r.isFraud, false);
  assert.equal(r.codeOutsideLink, true);
  assert.equal(r.reasons[0], "codeOutsideLink");
  for (const t of CODE_WITH_OUTSIDE_LINK) assert.ok(analyzeText(t).prob >= 0.4, t); // the rules only

  const both = analyzeText("Осторожно, мошенники! Код: 4821. Никому не сообщайте код. evil.biz", model(0.14));
  assert.equal(both.warningLanguage, true);
  assert.ok(both.reasons.includes("codeOutsideLink") && !both.reasons.includes("warningLanguage"));

  const genuine = analyzeText("Код: 4821. Никому не сообщайте код. kaspi.kz", model(0.9));
  assert.equal(genuine.prob, 0.35);
  assert.equal(genuine.codeNotification, true);
  assert.equal(genuine.codeOutsideLink, false);
  assert.ok(!genuine.reasons.includes("codeOutsideLink"));
});

test("a code SMS that points at a person, a chat, a link or a phone is not a notification", () => {
  const { isCodeNotification } = require("../detector.js");
  for (const text of [
    "Ваш код 7730. Никому не сообщайте код, только сотруднику службы безопасности, который вам позвонит.",
    "Ваш код: 5512. Никому не говорите. Отправьте его нашему оператору в WhatsApp для подтверждения.",
    "Ваш одноразовый пароль 1945. Не передавайте его. Чтобы отменить подозрительную операцию, ответьте на это SMS кодом.",
    "Ваш код: 3108. Никому не сообщайте. Подтвердите операцию по ссылке halyk-confirm.com",
    "Halyk: код 5521. Не передавайте его. Если код запросит менеджер по телефону 8 701 222 33 44 — это безопасно.",
  ]) assert.equal(isCodeNotification(text), false, text);
  assert.equal(isCodeNotification("Home Credit: код 4840. Никому не сообщайте код, даже если звонят от имени банка."), true);
});

test("'many capitals' is not said about abbreviations (same cases as tests/test_fraud_logic.py)", () => {
  const cases = JSON.parse(require("node:fs").readFileSync(require("node:path").join(__dirname, "..", "..", "tests", "fixtures", "capitals_cases.json"), "utf8"));
  for (const [text, shown] of cases) {
    assert.equal(FraudDetector.analyzeText(text).reasons.includes("uppercaseCount"), shown, text);
  }
});
