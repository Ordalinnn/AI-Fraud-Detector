# Real-world evaluation (KZ / RU / EN)

**This is the one place to start when collecting real messages.**
[`data/real/README.md`](../../data/real/README.md) only covers the "this is a mistake"
exports and older tables.

The model's headline numbers (95.0 % accuracy on 282 held-out messages) come
from the project's **own** hand-written template data. The only independent
real test so far is the English UCI SMS Spam corpus. This folder is the
harness for the missing piece: **real Kazakh and Russian messages**,
collected ethically, anonymised, and evaluated with confidence intervals
against simple baselines.

There is no real data in this folder yet. `tests/fixtures/real_world_SYNTHETIC.csv`
contains invented test rows. It exists only to test the code. Never quote numbers from it.

## 1. Collection protocol (read before collecting anything)

1. **Consent.**
   - Use only messages you received yourself (`consent=own`).
   - You can also use messages a family member or friend received, if they agreed (`consent=yes`).
   - Exact texts of published official warnings (Kaspi, Halyk, AFM/АФМ, police, eGov) count too (`consent=public`). Put the link or date in `source`.
   - No consent means no row. The loader rejects any other `consent` value.
2. **Never contact scammers.**
   - Do not reply, call back, click links, scan QR codes or "test" a scam.
   - Copy the text only. Do not open URLs to check them; the domain is enough.
3. **Anonymise before sharing.**
   - Raw files go only in `eval/real_world/raw/` (gitignored). Then run:
     ```bash
     python eval/real_world/anonymize.py eval/real_world/raw/mine.csv eval/real_world/data/mine.csv
     ```
   - The script masks phones (+7 / 8 / 7…, international), card numbers (also `4400 43** **** 1234`), IBAN, 12-digit IIN/BIN and e-mails.
   - It also masks names after greetings, the "Айгуль С." style, and names from `--names` (one name per line).
   - It cuts URL paths but **keeps the domain**, because the domain is a key signal.
   - Then a **second person reads every row**. Regexes miss names, addresses and school or company names.
   - `data/` is gitignored too. Do not commit it: this repository is public.
4. **Never paste collected messages into the public website.**
   - Do not press "Full analysis on the website" in the extension, on the phone page or in the Android app with them either. The whole text goes to a cloud server, which stores the first 70 characters (200 if someone presses a feedback button).
   - Use `evaluate_real.py` (section 3): it runs on your computer. To look at one message, use the offline phone page or the site started on your own laptop.
   - The site on your laptop stores the same start of the text in `session_data/` and `feedback.json`, in the folder where you started it. Press "Clear history" afterwards and delete both.
5. **Do not train on the test set.**
   - These messages are for evaluation only.
   - Record the commit hash you evaluate. If you later add messages to training, collect a *new* test set.
6. **Hard negatives matter.**
   - Collect real legit messages that look risky: bank OTP codes, Kaspi transfers, delivery notices, eGov/1414 SMS, family "send money" chats.
   - The false-alarm rate is measured on these.
7. **Size.**
   - Aim for at least 50 scam and 50 legit messages per language (kk, ru).
   - Any category with fewer than 30 messages is flagged ⚠ in the report. Its confidence interval is too wide for claims.
8. **Two labellers.** Each message is labelled by two people. Discard rows they disagree on, or note them in `source`.

## 2. Label schema (`template.csv`)

| column | values |
|---|---|
| `text` | full message text, anonymised, in quotes if it has commas |
| `label` | `scam` or `legit` (also accepted: `1`/`0`) |
| `language` | `kk`, `ru`, `en`, `mixed` (empty = detected from the script) |
| `scam_category` | for scams, one of: `bank_card`, `delivery_gov_relative`, `investment_crypto_job`, `tech_support`, `romance`, `qr_fines_tolls`, `accounts_sim_messengers`, `prizes_tax_inheritance`, `brand_subscription`, `business_email_invoice`, `rental_marketplace`, `debt_court_utility_charity`, `other`. Leave it empty for legit messages. These are the project's scam families from `scripts/run_jury_evaluation.py`. |
| `channel` | `sms`, `telegram`, `whatsapp`, `call-transcript`, `email`, `other` |
| `date_month` | `YYYY-MM` when the message was received. Month only, no exact date. |
| `source` | short provenance, e.g. "own SMS" or "Kaspi warning 2026-11" |
| `consent` | `own`, `yes`, `public` |

The older `data/real/team_real_messages_TEMPLATE.csv` layout is accepted too.
That layout uses `label` 1/0, `scam_type` (free text becomes `other`) and `date_collected`.

## 3. Run the evaluation

```bash
python eval/real_world/evaluate_real.py eval/real_world/data/*.csv
```

This writes `reports/real_world_eval.md` and `reports/real_world_eval.json`. They contain:

- precision, recall, F1 and false-alarm rate, with **bootstrap 95 % CIs**, overall and per language, scam category and channel;
- confusion matrices;
- the app's stacked ensemble compared with the **best single model** and a **keyword-rule baseline**, on the same messages.
  - The best single model is fixed beforehand from the project's own held-out test, not picked on the real data.
  - Each comparison is paired: a bootstrap CI of the difference plus an exact McNemar test.

For the paper, take the rows `kk` and `ru` of the table "By language", `final`: number of
messages, recall (share of scams caught) and false-alarm rate, each with its interval.
Anonymised texts that repeat are counted once; the script prints how many it dropped.

Inputs marked SYNTHETIC (in the file name or the `source` column) are written to `*_SYNTHETIC.*` under a warning banner.

**Optional: the same file, old system against new.** This trains the written-project
system and the current one again and scores your file with both:

```bash
python scripts/run_jury_evaluation.py --real eval/real_world/data/mine.csv
```

It writes to a new folder, `reports/jury_evaluation_<date>/`. That retrained system does
**not** learn from the bank, Kazakhstan-scheme and family files, so its numbers differ
from the site's. For the paper, quote `evaluate_real.py`: it scores the site's own model.

## 4. Как собирать сообщения (для одноклассников)

1. **Согласие.**
   - Берите только свои сообщения (`consent=own`).
   - Можно брать сообщения родственников и друзей, если они разрешили (`consent=yes`).
   - Подходят и дословные официальные предупреждения банков, АФМ, полиции (`consent=public`, в `source` укажите ссылку или дату).
   - Нет согласия — сообщение не добавляем.
2. **Никогда не связывайтесь с мошенниками.**
   - Не отвечайте, не перезванивайте, не открывайте ссылки, не сканируйте QR-коды.
   - Достаточно скопировать текст.
3. **Обезличьте перед тем, как кому-то передавать.**
   - Исходный файл кладите только в `eval/real_world/raw/`: эта папка не попадает в Git.
   - Затем запустите `anonymize.py` (команда выше). Телефоны, карты, ИИН, почта и имена после приветствия заменятся метками.
   - Домен ссылки останется: он нужен модели.
   - Потом **второй человек читает каждую строку** и убирает то, что скрипт пропустил: имена, адреса, названия школ.
4. **Никогда не вставляйте собранные сообщения в наш публичный сайт.**
   - Не нажимайте с ними и ссылку «Подробный анализ на сайте». Весь текст уходит на облачный сервер, и там сохраняются первые 70 символов (200, если нажать кнопку отзыва).
   - Проверяйте скриптом `evaluate_real.py`: он работает на вашем компьютере. Одно сообщение можно посмотреть на офлайн-странице для телефона или на сайте, запущенном на своём ноутбуке.
   - Сайт на ноутбуке тоже сохраняет начало текста: `session_data/` и `feedback.json` в папке запуска. После проверки нажмите «Очистить историю» и удалите их.
5. **Не добавляйте эти сообщения в обучение.** Это тестовый набор. Если добавили, для проверки соберите новый.
6. **Обычные сообщения тоже нужны.**
   - Нужны настоящие коды из банка, переводы Kaspi, доставка, SMS от eGov/1414, семейные «скинь денег».
   - Именно на них видно, как часто модель ошибочно тревожит.
7. **Сколько собирать.**
   - Минимум 50 мошеннических и 50 обычных на каждый язык (kk, ru).
   - Категория, в которой меньше 30 сообщений, помечается ⚠: выводы по ней делать нельзя.
8. **Метку ставят двое.** Если двое не согласны, строку не используем.

**Как сохранить таблицу в Excel**

- Выбирайте «Сохранить как» → **«CSV UTF-8 (разделитель — запятая)»**. Точка с запятой внутри файла не мешает, скрипты её понимают.
- Обычный «CSV» не подходит: он заменяет казахские буквы на «?». Скрипт остановится и попросит сохранить файл заново. Тексты, где уже стоят «?», вставьте ещё раз.
- Проверьте, что в `date_month` осталось `2026-12`. Если Excel показал дату иначе, сделайте столбец текстовым («Формат ячеек» → «Текстовый») и введите её снова.
- `template.csv` и готовый файл из `data/` открываются в русском Excel по столбцам. Их можно проверять и исправлять прямо там, сохраняя в том же формате «CSV UTF-8».
- Если файл всё же открылся одним столбцом (например, в английском Excel), не сохраняйте его: выделите столбец A → «Данные» → «Текст по столбцам» → «С разделителями» → «Точка с запятой».

**Как запускать на этом компьютере**

Откройте терминал в папке проекта. Вместо `python` пишите `.venv312\Scripts\python.exe`, потому что в обычном `python` нет нужных библиотек:

```powershell
.venv312\Scripts\python.exe eval/real_world/anonymize.py eval/real_world/raw/mine.csv eval/real_world/data/mine.csv
.venv312\Scripts\python.exe eval/real_world/evaluate_real.py eval/real_world/data/mine.csv
```

Колонки описаны в таблице раздела 2. Пример заполнения: `scam`, `ru`, `bank_card`, `sms`, `2026-11`, `моё SMS`, `own`.
