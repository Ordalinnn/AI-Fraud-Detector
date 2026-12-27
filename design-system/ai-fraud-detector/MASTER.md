# Design System Master File — "Calm guardian"

> **LOGIC:** When building a specific page, first check `design-system/ai-fraud-detector/pages/[page-name].md`.
> If that file exists, its rules **override** this Master file. (The folder is empty today.)
> If not, follow the rules below.

---

**Project:** AI Fraud Detector (Streamlit, `app.py` + `translations.py`, KZ / RU / EN)
**Updated:** 2026-12-25 (UI/UX audit fixes); before that 2026-12-22, after merging `main` (6-model ensemble, prebuilt model, level advice, readability floor for older visitors). This file describes the app as it is in the same commit (the redesign is merged into `main`). It was written from the code, not from the brief.
**Direction:** "Calm guardian" is a warm, quiet, highly legible consumer-safety look for ordinary people, many of them older and on phones. It uses warm paper, white cards, one indigo accent, and risk hues only on verdicts.
**Replaces:** "Graphite & Sky" (graphite hero, sky-700 primary) and the earlier navy/cobalt "Trust, rich" brand. Their dark navy sidebar, hero gradient, particle canvas, tone tiles and metric cards are gone.
**Source of truth for values:** the `:root` block at the top of the UI STYLE `<style>` in `app.py`, and `[theme]` in `.streamlit/config.toml`, which mirrors it for the widgets Streamlit styles itself. If this file disagrees with `:root`, `:root` wins; fix this file.

---

## Tokens (`:root`)

| Role | Token | Value | Contrast (measured) |
|------|-------|-------|---------------------|
| Page background | `--bg` | `#F6F4EF` | — |
| Surface / card | `--surface` | `#FFFFFF` | — |
| Subtle fill (icon tiles, bars) | `--subtle` | `#EFECE5` | — |
| Hairline border | `--border` | `#E2DED5` | decorative only |
| Control outline (inputs, secondary buttons, empty-state dashes) | `--border-strong` | `#8F8B82` | 3.4:1 on surface (≥ 3:1, WCAG 1.4.11) |
| Text | `--ink` | `#17171A` | 16.3:1 on bg |
| Text secondary | `--ink-2` | `#45454D` | 8.6:1 on bg, 8.1:1 on subtle |
| Text muted (captions, footer, meta) | `--muted` | `#6B6B73` | 4.8:1 on bg, 5.3:1 on surface. **Only 4.5:1 on `--subtle` and 4.3:1 on `--critical-bg`: use `--ink-2` there.** Captions need `opacity: 1`: Streamlit draws them at .6, which is 2.3:1. |
| Accent (primary button, focus ring, links, selected states only) | `--accent` | `#4338CA` | 7.9:1 on white, white on accent 7.9:1 |
| Accent hover | `--accent-hover` | `#3730A3` | — |
| Accent soft (selected language pill) | `--accent-soft` | `#EEF0FF` | accent text on it 7.0:1 |
| Font stack | `--font` | `"Golos Text", "Source Sans", Inter, system-ui, …` | — |
| Radii | `--radius-sm / -md / -lg` | `12px / 16px / 24px` | — |
| Shadows | `--shadow-sm / -md` | `rgba(23,23,26,.04–.06)`, low and soft | — |
| Easing | `--ease` | `cubic-bezier(.2,.8,.2,1)` | — |

`config.toml [theme]` sets `primaryColor` and `linkColor` to `#4338CA`, `backgroundColor` to `#F6F4EF`, `secondaryBackgroundColor` to `#EFECE5`, `textColor` to `#17171A`, `borderColor` to `#E2DED5`, `baseRadius`/`buttonRadius` to `12px` and `baseFontSize` to `17`. It also loads the Golos Text font (the only place that does), and green/orange/yellow/red/blue alert colours equal to the risk tokens below. The theme is light only (`base = "light"`). The app has no sidebar (see Layout); the white `[theme.sidebar]` values are only a fallback.

### Risk colours — verdicts only

| Level (`fraud_logic.risk_level`) | Token | Text / icon tile | Background | Line | Text on bg |
|------|-------|-----------|-----------|------|-----------|
| low | `--safe` | `#15803D` | `#ECFDF3` | `#BBE5CB` | 4.8:1 |
| mid | `--caution` | `#B45309` | `#FFF7E6` | `#F3D9A4` | 4.7:1 |
| high | `--danger` | `#B91C1C` | `#FEF2F2` | `#F5C2C2` | 5.9:1 |
| critical | `--critical` | `#7F1D1D` | `#FEE2E2` | `#EFA9A9` | 8.2:1 |

The verdict icon tile is the risk colour with a white icon (5.0:1 or better). Risk hues are used only on:
- the verdict card;
- the risk-level legend chips in "О проекте";
- the learned-word chips in "Для специалистов".

They never appear on buttons, links or decoration.

### Known off-token colours (deliberate, documented)

- **Highlight marks** `.hl-urgent / -secret / -money / -threat / -reward / -pressure / -identity / -link` use soft **neutral tints** (slate-blue, lavender, steel, mauve, sand, sage, grey, indigo; 7.7–8.6:1). They never use risk red, amber or green, which stay reserved for verdicts. Each mark is underlined (`border-bottom: 2px solid currentColor`), and the legend under the message lists **only the categories actually marked** in it (none when nothing is marked), so they are never colour-only.
- **Risk meter track:** a gradient from `--safe` through `#CA8A04` and `--danger` to `--critical` (specialists only). The numbers are in the text legend under it.
- **White** (`#FFFFFF`) for text on the accent, on risk tiles and on the numbered counters.
- **The PWA `theme-color` meta** is `#F6F4EF` (= `--bg`).

---

## Typography

- **One family:** Golos Text 400/500/600/700 (Google Fonts, `display=swap`, loaded by `config.toml` only). Without internet everything falls back to Source Sans, which Streamlit serves itself, then to Inter and system-ui. Never `@import` a font in the style block. It covers every Kazakh letter (ә ғ қ ң ө ұ ү һ і) and Russian Cyrillic. Check any replacement font for these letters before adopting it.
- **Base:** 17px, line-height 1.55 (`.stApp`; `baseFontSize = 17` in `config.toml`).
- **Readability floor for the main column** (most visitors are 45+; it came from `main`'s "older visitors" change and is kept in the "Readability floor" CSS block): body and alert text 17px / 1.6, widget labels 16/600, expander summaries 16px, captions and the outcome disclaimer 15px, the message box 18px, the "Проверить сообщение" button 18/700 at 56px high, the verdict word 30px (26px on phones). **No visitor-facing text below 15px** (legend chips, history time and footer included). Only the folded specialist and "О проекте" content (summary-row labels, accuracy rows, meter scale, badges, stat labels) uses 12–14px.
- **Scale in use:**

| Element | Size and weight |
|---------|-----------------|
| Promise (h1) | 24/600, 21 on phones |
| App name | 22/700 |
| Section title (h2) | 20/700 |
| Verdict word | 30/700, 26 on phones |
| Verdict sentence | 19/600 |
| Verdict score line | 16 |
| Sub-headings inside expanders (h3) | 18 |

- **Inputs ≥ 16px:**
  - the message box is 18px, other inputs 17px;
  - the mode selectbox and its options are 17px;
  - the primary button label is 18/700.

  Anything below 16px makes iOS Safari zoom the page on focus.
- **Numbers** use `font-variant-numeric: tabular-nums` (metrics, dataframes, verdict score, accuracy bars, meter).
- **Every percentage in the main flow is a whole number from 1 to 99.** People see the risk as "N%" via `risk_score_100()` (a wrapper of `fraud_logic.risk_percent()`, the one rule for all interfaces), which stays between 1 and 99 because no model is certain ("0%" would read as a guarantee). The card, the history, the batch table and both CSV files hold the same number for the same check. The meter, accuracy bars, model chart, TXT report and the "Для специалистов" summary row also use whole numbers, the same ones the extension and the phone page show for the same text. The decision threshold is shown as a percentage too ("50%", never "0.50"). Only the JSON export keeps raw decimals.

---

## Layout and IA (top to bottom, one column)

The main column is centred with `.block-container { max-width: 820px }` (about 760px of content after padding). There is **no sidebar**: nothing is rendered there, and its collapsed toggle is hidden by CSS (it used to float over the content on phones).

1. **Header:** logo (44px) and "AI Fraud Detector", with the language switch on the right. The switch is three text pills, **Қаз / Рус / Eng**, changed through `format_func` only; the option values stay the `TEXT` keys. Below it is the one-line **promise** (`role="heading" aria-level="1"`).
2. **Input card** (`st.container(key="card_input")`), the hero:
   - the mode selectbox (`mode_select`) with all five modes: sms, call, voice, file, batch;
   - a large **empty** text area (`main_input_text`) with a placeholder (a `?text=` link pre-fills it and runs the check automatically). No `max_chars`: the browser silently ignores a longer paste, so the text is cut to 8000 characters on the server and one warning under the verdict says so, as long as the verdict stays (`text_truncated`, or `file_truncated` for a TXT file). A `?text=` link and a voice recording get the same warning, and a batch gets `batch_cells_truncated` above its table;
   - the full-width primary button **"Проверить сообщение"**; an empty check shows its warning right under it and returns the focus to the box;
   - three example chips under "Попробовать пример:", which fill the box, and a quiet "Выберите пример" list (`demo_select`, starts empty) with ten more demo messages from `main`. Both are hidden while a file that was read is attached: there is no box to fill then.

   The placeholder is `input_placeholder`, or `call_placeholder` in call and voice mode.

   Voice mode shows the recorder only when speech-to-text is installed. Otherwise it shows one calm info line pointing to the text box. File mode adds `txt_file_uploader` above the form, not in it: the page reacts as soon as a file is attached (the box and the examples go, the old verdict too); batch mode swaps in the CSV uploader (`batch_file_uploader`) with a caption on the expected format above it, outside the form so that a new file clears the old results at once, and a small form for the column name and the button. The results name the column they are for. Files are read by `message_files.py`; it reads UTF-8, UTF-16 and Windows Russian/Kazakh. Anything it recognises as something else (a picture, a damaged file, normally also KOI8-R, ISO-8859-5 and DOS cp866) and a CSV over 200 columns, 300,000 lines or 3 million cells give an error, never a verdict, and in file mode an empty text box to paste the text into. Not every wrong encoding can be recognised: a message with only a word or two of Cyrillic in KOI8-R, ISO-8859-5 or cp866, a Mac Cyrillic file and other languages' Windows encodings can still be misread and get a verdict.

   Choosing an example or a demo, or an empty check, **clears the old verdict**: it must not stand next to another text.
3. **Result** (after a check; before one, a dashed empty-state hint):
   1. the **verdict card**;
   2. **"Что делать сейчас"**: first the advice for the level from `fraud_logic.advice_key()` (`st.error` for high/critical, `st.warning` for mid, `st.info` for low; never `st.success`), then the numbered steps from `todo_steps()`: `advice_actions()` minus any the advice already says (`ADVICE_SAYS`), at most four, and for high/critical always `act_already` last ("already shared a code or sent money?"). A genuine-looking bank code SMS gets no steps from its words; its note says what to do. A single step is a card without a number (`.todo-one`). Then at most one note (`code_notification_note` for a genuine-looking bank code SMS, else `warning_language_note`), then the outcome disclaimer (`render_disclaimer()`, 15px muted);
   3. **"Почему так"**: up to 4 plain reasons in the current language, the flagged domains, and the highlighted message with a legend of only the categories present;
   4. **feedback**, one quiet bordered row (`fb_row`): "Результат был точным?" plus the small "Да, верно / Нет, ошибка" side by side (`fb_answers`; they wrap only where both don't fit, at 320px), with the privacy caption (`feedback_privacy_note`) under it;
   5. **"Проверить другое" / "Отправить близкому"** (`next_row`): a pair of equal buttons, side by side when there is room, stacked on a phone (WhatsApp share of the verdict only, never the message);
   6. the **Deep AI card** (`card_deep`), rendered **only when `ANTHROPIC_API_KEY` is set**.
   In batch mode the result is the section **"Результаты пакетного анализа"** (`batch_result` in session state): it stays through a language switch or a download, its heading gets scroll and focus as the verdict does, and it goes when another file is chosen or the mode changes.
4. **"Мои проверки":** history as its own section, visible before the first check with a friendly empty state. It is a **compact list** (`.hist-list`) that fits 375px, newest first, last 20: verdict icon + word in the risk colour, "N%", short time "dd.mm HH:MM", and the start of the text. Each entry stores `LevelKey`, so its word follows a language switch (older entries derive it from the stored risk). It offers a CSV download (every stored field) and "Clear", as a pair.
5. **"Установить на телефон":** its own section, with the "easiest way" line and an expander holding Android / iPhone / Computer tabs. It is the only way in (`show_install_instructions` still opens the expander).
6. **"Для специалистов / О модели"** (collapsed expander), which holds every model internal:
   - the decision threshold (default 0.5, shown as "50%"), the model fingerprint and held-out accuracy bars (with the "~2% is noise" caption);
   - for the current result:
     - a four-cell summary row (`.tech-stats`): the same whole-number score as the verdict (`risk_percent()`), number of signs, threshold, number of stacked models;
     - the risk meter, the per-model chart and model agreement;
     - the domain analysis, LR feature contributions and RF importances;
     - the learned vocabulary (`+` / `−` chips), the feature vector and text stats;
     - the TXT/JSON report downloads;
   - the CSV of verdicts marked wrong.

   It uses plain sub-headings, not tabs.
7. **"О проекте / Для жюри"** (collapsed expander): stats, model badges, feature list, three numbered how-to steps, the risk legend and the dev stack.
8. **Footer:** brand, **one short disclaimer line**, and the project line with the year.

**Helper frames:** the PWA head, the a11y script and the scroll/focus scripts are 1px `st.iframe`s. Their element containers are taken out of the flow by CSS (`position: absolute`, 0×0), so they leave no gap and no stray mark.

**Cold start:** CSS is injected first. `train_models` then loads `main`'s prebuilt `models/site_model.pkl.gz` (about a second) and only rebuilds the models when that file does not fit (fingerprint, feature schema or library versions differ; about a minute). The branded loading card (`.boot-card`, `role="status"`, "Загружаем проверку…" with an honest "can take about a minute" note; measured 22.12.2026 on a laptop: prebuilt load 1.1s including the probe re-check, fallback rebuild about 58s plus 8s of imports) is rendered before the call and cleared after it, but **fades in only after 2.5s** (`animation-delay`; hidden from screen readers until then), so on the normal fast path nobody sees it flash.

---

## The verdict pattern

The one source of truth is `fraud_logic.risk_level()`, stored as `r["risk_class"]`. Through `VERDICT_BY_LEVEL` it drives:
- the word, sentence and icon;
- the colour class;
- the advice;
- the history/batch word;
- the share text.

`pred` (threshold) never decides the wording. The same holds for the batch summary (counted by level: Опасно / Осторожно / Без явных признаков), the TXT/JSON report ("Verdict (as shown)" / `"verdict"`; the threshold decision only as a yes/no "at or above the threshold") and the mistakes CSV ("model said caution NN%"). Logs may keep raw `pred` ("Predicted", read by the feedback-to-training step) next to `"Verdict"`. The threshold slider applies from the next check.

| Level | Icon (Lucide) | Word | Sentence | History word |
|-------|---------------|------|----------|--------------|
| low | `shield-check` | Явных признаков нет | Явных признаков мошенничества не найдено — но это не гарантия. | Без явных признаков |
| mid | `alert` | ОСТОРОЖНО | Есть подозрительные признаки. Не спешите — сначала проверьте. | Осторожно |
| high | `shield-alert` | ОПАСНО | Это похоже на мошенничество. | Опасно |
| critical | `siren` | ОПАСНО | Это похоже на мошенничество. | Опасно |

- **Markup:** `<div id="fraud-result" class="verdict risk-{level}" role="alert|status" aria-atomic="true" tabindex="-1">`. It contains a 52px risk-colour icon tile with a white icon, the word (30/700, risk colour), the sentence (19/600, ink), the score line "{Уровень} — N%" (16, ink-2) and, last so that the verdict is read out first, "Проверено: «…»" with the first 60 characters of the checked text (`.verdict-checked`, 15, ink-2).
- **`role`:** `alert` for high/critical, `status` for low/mid.
- **After "Проверить":** the page scrolls to the card (`scroll_to_result`; smooth unless reduced motion) and moves focus to it. The card shows an accent focus ring only for keyboard focus (`:focus-visible`).
- **No level is ever called "safe"** («безопасно», «қауіпсіз»): a low score means "no clear signs", not a guarantee (`tests/test_fraud_logic.py` checks the words). **"mid" never uses green** anywhere: card, history, batch or share text. No result uses a green `st.success` box (`tests/test_app_streamlit.py`).

---

## Components

- **Cards:** `st.container(key="card_*")` plus CSS on `[class*="st-key-card_"]`: surface, `--border`, `--radius-lg` (`--radius-md` on phones), padding 24/26 and `--shadow-sm`. In use: `card_input` and `card_deep`.
- **Section title:** `section_title(icon, text, el_id=None)` gives a 36px `--subtle` icon tile and 20/700 text, with `role="heading" aria-level="2"`. Its `tone` argument is legacy and ignored.
- **Buttons** (all ≥ 44px tall, `--radius-sm`, weight 600):
  - **Primary (form submit):** 56px, accent fill, white 18/700 label, hover `--accent-hover`.
  - **Secondary and download:** surface fill, `--border-strong` outline, ink text, hover `--bg`.
  - **Primary link button** (iPhone tab): accent fill, white label in every state (the general link colour must not reach it).
  - **Example chips:** pill-shaped (`999px`).
  - **Button icons:** Material icons via `icon=":material/…:"`.
- **Text area and inputs:** surface, `--border-strong` outline, `--radius-md`; the message box 18px, other inputs 17px. On focus the border turns accent with a 2px solid accent ring.
- **Selectbox:** 48px tall, 17px text, the same focus ring. Its options are ≥ 44px.
- **Expanders:** surface, `--border`, `--radius-md`; summary 52px, 16/600, hover `--bg`. Sub-headings inside are `st.subheader(…, anchor=False)` at 18px.
- **Tabs:** only in the install section (the test relies on them). Each is 44px tall with an accent label and indicator when selected.
- **Numbered lists:** `.todo-list` (what to do) and `.howto-step` (about). Numbers come from CSS counters in 30/28px ink circles, never from emoji keycaps.
- **Chips:**
  - `.legend-chip` covers risk levels and highlight categories, always with a word.
  - `.feature-chip.chip-fraud / .chip-safe` show the learned words. The **`+` / `−` sign carries the meaning**; colour only repeats it; a caption explains the signs.
- **Domain box:** surface, globe icon and the domain name, then the flags as a short list (`.domain-flags`): `alert`/`siren` icon + words, 15px `--muted`, wrapping, never pipes.
- **Empty states** (`.empty-result`): a dashed `--border-strong` box with an icon tile and one friendly 17px sentence. Used for "result appears here" and "Мои проверки".
- **Expanders:** all three bottom expanders share one pattern: an icon slot on the left (`icon=`), the label, and a CSS chevron on the right that turns when open. Rules target `[data-testid="stExpander"] > details > summary` only, so a chart's own menu `<summary>` is untouched.
- **Risk meter** (specialists only): `role="img"` with an aria-label, a whole-number score, a dashed threshold line and a text legend.
- **Accuracy bars** (specialists only): `.sb-metric` rows with a name, a whole-number % and a 6px `--ink-2` bar. The final model is in `--ink`/700.
- **Advice box** (`st.container(key="advice")`): one Streamlit alert whose kind follows the level (error / warning / info), with a Material icon (`gpp_bad`, `help`, `info`).
- **Outcome disclaimer** (`.outcome-disclaimer`, `render_disclaimer()`): 15px `--muted`, next to the outcome it qualifies (under the advice, under the batch table); never between the title and the text box. The footer repeats it for a page with no result.
- **Specialist summary row** (`.tech-stats`): a `<dl>` of four bordered cells, 13px label and 20/700 value; two columns under 900px.
- **Footer:** `<footer class="footer">` with the brand, `.footer-disclaimer` (15px muted, max 60ch) and the project line with the year.
- **Icons:**
  - **Lucide SVG** via `icon(name)` (`ICON_PATHS`) for HTML: 2px stroke, `aria-hidden="true"`, always beside a word.
  - **Material icons** (`:material/…:`) for Streamlit widgets and the how-to Markdown (`help`, `check_circle`).
  - **No emoji as UI icons.** Exceptions: «📋 Вставить» and «⚠️ Похоже на мошенничество» in the how-to texts quote labels on the check page and in the extension. The arrows (→, ↗, ⋮, ↻, ⓘ) are text.

---

## Rules

1. **Never open a `<div>` in one `st.markdown` call and close it in another.** Streamlit closes it immediately. Group widgets with `st.container(key="card_*")` and style `.st-key-card_*`. One self-contained HTML string per `st.markdown` is fine.
   **Text from a visitor's message or file** goes into such HTML only as `html.escape(one_line(text))` (a blank line ends the HTML block, and the rest becomes live Markdown links), and into plain Markdown (`st.warning`) only through `plain_text()`.
2. **Icon + word + colour, never colour alone.** This covers:
   - verdicts (icon tile, word, sentence);
   - risk legend chips;
   - learned-word chips (`+`/`−`);
   - domain flags (icon + text);
   - highlight marks (underline + legend words).
3. **Inputs ≥ 16px** (17px in practice) to prevent iOS zoom.
4. **Tap targets ≥ 44px:**
   - buttons, download and link buttons;
   - language pills, tabs, expander summaries (52px);
   - the selectbox (48px) and its options;
   - the file-uploader and audio-recorder buttons;
   - the menu button.

   The help "?" icon and the slider thumb are drawn at 24px, with an invisible `::after` hit area of 44px (`inset: -10px`).
5. **Visible focus everywhere:** a 3px solid `--accent` outline with a 2px offset on links, buttons, tabs, radios, checkboxes, switches, sliders, summaries, inputs, selects and anything with `tabindex`. Text fields and selects use the accent border plus a 2px ring (the tiny input inside a select has no outline of its own). Language pills show the ring on the label through `:has(input:focus-visible)`. The install tabs draw it inside (offset -3px): their row clips a ring drawn outside.
6. **Reduced motion:** under `prefers-reduced-motion: reduce`:
   - all animations and transitions collapse to 0.01ms;
   - the loading bar stops;
   - scroll-to-verdict and scroll-to-install jump instead of sliding.

   The only motion otherwise is 150ms colour transitions on controls and the loading bar.
7. **Integer percentages only** in the UI (see Typography).
8. **Hide what is unavailable:**
   - Deep AI appears only when the key exists;
   - voice falls back to a friendly line when there is no speech-to-text;
   - visitors never see a developer or configuration message.
9. **Every string goes through `translations.py` in KZ, RU and EN**, with real Kazakh. `validate_translations()` fails on a missing key.
10. **Keep these widget keys and entry points** (tests and links depend on them):
   - `main_input_text`, `mode_select`, `batch_file_uploader`, `txt_file_uploader`;
   - the `?text=` prefill and autoscan;
   - the PWA head script;
   - the install Markdown containing `app/static/check/index.html`.

---

## Accessibility notes (shipped)

- A hidden 1px helper frame in the main column runs a page-context script (a MutationObserver re-applies it). The script:
  - sets `<html lang>` to `kk`/`ru`/`en` with the language switch (Streamlit always serves `en`);
  - gives the main column `role="main"`;
  - marks every icon ligature `aria-hidden` (`stIconMaterial`, `stExpanderIcon`, and `:material/…:` icons written in Markdown or captions), and gives every button or link that holds an icon an `aria-label` of its words alone (Streamlit leaves an empty one), so controls are announced as "Проверить сообщение", not "search Проверить сообщение";
  - names each language radio by its visible label ("Қаз" / "Рус" / "Eng"), not by its index value.
- Only `<html lang>`, the landmark, these names and the scroll/focus helpers depend on page scripts. Visible text (mode label, reasons, verdict words, history) is set from Python on every rerun.
- Switching the language re-assigns `mode_select` in `apply_lang_change`, so the mode switch shows the new language's label.
- The Markdown heading "link to heading" anchors are hidden (`stHeaderActionElements`). They were 17px tab stops with no use here.
- **Headings:** promise h1, then section titles h2, then expander sub-headings h3.

---

## Anti-patterns (do not use)

- Dark navy panels, hero gradients, particle canvases, glass cards, coloured "tone" icon tiles, metric-card grids in the main flow
- A second accent colour, or risk hues used for decoration or buttons
- Emoji as UI icons (including keycap numbers); use `icon()`, Material icons or CSS counters
- Text below 4.5:1 (e.g. the old `#94a3b8`), or `--muted` on `--subtle`
- Raw hex in new components; use the tokens (exceptions are listed above)
- Decimal percentages, or a second copy of the risk number in the main flow
- Calling a message "safe" / «безопасно» / «қауіпсіз», or a green success box on a result
- Advice that disagrees with the coloured level (e.g. reassuring text under a yellow "ОСТОРОЖНО" card); use `advice_key()`
- Main-column text below 15px, or a message box/button smaller than the readability floor
- Purple/pink AI gradients, playful or "clay" styling
- ML internals (weights, vectors, accuracy, threshold, reports) outside "Для специалистов"
- Hard-coded English or facts that drift (model count, dataset size); derive from code and update all three languages and the README together

---

## Pre-delivery checklist

- [ ] Uses the `:root` tokens; any new off-token colour is listed above with a reason
- [ ] Verdict wording and colour come from `risk_level`, through `VERDICT_BY_LEVEL`; the advice from `advice_key()`; no "safe" wording
- [ ] Main-column text ≥ 15px; message box 18px; button 56px
- [ ] No emoji as icons; every status shows icon + word + colour
- [ ] Targets ≥ 44px (small visuals get a 44px `::after` hit area); inputs ≥ 16px
- [ ] Contrast ≥ 4.5:1 for text and ≥ 3:1 for control outlines
- [ ] Visible accent focus; `prefers-reduced-motion` respected
- [ ] Works at 320px, 375px and 1280px with no horizontal scroll; Kazakh letters render
- [ ] The text box and "Проверить сообщение" are visible without scrolling at 1440×900 and 390×844
- [ ] New strings exist in KZ, RU and EN; facts match the code (6 models + stacker: LR, RF, GB, TF-IDF/NB, char n-gram LR, MLP); `python -m pytest` passes
