# Design System Master File — "Calm guardian"

> **LOGIC:** When building a specific page, first check `design-system/ai-fraud-detector/pages/[page-name].md`.
> If that file exists, its rules **override** this Master file. (The folder is empty today.)
> If not, follow the rules below.

---

**Project:** AI Fraud Detector (Streamlit, `app.py` + `translations.py`, KZ / RU / EN)
**Updated:** 2026-12-22. This file describes what ships on branch `redesign/calm-guardian`. It was written from the code, not from the brief.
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
| Text muted (captions, footer, meta) | `--muted` | `#6B6B73` | 4.8:1 on bg, 5.3:1 on surface. **Only 4.5:1 on `--subtle`: use `--ink-2` there.** |
| Accent (primary button, focus ring, links, selected states only) | `--accent` | `#4338CA` | 7.9:1 on white, white on accent 7.9:1 |
| Accent hover | `--accent-hover` | `#3730A3` | — |
| Accent soft (selected language pill) | `--accent-soft` | `#EEF0FF` | accent text on it 7.0:1 |
| Font stack | `--font` | `"Golos Text", Inter, system-ui, …` | — |
| Radii | `--radius-sm / -md / -lg` | `12px / 16px / 24px` | — |
| Shadows | `--shadow-sm / -md` | `rgba(23,23,26,.04–.06)`, low and soft | — |
| Easing | `--ease` | `cubic-bezier(.2,.8,.2,1)` | — |

`config.toml [theme]` sets `primaryColor` and `linkColor` to `#4338CA`, `backgroundColor` to `#F6F4EF`, `secondaryBackgroundColor` to `#EFECE5`, `textColor` to `#17171A`, `borderColor` to `#E2DED5`, `baseRadius`/`buttonRadius` to `12px` and `baseFontSize` to `17`. It sets the same Golos Text font, and green/orange/yellow/red/blue alert colours equal to the risk tokens below. The theme is light only (`base = "light"`). The sidebar is white.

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

- **One family:** Golos Text 400/500/600/700 (Google Fonts, `display=swap`), falling back to Inter and then system-ui. It covers every Kazakh letter (ә ғ қ ң ө ұ ү һ і) and Russian Cyrillic. Check any replacement font for these letters before adopting it.
- **Base:** 17px, line-height 1.55 (`.stApp`). Body copy is 16–17px, captions 15px (`--muted`), and footer/meta text 13–14px.
- **Scale in use:**

| Element | Size and weight |
|---------|-----------------|
| Promise (h1) | 24/600, 21 on phones |
| App name | 22/700 |
| Section title (h2) | 20/700 |
| Verdict word | 28/700, 26 on phones |
| Verdict sentence | 19/600 |
| Verdict score line | 16 |
| Sub-headings inside expanders (h3) | 18 |

- **Inputs ≥ 16px:**
  - the text area and inputs are 17px;
  - the mode selectbox and its options are 17px;
  - the primary button label is 17px.

  Anything below 16px makes iOS Safari zoom the page on focus.
- **Numbers** use `font-variant-numeric: tabular-nums` (metrics, dataframes, verdict score, accuracy bars, meter).
- **Every percentage on the page is a whole number.** People see the risk as "N из 100" via `risk_score_100()`, which is capped at 99 because no model is certain. The meter, accuracy bars, model chart, history/batch tables and TXT report also use whole numbers. Only the extension and the JSON export keep decimals.

---

## Layout and IA (top to bottom, one column)

The main column is centred with `.block-container { max-width: 820px }` (about 760px of content after padding). There is **no sidebar**: nothing is rendered there, and its collapsed toggle is hidden by CSS (it used to float over the content on phones).

1. **Header:** logo (44px) and "AI Fraud Detector", with the language switch on the right. The switch is three text pills, **Қаз / Рус / Eng**, changed through `format_func` only; the option values stay the `TEXT` keys. Below it is the one-line **promise** (`role="heading" aria-level="1"`).
2. **Input card** (`st.container(key="card_input")`), the hero:
   - the mode selectbox (`mode_select`) with all five modes: sms, call, voice, file, batch;
   - a large **empty** text area (`main_input_text`) with a placeholder (a `?text=` link pre-fills it and runs the check automatically);
   - the full-width primary button **"Проверить сообщение"**;
   - three example chips under "Попробовать пример:", which fill the box.

   Voice mode shows the recorder only when speech-to-text is installed. Otherwise it shows one calm info line pointing to the text box. File mode adds `txt_file_uploader`; batch mode swaps in the CSV form (`batch_file_uploader`).
3. **Result** (after a check; before one, a dashed empty-state hint):
   1. the **verdict card**;
   2. **"Что делать сейчас"**: 2–4 numbered actions from `advice_actions()`;
   3. **"Почему так"**: up to 4 plain reasons in the current language, the flagged domains, and the highlighted message with a legend of only the categories present;
   4. **feedback**, one quiet bordered row (`fb_row`): "Результат был точным?" plus the small "Да, верно / Нет, ошибка" kept side by side (`fb_answers`);
   5. **"Проверить другое" / "Отправить близкому"** (`next_row`): a pair of equal buttons, side by side when there is room, stacked on a phone (WhatsApp share of the verdict only, never the message);
   6. the **Deep AI card** (`card_deep`), rendered **only when `ANTHROPIC_API_KEY` is set**.
4. **"Мои проверки":** history as its own section, visible before the first check with a friendly empty state. It is a **compact list** (`.hist-list`) that fits 375px, newest first, last 20: verdict icon + word in the risk colour, "N/100", short time "dd.mm HH:MM", and the start of the text. Each entry stores `LevelKey`, so its word follows a language switch (older entries derive it from the stored risk). It offers a CSV download (every stored field) and "Clear", as a pair.
5. **"Установить на телефон":** its own section, with the "easiest way" line and an expander holding Android / iPhone / Computer tabs. It is the only way in (`show_install_instructions` still opens the expander).
6. **"Для специалистов / О модели"** (collapsed expander), which holds every model internal:
   - the decision threshold (default 0.5), the model fingerprint and held-out accuracy bars;
   - for the current result:
     - the risk meter, the per-model chart and model agreement;
     - the domain analysis, LR feature contributions and RF importances;
     - the learned vocabulary (`+` / `−` chips), the feature vector and text stats;
     - the TXT/JSON report downloads;
   - the CSV of verdicts marked wrong.

   It uses plain sub-headings, not tabs.
7. **"О проекте / Для жюри"** (collapsed expander): stats, model badges, feature list, three numbered how-to steps, the risk legend and the dev stack.
8. **Footer:** brand, **one short disclaimer line**, and the project line with the year.

**Helper frames:** the PWA head, the a11y script and the scroll/focus scripts are 1px `st.iframe`s. Their element containers are taken out of the flow by CSS (`position: absolute`, 0×0), so they leave no gap and no stray mark.

**Cold start:** CSS is injected first. A branded loading card (`.boot-card`, `role="status"`) then shows "Загружаем проверку…" while `train_models` runs, and is cleared afterwards.

---

## The verdict pattern

The one source of truth is `fraud_logic.risk_level()`, stored as `r["risk_class"]`. Through `VERDICT_BY_LEVEL` it drives:
- the word, sentence and icon;
- the colour class;
- the advice;
- the history/batch word;
- the share text.

`pred` (threshold) never decides the wording. The same holds for the batch summary (counted by level: Опасно / Осторожно / Похоже на безопасное), the TXT/JSON report ("Verdict (as shown)" / `"verdict"`; the threshold decision only as a yes/no "at or above the threshold") and the mistakes CSV ("model said caution NN%"). Logs may keep raw `pred` ("Predicted", read by the feedback-to-training step) next to `"Verdict"`. The threshold slider applies from the next check.

| Level | Icon (Lucide) | Word | Sentence | History word |
|-------|---------------|------|----------|--------------|
| low | `shield-check` | Похоже на безопасное | Явных признаков мошенничества не найдено. | Похоже на безопасное |
| mid | `alert` | ОСТОРОЖНО | Есть подозрительные признаки. Не спешите — сначала проверьте. | Осторожно |
| high | `shield-alert` | ОПАСНО | Это похоже на мошенничество. | Опасно |
| critical | `siren` | ОПАСНО | Это похоже на мошенничество. | Опасно |

- **Markup:** `<div id="fraud-result" class="verdict risk-{level}" role="alert|status" aria-atomic="true" tabindex="-1">`. It contains a 52px risk-colour icon tile with a white icon, the word (28/700, risk colour), the sentence (19/600, ink) and the score line "{Уровень} — N из 100" (16, ink-2).
- **`role`:** `alert` for high/critical, `status` for low/mid.
- **After "Проверить":** the page scrolls to the card (`scroll_to_result`; smooth unless reduced motion) and moves focus to it. The card shows an accent focus ring only for keyboard focus (`:focus-visible`).
- **"mid" never uses green or "safe" wording** anywhere: card, history, batch or share text.

---

## Components

- **Cards:** `st.container(key="card_*")` plus CSS on `[class*="st-key-card_"]`: surface, `--border`, `--radius-lg` (`--radius-md` on phones), padding 24/26 and `--shadow-sm`. In use: `card_input` and `card_deep`.
- **Section title:** `section_title(icon, text, el_id=None)` gives a 36px `--subtle` icon tile and 20/700 text, with `role="heading" aria-level="2"`. Its `tone` argument is legacy and ignored.
- **Buttons** (all ≥ 44px tall, `--radius-sm`, weight 600):
  - **Primary (form submit):** 52px, accent fill, white 17px label, hover `--accent-hover`.
  - **Secondary and download:** surface fill, `--border-strong` outline, ink text, hover `--bg`.
  - **Example chips:** pill-shaped (`999px`).
  - **Button icons:** Material icons via `icon=":material/…:"`.
- **Text area and inputs:** surface, `--border-strong` outline, `--radius-md`, 17px. On focus the border turns accent with a 2px solid accent ring.
- **Selectbox:** 48px tall, 17px text, the same focus ring. Its options are ≥ 44px.
- **Expanders:** surface, `--border`, `--radius-md`; summary 52px, weight 600, hover `--bg`. Sub-headings inside are `st.subheader(…, anchor=False)` at 18px.
- **Tabs:** only in the install section (the test relies on them). Each is 44px tall with an accent label and indicator when selected.
- **Numbered lists:** `.todo-list` (what to do) and `.howto-step` (about). Numbers come from CSS counters in 30/28px ink circles, never from emoji keycaps.
- **Chips:**
  - `.legend-chip` covers risk levels and highlight categories, always with a word.
  - `.feature-chip.chip-fraud / .chip-safe` show the learned words. The **`+` / `−` sign carries the meaning**; colour only repeats it; a caption explains the signs.
- **Domain box:** surface, globe icon and the domain name, then the flags as a short list (`.domain-flags`): `alert`/`siren` icon + words, 15px `--muted`, wrapping, never pipes.
- **Empty states** (`.empty-result`): a dashed `--border-strong` box with an icon tile and one friendly sentence. Used for "result appears here" and "Мои проверки".
- **Expanders:** all three bottom expanders share one pattern: an icon slot on the left (`icon=`), the label, and a CSS chevron on the right that turns when open. Rules target `[data-testid="stExpander"] > details > summary` only, so a chart's own menu `<summary>` is untouched.
- **Risk meter** (specialists only): `role="img"` with an aria-label, a whole-number score, a dashed threshold line and a text legend.
- **Accuracy bars** (specialists only): `.sb-metric` rows with a name, a whole-number % and a 6px `--ink-2` bar. The final model is in `--ink`/700.
- **Footer:** `<footer class="footer">` with the brand, `.footer-disclaimer` (14px muted, max 60ch) and the project line with the year.
- **Icons:**
  - **Lucide SVG** via `icon(name)` (`ICON_PATHS`) for HTML: 2px stroke, `aria-hidden="true"`, always beside a word.
  - **Material icons** (`:material/…:`) for Streamlit widgets and the how-to Markdown (`help`, `check_circle`).
  - **No emoji as UI icons.** Exceptions: «📋 Вставить» and «⚠️ Похоже на мошенничество» in the how-to texts quote labels on the check page and in the extension. The arrows (→, ↗, ⋮, ↻, ⓘ) are text.

---

## Rules

1. **Never open a `<div>` in one `st.markdown` call and close it in another.** Streamlit closes it immediately. Group widgets with `st.container(key="card_*")` and style `.st-key-card_*`. One self-contained HTML string per `st.markdown` is fine.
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
5. **Visible focus everywhere:** a 3px solid `--accent` outline with a 2px offset on links, buttons, tabs, radios, checkboxes, switches, sliders, summaries, inputs, selects and anything with `tabindex`. Text fields use the accent border plus a 2px ring. Language pills show the ring on the label through `:has(input:focus-visible)`.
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
- ML internals (weights, vectors, accuracy, threshold, reports) outside "Для специалистов"
- Hard-coded English or facts that drift (model count, dataset size); derive from code and update all three languages and the README together

---

## Pre-delivery checklist

- [ ] Uses the `:root` tokens; any new off-token colour is listed above with a reason
- [ ] Verdict wording and colour come from `risk_level`, through `VERDICT_BY_LEVEL`
- [ ] No emoji as icons; every status shows icon + word + colour
- [ ] Targets ≥ 44px (small visuals get a 44px `::after` hit area); inputs ≥ 16px
- [ ] Contrast ≥ 4.5:1 for text and ≥ 3:1 for control outlines
- [ ] Visible accent focus; `prefers-reduced-motion` respected
- [ ] Works at 375px and 1280px with no horizontal scroll; Kazakh letters render
- [ ] New strings exist in KZ, RU and EN; `python -m pytest` passes
