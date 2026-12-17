---
name: Aleph Quant
description: A B3 quote board at night behind royal-blue glass, drawn over Streamlit's native light and dark themes.
colors:
  royal-action: "#3A5FD9"
  on-royal: "#FFFFFF"
  royal-link-dark: "#8FA8FF"
  royal-link-light: "#2A4FC8"
  royal-abyss: "#060E27"
  royal-midnight: "#0B1F5C"
  royal-glass-dark: "rgba(14,30,86,0.62)"
  platinum-ground: "#F4F7FC"
  platinum-mist: "#DCE4F3"
  royal-glass-light: "rgba(255,255,255,0.78)"
  native-text-dark: "#FAFAFA"
  native-text-light: "#31333F"
  silver-secondary: "#B7C2DA"
  slate-secondary: "#44506B"
  hairline-dark: "rgba(201,209,224,0.18)"
  hairline-light: "rgba(14,26,58,0.14)"
  up-dark: "#5BD69A"
  up-light: "#0E6B3F"
  down-dark: "#FF8A7A"
  down-light: "#A3301F"
typography:
  display: { fontFamily: "Manrope, Inter, sans-serif", fontSize: "clamp(2.6rem, 5vw, 4rem)", fontWeight: 800, lineHeight: 1.05, letterSpacing: "-0.025em" }
  headline: { fontFamily: "Manrope, Inter, sans-serif", fontWeight: 700 }
  metric-figure: { fontFamily: "Inter, sans-serif", fontSize: "2rem", fontWeight: 700, fontFeature: "tnum" }
  quote-price: { fontFamily: "Inter, sans-serif", fontSize: "1.25rem", fontWeight: 500, fontFeature: "tnum" }
  quote-ticker: { fontFamily: "Manrope, Inter, sans-serif", fontSize: "1rem", fontWeight: 700 }
  body: { fontFamily: "Inter, sans-serif", fontSize: "15px", fontWeight: 400 }
  label: { fontFamily: "Inter, sans-serif", fontSize: "0.8125rem", fontWeight: 600, fontFeature: "tnum" }
  code: { fontFamily: "JetBrains Mono, monospace", fontWeight: 400 }
rounded:
  panel: "18px"
  frame: "14px"
  table: "12px"
spacing:
  page-top: "2.5rem"
  panel-pad: "clamp(18px, 2.4vw, 32px)"
  panel-gap: "1.25rem"
  divider: "2.2rem"
  band-item: "12px 24px"
  frame-pad: "10px 12px"
components:
  section-panel: { backgroundColor: "{colors.royal-glass-dark}", rounded: "{rounded.panel}", padding: "{spacing.panel-pad}" }
  section-panel-light: { backgroundColor: "{colors.royal-glass-light}", rounded: "{rounded.panel}", padding: "{spacing.panel-pad}" }
  quote-item: { typography: "{typography.quote-price}", padding: "{spacing.band-item}" }
  quote-up: { textColor: "{colors.up-dark}", typography: "{typography.label}" }
  quote-down: { textColor: "{colors.down-dark}", typography: "{typography.label}" }
  metric: { typography: "{typography.metric-figure}", rounded: "{rounded.frame}", padding: "{spacing.frame-pad}" }
  dataframe: { rounded: "{rounded.table}" }
---

# Design System: Aleph Quant

## Overview

**Creative North Star: "The Pregão at Night"**

The page is the B3 trading floor's quote board after dark, seen through royal-blue glass: the Composite's prices drift
in one band under a gold nameplate, and every section below is a lit panel on that floor. Streamlit's native theme
(`.streamlit/config.toml`, light and dark) stays underneath and writes all text, widgets and dataframes; the
one appearance in `ui/aparencia.py`, **Royal cromado**, repaints only grounds, panels, hairlines and the nameplate. No
code API sets the native theme, so it ships a light and a dark variant and follows whichever type the native menu
reports. The picker, the graphite appearance and Streamlit's own look left on 2026-12-17 (the user).
Contrast is WCAG 2.1 AA in every pairing, held by `tests/test_tema.py` and `tests/test_aparencia.py`.

**Key Characteristics:**
- Dark royal gradient ground (160deg, fixed) with a slow two-spot aurora behind the content.
- Translucent glass panels with one 1px hairline and a lit silver top edge.
- One four-step magnitude ramp for every number; tabular numerals throughout.
- Colour quarantined to the shell, data series and states; prose stays neutral.

## Colors

Night royal grounds with silver neutrals, gold for the name alone, one royal action color and a green/coral pair for
direction.

### Primary
- **Royal Action** (royal-action): the native `primaryColor` (buttons, focus), always with white text (5.5:1). Links use **Royal Link** (dark / light variants), also the dark focus ring.

### Neutral
- **Royal Abyss to Royal Midnight**: the Royal dark ground, four stops (#060E27, #0A1A4D, #0B1F5C, #071233); light
  variant runs **Platinum Ground** to **Platinum Mist**.
- **Royal Glass**: section panels, the panel color drawn at 0.62 alpha on dark, 0.78 on light.
- **Silver / Slate Secondary**: captions and secondary text per native type, at full opacity (Streamlit's
  0.6 took them under 4.5:1); also the source of the lit edge.
- **Hairline** (dark / light): every divider, panel edge, band rule, chart frame, header rule and scrollbar thumb.
- **Native Text**: Streamlit's own text colors, never overridden.
- **Silver Ramp** (`PRATA` in `ui/aparencia.py`): seven steps per native type, lightest to darkest. Dark: #EEF2FA,
  #DCE3F0, #C9D1E0, #B7C2DA, #8E9BB8, #5A6A90, #2A3556. Light: #E3E8F1, #C3CAD8, #8A94A8, #5A6478, #44506B, #26324F,
  #0E1A3A. Every neutral (secondary text, hairline base, lit edge) is a step (tested).

### States
- **Up / Down** (green / coral on dark, deep green / brick on light): day change in the quote band only; a change that rounds to zero has no
  sign and no color.

### Named Rules
**The One Hairline Rule.** Every edge on the page is 1px at one alpha: 0.18 on dark, 0.14 on light. The only exception is a panel's top edge (see Elevation).

**The Quarantined Colour Rule.** Prose stays in native neutrals. Colour lives in the shell (ground, aurora, gold name),
the data series and the up/down states.

**The Ten Slots Rule.** Each native type carries exactly ten `chartCategoricalColors`, one per slot of Streamlit's
Plotly template; fewer and Plotly drops the theme colors. Light: #2A4FC8, #5A6478, #137A4B, #C0392B, #6D3FC0,
#0E7C8C, #8A6A10, #A04B00, #3D4B66, #9C2F6B. Dark: #7B96F0, #C9D1E0, #4CC38A, #F08A76, #B39BF0, #4FC1D6, #D4AF37,
#E39B4B, #9AA6BF, #F2A7C3. Each holds 3:1 on its grounds. Charts never set their own color range.

## Typography

**Display Font:** Manrope (with Inter, sans-serif)
**Body Font:** Inter, 15px base
**Label/Mono Font:** JetBrains Mono for code

**Character:** A geometric, heavy Manrope for names and headings over a quiet Inter that does the reading and counting.

### Hierarchy
- **Display**: the nameplate "Aleph Quant" only, centered under the eagle: a produced gold wordmark.
- **Headline**: section titles; native heading weights 800, 700, 700, 600, 600, 600 (h1-h6).
- **Metric figure / Quote price / Quote ticker / Label**: the magnitude ramp, largest to smallest.
- **Body**: prose capped at 78ch.

### Named Rules
**The Magnitude Ramp Rule.** Numbers take one of four sizes: 2rem (headline figure), 1.25rem (price), 1rem
(ticker), 0.8125rem (change and labels). No fifth size; tabular numerals on all of them. The one fluid case: the four
headline cards cap 2rem at 11.5% of the card's width, so a long duration is never cut.

**The Produced Gold Rule.** The name's metal is a raster asset, never CSS gradient text (which read as a grey fade at
review). `marca/nome-dourado-escuro.webp` and `-claro.webp` (@2x, lossless) come from `scripts/nome_dourado.py`: Manrope
800 (OFL), the eagle's gold in a horizon gradient anchored on the cap height, a top-edge bevel and a thin outline. Gold
is the name's and the eagle's alone. Shown at 520px (max 86vw) with 14px of clear space under the eagle; the h1 stays in the page for
screen readers, visually hidden.

## Layout

One long single column in Streamlit's centered layout, no sidebar, 2.5rem above the first row. Order: nameplate block
(eagle 104px, gold wordmark, the author's line), the full-width quote band, then one panel per section
in story order. The first panel splits 6/5: "O que é o Aleph Quant" left, four cards two by two right
(`ui/destaques.py`: the live validation's gain, its duration as "01m 13d" over the number of sessions, the starting and the current balance, all
from the simulator's account) with their period and terms in a caption. Order: sobre, cotacoes, bolsa, backtest,
simulador, mt5, (eua when enabled), mercado. Panels are 1.25rem apart with fluid padding; Markdown dividers take 2.2rem.

## Elevation & Depth

Depth is glass over a lit ground: translucent panels let the gradient and aurora show through, plus one soft ambient
shadow per panel. Nothing lifts on interaction.

### Shadow Vocabulary
- **Panel ambient** (`box-shadow: 0 14px 36px rgba(2,6,23,0.40)` dark, `rgba(14,26,58,0.08)` light): section panels only.

### Named Rules
**The Still Panel Rule.** Panels have no hover state and never translate. The "chrome" is one lit top edge: the
secondary text color at 0.42 alpha on the 1px border, a hairline, never a stripe or pseudo-element bar.

**The Slow Flow Rule.** Motion is ambient and slow: the aurora drifts on a 38s ease-in-out loop; the band
goes to its last quote and back with ease-in-out, max(40s, 6s per ticker) each way, and pauses on hover and keyboard
focus. Both stop under reduced motion, where the band scrolls by hand.

## Shapes

Soft, nested corners that step down with scale: panels 18px, charts/metrics/expanders 14px, dataframes 12px, native
widgets and buttons at Streamlit's `medium` radius. All borders are hairlines; no fills on inner frames.

## Components

### Section panels
- Native bordered containers keyed `aq-secao-<name>`; restyled as glass with the lit top edge, ambient shadow and
  18px corners.

### Quote band (signature)
- Full-width strip between hairlines on a 3% (dark) or 3.5% (light) tint, edge-masked at 6%/94%. Each item:
  ticker, "R$ 1.234,56", signed change with a true minus; items divided by hairlines. One set, nothing repeated: the
  band drifts back and forth. Focusable region. Its place in the cycle follows the clock, so a redraw does not restart
  it. Empty quotes, no band.

### The market's day
- BOVA11's price and change in one metric, the day's main headline as a linked h3 and its source in a caption. "Por que
  a bolsa sobe/cai" only over a headline about the index; any other says it does not prove the cause (`ui/bolsa.py`).

### Charts
- Altair account charts (`ui/graficos.py`): pt-BR locale, R$ axis zoomed off zero, dd/mm daily ticks, drawdown in
  percent from zero, legend at the bottom, 2px lines, 320px tall, theme colors. Plotly equity curves: theme colorway,
  highlighted curve first (first color, 2.8px solid, others 1.5px dashed), transparent paper and plot.
- Composite, BOVA11 and Selic, always in this order (so one color each): one measure at a time from a select box, three
  metrics for the whole period and one bar each by year; the Selic becomes the zero line in measures taken over it.
- Vega svgs drop the native black ground; chart frames get the hairline but no side padding (it overflowed the panel and
  cut the last years of the Plotly curve on a phone).
- Colors follow the column order, never the alphabet: the Composite is always the first color.

### Tables
- Dataframes stay native (canvas; CSS cannot restyle them) inside a 12px hairline frame. Every number column stays a
  number under a pt-BR Styler (`ui/formato.br`), gaps included, so a header click sorts by value; the em dash in a gap is
  `placeholder=formato.TRACO`. Never write numbers as text in a sortable table.
- Measures of the three curves (`ui/alepha.py`): static `st.table`, one row per measure, horizontal rules, right-aligned,
  with what each measure means in an expander below.

## Do's and Don'ts

### Do:
- **Do** put every new section in `aparencia.painel("<name>")` in story order.
- **Do** size numbers from the magnitude ramp only (2 / 1.25 / 1 / 0.8125 rem), with tabular numerals.
- **Do** draw edges with the one hairline alpha (0.18 dark / 0.14 light).
- **Do** let charts take the theme colorway; put the highlighted series first.
- **Do** keep the light and the dark variant together and test both for WCAG AA.

### Don't:
- **Don't** add hover states, lifts or translations to panels.
- **Don't** set gradient or clipped-background text anywhere; metal comes only from the produced wordmark.
- **Don't** show a headline number without its period and terms on screen, or round it differently from its section.
- **Don't** override native text, widget or dataframe colors; repaint grounds, panels and hairlines only.
- **Don't** shorten or lengthen a chart colorway from ten.
- **Don't** use gold outside the name, the eagle and the chart slot that holds it.
