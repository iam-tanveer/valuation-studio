---
name: Damodaran Valuation Studio
description: Archival editorial equity valuation workbench built around Aswath Damodaran's FCFF Ginzu framework
colors:
  archival-linen: "#f5f4ef"
  warm-stone-rail: "#efeee8"
  sheet-white: "#ffffff"
  sheet-subtle: "#f6f5f0"
  stone-elevated: "#eceae2"
  stone-hover: "#f2f1eb"
  hairline-border: "#dfddd4"
  slate-border: "#d6d4ca"
  structural-rule: "#c8c5b9"
  ink-charcoal: "#151514"
  prose-graphite: "#3c3b37"
  slate-ink: "#3f3e39"
  muted-stone: "#615f57"
  oxford-cobalt: "#1e3a8a"
  oxford-cobalt-hover: "#172e6e"
  cobalt-tint: "#eef2fa"
  cobalt-border: "#c5d1ec"
  forest-spruce: "#166534"
  spruce-tint: "#eef7f0"
  spruce-border: "#badac2"
  editorial-oxblood: "#991b1b"
  oxblood-tint: "#fdf2f2"
  oxblood-border: "#ecc4c4"
  warm-ochre: "#8a4b08"
  ochre-tint: "#fcf7ea"
  ochre-border: "#e6d099"
  dark-ink-canvas: "#141413"
  dark-ink-rail: "#161614"
  dark-ink-surface: "#1f1f1c"
  dark-ink-border: "#32312c"
  dark-paper-ink: "#efede5"
  dark-sapphire: "#7da2ee"
  dark-sage: "#72be8e"
  dark-terracotta: "#e28282"
typography:
  company-display:
    fontFamily: "Instrument Serif, Georgia, Times New Roman, serif"
    fontSize: "2.375rem"
    fontWeight: 400
    lineHeight: 1.08
    letterSpacing: "-0.015em"
  company-display-mobile:
    fontFamily: "Instrument Serif, Georgia, Times New Roman, serif"
    fontSize: "1.85rem"
    fontWeight: 400
    lineHeight: 1.08
    letterSpacing: "-0.015em"
  masthead-wordmark:
    fontFamily: "Instrument Serif, Georgia, serif"
    fontSize: "1.6875rem"
    fontWeight: 400
    lineHeight: 1.0
    letterSpacing: "-0.01em"
  sim-numeral:
    fontFamily: "IBM Plex Mono, ui-monospace, SFMono-Regular, Menlo, monospace"
    fontSize: "1.875rem"
    fontWeight: 600
    lineHeight: 1.2
    fontFeature: "tnum 1, zero 1"
  kpi-numeral:
    fontFamily: "IBM Plex Mono, ui-monospace, SFMono-Regular, Menlo, monospace"
    fontSize: "1.625rem"
    fontWeight: 600
    lineHeight: 1.2
    fontFeature: "tnum 1, zero 1"
  kpi-numeral-mobile:
    fontFamily: "IBM Plex Mono, ui-monospace, SFMono-Regular, Menlo, monospace"
    fontSize: "1.375rem"
    fontWeight: 600
    lineHeight: 1.2
    fontFeature: "tnum 1, zero 1"
  base-root:
    fontFamily: "IBM Plex Sans, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"
    fontSize: "16px"
    fontWeight: 400
    lineHeight: 1.58
  stat-value:
    fontFamily: "IBM Plex Mono, ui-monospace, SFMono-Regular, Menlo, monospace"
    fontSize: "0.9375rem"
    fontWeight: 600
    lineHeight: 1.35
    fontFeature: "tnum 1, zero 1"
  body:
    fontFamily: "IBM Plex Sans, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"
    fontSize: "0.875rem"
    fontWeight: 400
    lineHeight: 1.65
  data-cell:
    fontFamily: "IBM Plex Mono, ui-monospace, SFMono-Regular, Menlo, monospace"
    fontSize: "0.8125rem"
    fontWeight: 400
    lineHeight: 1.45
    fontFeature: "tnum 1, zero 1"
  card-subtitle:
    fontFamily: "IBM Plex Sans, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"
    fontSize: "0.78125rem"
    fontWeight: 400
    lineHeight: 1.4
  card-title:
    fontFamily: "IBM Plex Mono, ui-monospace, SFMono-Regular, Menlo, monospace"
    fontSize: "0.75rem"
    fontWeight: 600
    lineHeight: 1.35
    letterSpacing: "0.07em"
  nav-button:
    fontFamily: "IBM Plex Mono, ui-monospace, SFMono-Regular, Menlo, monospace"
    fontSize: "0.71875rem"
    fontWeight: 500
    lineHeight: 1.3
    letterSpacing: "0.06em"
  micro-label:
    fontFamily: "IBM Plex Mono, ui-monospace, SFMono-Regular, Menlo, monospace"
    fontSize: "0.6875rem"
    fontWeight: 600
    lineHeight: 1.35
    letterSpacing: "0.06em"
rounded:
  hair: "1px"
  xs: "3px"
  sm: "4px"
  md: "6px"
  lg: "6px"
  pill: "999px"
spacing:
  xs: "4px"
  sm: "8px"
  md: "16px"
  lg: "20px"
  xl: "32px"
components:
  button-primary:
    backgroundColor: "{colors.oxford-cobalt}"
    textColor: "{colors.sheet-white}"
    rounded: "{rounded.sm}"
    padding: "7px 15px"
    height: "36px"
  button-primary-hover:
    backgroundColor: "{colors.oxford-cobalt-hover}"
    textColor: "{colors.sheet-white}"
  button-secondary:
    backgroundColor: "{colors.sheet-white}"
    textColor: "{colors.ink-charcoal}"
    rounded: "{rounded.sm}"
    padding: "7px 15px"
    height: "36px"
  module-surface:
    backgroundColor: "{colors.sheet-white}"
    textColor: "{colors.ink-charcoal}"
    rounded: "{rounded.lg}"
    padding: "0 22px 20px"
  tab-item-active:
    backgroundColor: "{colors.sheet-white}"
    textColor: "{colors.oxford-cobalt}"
    rounded: "{rounded.sm}"
    padding: "8px 12px"
    height: "36px"
---

# Design System: Damodaran Valuation Studio

## Overview

**Creative North Star: "Archival Editorial Monograph"**

Damodaran Valuation Studio shares the calm, tactile visual identity of Tanveer Singh's quantitative portfolio (`iamtanveer.me`). Built as an Operate-mode fundamental equity research monograph on warm archival linen paper (`#f5f4ef`), it pairs crisp white hairline sheets (`#ffffff`) and recessed warm-stone header strips (`#efeee8`) with condensed `Instrument Serif` display typography (punctuated by italic Oxford Cobalt emphasis), neutral `IBM Plex Sans` filing prose, and tracked `IBM Plex Mono` telemetry.

Because valuation work spans daylight study and late-night earnings reviews, every token and Plotly exhibit ships in two composed themes: **Archival Editorial Light** (default, pinned to `iamtanveer.me`) and **Warm Ink Charcoal** dark mode (`#141413` / `#161614` / `#1f1f1c`, muted sapphire/sage/terracotta, zero neon).

**Key Characteristics:**
- Tactile print-sheet architecture: crisp `1px` hairlines (`#dfddd4`), recessed stone card headers (`#efeee8`), `4px–6px` controlled corners, and virtually zero drop shadows or decorative glow.
- Editorial display contrast: `Instrument Serif` for the masthead wordmark and primary entity titles, paired with uppercase tracked `IBM Plex Mono` navigation, buttons, column headers, and tabular numerals.
- Dignified print semantic palette: Oxford Cobalt (`#1e3a8a`) primary interactive ink paired with forest spruce (`#166534`), editorial oxblood (`#991b1b`), and warm ochre (`#8a4b08`) — never neon.
- Above-the-fold verdict clarity anchored by the 4-column accounting-ruled KPI strip and the signature **Intrinsic Value Band vs. Market Price** ribbon.

## Colors

An archival linen-and-ink daylight monograph paired with a low-glare warm charcoal dark mode, sharing one semantic vocabulary across CSS custom properties and `getPlotTheme()` Plotly layouts.

### Primary
- **Oxford Cobalt** (`#1e3a8a` resting, `#172e6e` hover): Solid primary action fill (`Run Live AI Valuation`, active Bear/Base/Bull scenario pill, skip link), italic wordmark inflection, active navigation accent, and primary chart traces (`>= 9.4:1` contrast with white ink).
- **Dark Sapphire** (`#7da2ee` in dark mode): Desaturated sapphire ink and chart series for Warm Ink Charcoal mode without neon glare.

### Neutral (Archival Light Default)
- **Archival Linen** (`#f5f4ef`): Warm paper page ground directly matching `iamtanveer.me`.
- **Warm Stone Rail** (`#efeee8`): Recessed module header strips (`card-header`), table footers, and segmented control tracks.
- **Sheet White** (`#ffffff`) & **Sheet Subtle** (`#f6f5f0`): Crisp document sheet surfaces, table headers, and range-ribbon trays.
- **Hairline Border** (`#dfddd4`) & **Structural Rule** (`#c8c5b9`): Architectural `1px` module dividers, accounting schedule rules, and control borders.
- **Ink Charcoal** (`#151514`), **Prose Graphite** (`#3c3b37`), **Muted Stone** (`#615f57`): High-legibility print ink ramp (`>= 5.8:1` across all text roles).

### Semantic Financial States
- **Forest Spruce** (`#166534` light / `#72be8e` dark): Undervalued upside (`>= +5%`), Bull case markers, passing 3P diagnostics, sustainable moat confirmations, and positive excess alpha.
- **Editorial Oxblood** (`#991b1b` light / `#e28282` dark): Overvalued downside (`<= -5%`), Bear case markers, error banners, and WACC threshold reference lines.
- **Warm Ochre** (`#8a4b08` light / `#dfb065` dark): Fair-value band (`-5%` to `+5%`), 3P diagnostic advisories, SEC extraction warnings, and market-implied growth overlays.

### Named Rules
**The Zero-Neon Print Rule.** Never introduce glowing accents, saturated cyan/magenta highlights, or SaaS gradients. Data series and valuation badges draw strictly from archival print inks (Oxford Cobalt, Forest Spruce, Editorial Oxblood, Warm Ochre).
**The Dual-Cue Financial Signal Rule.** Never encode upside, downside, or diagnostic state by hue alone—always pair semantic color with explicit `+`/`-` signs, badge text, or distinct line dash patterns.
**The Recessed Header Sheet Rule.** Every analytical `.card` uses a flush full-bleed `--bg-rail` (`#efeee8` / `#161614`) header band separated by a `1px` rule, echoing the `SELECTED WORK` sheet grammar of `iamtanveer.me`.

## Typography

**Editorial Display Font:** `Instrument Serif` (400 regular & italic), pinned directly from `iamtanveer.me` for the masthead wordmark (`Damodaran Valuation Studio`) and primary entity headings (`Salesforce, Inc. (CRM)`, Screener & Backtest titles).
**Prose & Control Font:** `IBM Plex Sans` (400, 500, 600, 700), chosen for calm readability across SEC filing theses, driver hypotheses, and form inputs.
**Telemetry & Numeric Font:** `IBM Plex Mono` (400, 500, 600) with `font-variant-numeric: tabular-nums` and `font-feature-settings: "tnum" 1, "zero" 1`, enforcing vertical decimal alignment across every KPI, DCF schedule cell, uppercase button, and navigation tab.

### Hierarchy
- **Company Display (`h2`):** `Instrument Serif`, `400`, `2.375rem` (`38px` desktop / `1.85rem` mobile), `line-height: 1.08`, `letter-spacing: -0.015em`.
- **Masthead Wordmark (`.brand h1`):** `Instrument Serif`, `400`, `1.6875rem` (`27px`), italic Oxford Cobalt inflection on `Valuation`.
- **KPI Numeral (`.display-num`):** `IBM Plex Mono`, `600`, `1.625rem` (`26px`, `1.875rem` in Sandbox readout, `1.375rem` mobile), tabular figures.
- **Module Title (`.card-title`):** `IBM Plex Mono`, `600`, `0.75rem` (`12px`), uppercase, `letter-spacing: 0.07em`.
- **Filing Prose & Theses (`.narrative-block`, `.thesis-card-body`):** `IBM Plex Sans`, `400`, `0.875rem` (`14px`), `line-height: 1.65`, capped at `56ch` with `text-wrap: pretty`.
- **Table & Schedule Data (`td`):** `IBM Plex Mono`, `400`, `0.8125rem` (`13px`), right-aligned numeric columns with sticky left row labels.
- **Micro Labels & Table Headers (`.kpi-label`, `.fund-stat-label`, `th`, `.kbd-hint`):** `IBM Plex Mono`, `600`, `0.6875rem` (`11px` floor — zero functional text below `11px`), uppercase, `letter-spacing: 0.05em–0.06em`.

## Layout

- **Max Container Width:** `1440px`, horizontally centered with `32px` desktop gutters (`14px` on `<= 768px`).
- **Grid Architecture:** Single-row desktop editorial masthead (`top-shell`) paired with a flush 4-tab hairline bar; full-width Executive Verdict Sheet (`hero-card`) with 4-column accounting-ruled KPI ledger and Valuation Range Ribbon above the fold; balanced horizontal split modules (`story-split`, `benchmarks-split`), paired chart sheets (`grid-2`), 3-column hairline-divided analytical essays (`grid-3`), and a sticky `376px` What-If modeling rail on Tab 2 (`grid-sidebar`).
- **Spacing Rhythm:** 4px base scale (`4 / 8 / 12 / 16 / 20 / 32px`), `20px` vertical module cadence, and `32px` spacing above section dividers.
- **Breakpoints:** `1200px` (collapse 2-col and sandbox sidebar to single column), `1024px` (4-col KPI -> 2-col, 3-col thesis -> stacked hairline rows, 5-col MC -> 2-col + full-width 5th cell), `768px` (static header + sticky tab bar, stacked mobile controls, hide keyboard-only jump bar), `520px` (single-column KPI stack, `40px+` touch targets).

## Elevation & Depth

Structure relies on warm tonal stepping (`#f5f4ef` -> `#efeee8` -> `#ffffff`) and crisp `1px` hairlines (`#dfddd4`). Shadows stay barely perceptible on paper sheets and reserve true depth strictly for the `Ctrl+K` modal scrim.

**Shadow Vocabulary:**
- `--shadow-sm`: `0 1px 2px rgba(21, 21, 20, 0.04)` (light) / `0 1px 2px rgba(0, 0, 0, 0.24)` (dark) — inputs and standard module sheets.
- `--shadow-md`: `0 2px 8px -2px rgba(21, 21, 20, 0.06)` (light) / `0 4px 14px -4px rgba(0, 0, 0, 0.36)` (dark) — primary executive verdict sheet.
- `--shadow-lg`: `0 20px 44px -12px rgba(21, 21, 20, 0.18), 0 4px 12px rgba(21, 21, 20, 0.08)` — `Ctrl+K` Command Palette dialog.

**The No Nested Cards Rule.** Never place a bordered rounded box inside a `.card`. Divide secondary metrics via `1px` hairline matrices (`gap: 1px; background: var(--border)`) and divide prose or schedules via flush hairline rules.

## Shapes

Sharp architectural print corners (`3px` badges/keycaps, `4px` buttons/inputs/tabs, `6px` analytical sheets and modals) with `999px` tracks used strictly for range gauges and quantile bars. Zero left-border accent tabs (`side-tab`) on rounded boxes.

## Components

- **Primary Button (`button`):** Solid Oxford Cobalt (`#1e3a8a`), uppercase tracked `IBM Plex Mono` (`0.71875rem`), `4px` radius, `36px` height (`40px` on `<= 520px`), zero drop-glow.
- **Secondary & Icon Controls (`button.secondary`):** Crisp white sheet fill with `1px solid var(--border-strong)`, uppercase tracked `IBM Plex Mono`, darkening border/text to `--accent` on hover; square `36x36px` moon/sun toggle mirrors `iamtanveer.me`.
- **Navigation Tab Bar (`.tabs-bar` / `.tab-btn`):** Flush hairline bar with uppercase tracked monospace items; active tab elevates onto crisp white (`--surface`) with `--border-strong` hairline and `--accent` ink.
- **Valuation Range Ribbon (`.val-ribbon`):** Signature above-the-fold band plotting Bear (`#991b1b`), Base (`#1e3a8a`), and Bull (`#166534`) markers against a vertical Ink Charcoal Market Price tick with clamped monospace labels.
- **Command Palette (`.cmd-overlay` / `.cmd-dialog`):** `Ctrl+K` search sheet (`max-width: 620px`) with recessed stone input header and footer, filtering all 347+ studies by ticker, company name, or Damodaran industry with full keyboard navigation.
- **Accounting Ledger Tables (`.table-wrap` / `table`):** Flush full-bleed inside `.card`, sticky header row and sticky left column, clickable sortable headers (`aria-sort`), alternating `#faf9f5` row tint, and a `2px` Oxford Cobalt bottom rule under `Free Cash Flow to Firm (FCFF)`.
- **Sticky What-If Rail (`.sandbox-rail`):** Desktop sticky parameter column (`top: 108px`) with Bear/Base/Bull presets, 7 precision sliders with delta badges (`+pp`, `bp`, `x`), and a recessed warm-stone simulated-value readout footer.

## Do's and Don'ts

### Do:
- **Do** route all surfaces, ink, and Plotly layouts through semantic CSS tokens (`--bg`, `--bg-rail`, `--surface`, `--text`, `--accent`, `--green`, `--red`, `--amber`) and `getPlotTheme()` so Light and Dark modes stay contrast-verified.
- **Do** enforce an `11px` (`0.6875rem`) minimum for every functional UI label and table header and `12px` (`0.75rem`) minimum for paragraph copy.
- **Do** constrain narrative prose blocks to `56ch` with `text-wrap: pretty`.
- **Do** guard browser-only APIs (`localStorage`, `Plotly.Plots`, `document.documentElement`, `window.innerWidth`) so Node.js behavioral tests stay green.

### Don't:
- **Don't** introduce neon glows, dark-terminal cyan/magenta accents, or generic SaaS card-inside-card nesting.
- **Don't** add `border-left: 4px` side-tabs onto rounded boxes.
- **Don't** hardcode theme-specific hex colors in dynamically generated HTML strings or Plotly chart layouts.
- **Don't** use emojis as UI chrome; use minimal monochrome SVGs (`aria-hidden="true"`) or crisp architectural hairlines.
