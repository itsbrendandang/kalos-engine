# Kalos demo design

The look of the static demo (`site/`) lives here and nowhere else. Views in `site/app.js` use
these classes and tokens; they never set a colour, size or font themselves. `index.html`
links each file below directly, in this order (there is no bundler and no `@import` chain).

The palette, spacing scale, radii and dark theme are the design language of
[agent-test](https://github.com/itsbrendandang/agent-test) (`dashboard/src/design/`, MIT,
copyright team GLHF contributors). Fonts are bundled in `site/fonts/`: Geist and Geist Mono
(Vercel) and Bricolage Grotesque (The Bricolage Grotesque Project Authors), all SIL OFL 1.1;
the licence texts sit beside the files.

| File | Controls |
| --- | --- |
| `tokens.css` | Light colours, spacing, radii, data-series colours, sequential heat-map scales (`--heat-0`..`--heat-8`, `--heat-u-0`..`--heat-u-8`), layers |
| `theme.css` | Dark colours (`.dark` on `<html>`), including dark-theme heat-map scales |
| `typography.css` | Font faces and type roles |
| `layout.css` | Rail, sidebar, workspace, inspector, bottom panel, drawers below 1024 px |
| `navigation.css` | Rail buttons, sidebar lists, command palette |
| `controls.css` | Buttons, inputs, status words, copyable numbers |
| `tables.css` | Sticky-header tables |
| `inspector.css` | Tabs, key-value lists, groups, workflow step strip (`.step-strip`), scrollable inspector tables (`.table-scroll`) |
| `charts.css` | Axes, grid, series, feed/volume series (`.feed-line`, `.feed-ref`, `.vol-line`), legend, empty state, feed map (`.map-bar`, `.map-legend`, `.hm-*`), the vessel schematic canvas (it reads its colours from the tokens) |
| `explorer.css` | The Explorer map: point-cloud host, selection box, map labels (`.plume-*`), the one- or two-map stage (`.ex-stage`, `.ex-pane`), pickers (`.ex-pick`), legend swatches and value ramps (`.ex-sw`, `.ex-ramp`, `.ex-scale`). The map canvas reads its colours from the tokens |
| `motion.css` | Transitions (functional only) |

Rules: charcoal fill for the one primary action; `--brand` only as a fill behind charcoal text
(the selected sidebar row, the hovered data point); measured values are ink dots, model output is
the blue line and band, the proposal is the dashed brown line; numbers are Geist Mono with tabular
figures; Bricolage Grotesque is used for the wordmark and the view title only; no shadows except
the command palette and drawers; no card around a chart.

`gallery.html` shows the tokens and shared components in both themes.
