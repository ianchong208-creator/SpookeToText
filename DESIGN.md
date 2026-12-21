# SpookeToText — design system

An instrument panel, not a landing page. Near-neutral dark canvas, hairline rules,
one typeface for language and one mono face for anything the machine measured.
The only chromatic colour on the page is red, and it means exactly one thing:
**recording is happening**.

## Rules

1. **No gradients.** Not in buttons, not in the mark, not behind the content.
2. **No glow shadows.** Hierarchy comes from type size, weight and hairlines.
3. **No glass.** No `backdrop-filter`, no translucent panels.
4. **Red is reserved.** `#ff453a` appears only while recording (button, waveform
   bars, alert rule). It is never decoration and never a brand colour.
5. **Machine data is mono.** Timestamps, timer, durations, model names, backend,
   realtime factor — always `JetBrains Mono` with tabular figures.
6. **Labels start with a capital letter.** Sentence-case mono labels, weight
   500: field labels at 16px, section headings at 22px, summary label at 18px.
   Not all-caps or letterspaced.
7. **Self-hosted fonts.** The app claims to be local, so it makes zero network
   requests. No Google Fonts, no CDN.
8. **Real numbers as ornament.** The telemetry line reports what was actually
   measured (`8.4× realtime · 8.5s audio · en 99.6% · large-v3 · cuda/float16`),
   never invented marketing stats.

## Tokens

```
--bg              #0a0a0b     page
--surface         #111113     raised rows, alerts
--surface-2       #17171a     reserved
--border          #232327     hairlines
--border-strong   #323238     interactive hairlines
--text            #f2f2f3     primary
--muted           #9a9aa2     secondary
--faint           #6b6b73     labels, telemetry, idle ticks
--record          #ff453a     recording only
--warn            #ffb454     degraded state dot
--ok              #3ddc97     ready state dot
```

Type

| Role       | Face            | Size / weight        | Tracking   |
| ---------- | --------------- | -------------------- | ---------- |
| Brand      | Inter           | 16 / 600             | -0.01em    |
| Transcript | Inter           | 17 / 400 / 1.65      | -0.005em   |
| Body       | Inter           | 15 / 400 / 1.55      | 0          |
| Timer      | JetBrains Mono  | 40 / 400, tabular    | -0.02em    |
| Timestamps | JetBrains Mono  | 11.5 / 400           | 0          |
| Labels     | JetBrains Mono  | 16 / 500             | 0          |
| Summary    | JetBrains Mono  | 18 / 500 / 1.55      | 0.02em     |
| Headings   | JetBrains Mono  | 22 / 500 / 1.25      | 0.02em     |

Metrics: 4px spacing base (8 / 12 / 16 / 24 / 32 / 44), container 720px,
radius 6px controls and 10px panels, transitions 150ms ease.

## Anatomy

```
topbar      wordmark + 4-bar mark · status dot + backend
recorder    mono timer · hint · 56-bar mirrored waveform · 54px record button
settings    model · language · singlish · engine, separated by hairlines
drop        one dashed row: "drop audio or video, or browse"
transcript  capitalised mono heading · copy / download · timestamp gutter + text
telemetry   realtime factor · duration · language · model · backend
footer      mono provenance line
```

The waveform is the product made visible: 56 bars, 42ms per column, mirrored on
the centre line. Idle bars stay as 2px ticks so the surface never looks empty;
during transcription the bars pulse at low amplitude; while recording they turn
red and respond to microphone RMS.

## Files

- `static/style.css` — tokens, layout, all visual rules
- `static/index.html` — structure; no inline styles
- `static/app.js` — canvas waveform, segment rendering, telemetry
- `static/fonts/` — Inter Variable, JetBrains Mono 400/500 (woff2)
