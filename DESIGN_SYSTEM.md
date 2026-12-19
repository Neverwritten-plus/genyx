# GENYX design system

The visual language of GENYX Studio. Every colour, radius, motion curve and
spacing value the interface uses is defined here, once, as a semantic token.
Components read tokens; they never write a literal hex value.

---

## 1. Brand

| | |
|---|---|
| **GENYX** | the company and the product family |
| **GENYX Studio** | the editor product |
| **GENYX Core** | the from-scratch model, CPU-native, violet accent |
| **GENYX Vision** | the open-weight foundation engine, teal/sapphire accent |
| **Tagline** | *Intelligence That Creates.* |

### Palette

| role | name | hex |
|---|---|---|
| UI primary (`--primary`) | Intelligence Blue | `#3764DB` |
| brand lead | Cosmic Teal | `#008FBA` |
| brand peak | Genesis Violet | `#8C45CF` |
| supporting | Deep sapphire | `#5135CA` |
| supporting | Electric blue | `#2E6BE5` |
| supporting | Ocean teal | `#009DB5` |
| supporting | Royal violet | `#6338E0` |

Teal, blue and violet are the three voices of the mark: the two orbital
ribbons cross teal → blue → violet, and the wordmark runs teal → violet
across the same ramp. Supporting shades exist for hover and active states
where the primary is too strong or too weak.

The three headline colours are all **primary-grade**: Cosmic Teal is the
brand lead and the GENYX Vision accent, Intelligence Blue is the interactive
primary (`--primary`), and Genesis Violet is the GENYX Core accent. The
supporting shades are the hover, active and gradient-stop variants of those
three, never a fourth hue.

### Logo

The approved master is `public/brand/GENYX-Logo-Color.png` (2400×2400,
RGBA, transparent). Everything else is derived from it by
`scripts/build-brand.mjs` — the master is never redrawn.

| asset | use | size |
|---|---|---|
| `GENYX-Logo-Color.png` | the master, full lockup | 2400×2400 |
| `genyx-symbol.png` | the orbital symbol alone, transparent | 2048×2048 |
| `genyx-wordmark.png` | the wordmark alone, transparent | 1904×248 |
| `genyx-mark.png` | square symbol for metadata, headers | 512×512 |
| `genyx-favicon.png` | browser tab | 64×64 |
| `genyx-app-icon-192.png` / `-512.png` | installed app icons | 192 / 512 |
| `genyx-og.png` | Open Graph card | 1200×630 |
| `genyx-watermark.png` | studio overlay, 16% opacity | 512 wide |

**Clear space.** Keep at least one quarter of the symbol's height around the
mark on all sides. **Minimum size.** The symbol is legible down to 24 px; the
wordmark needs 96 px before it is set below that.

---

## 2. Tokens

Tokens live in `src/app/globals.css` and are exposed to Tailwind through
`@theme inline`.

### Brand scale

```css
--brand-teal:     #008FBA;   /* Cosmic Teal     */
--brand-blue:     #3764DB;   /* Intelligence Blue */
--brand-violet:   #8C45CF;   /* Genesis Violet  */
--brand-sapphire: #5135CA;   /* Deep sapphire   */
--brand-electric: #2E6BE5;   /* Electric blue   */
--brand-ocean:    #009DB5;   /* Ocean teal      */
--brand-royal:    #6338E0;   /* Royal violet    */
```

The brand scale is **identical in both themes** — a logo or a teal button
must not shift when the theme changes.

### Model accents

```css
--brand-core:   var(--brand-violet);   /* GENYX Core   */
--brand-vision: var(--brand-teal);     /* GENYX Vision */
```

### Surfaces

| token | dark | light |
|---|---|---|
| `--background` | `#090B18` | `#F6F8FC` |
| `--card` / `--popover` | `#14182A` | `#FFFFFF` |
| `--foreground` | `#F1F5FF` | `#101828` |
| `--muted-foreground` | `#A5AFC5` | `#475569` |
| `--primary` | `#3764DB` | `#3764DB` |
| `--primary-foreground` | `#F1F5FF` | `#F1F5FF` |
| `--border` | `rgb(255 255 255 / 12%)` | `#E4E9F2` |
| `--ring` | `#2E6BE5` | `#3764DB` |

**Parity rule.** Every semantic token has a light and a dark value. Adding a
token to one theme and not the other is a bug, not a shortcut.

### Orbital backdrop

The page background is four slow-drifting radial gradients — the orbital
motion of the mark, slowed to 26–44 seconds.

```css
--aurora-1: teal     /* the ribbon's near side */
--aurora-2: blue     /* the crossing point     */
--aurora-3: violet   /* the far side           */
--aurora-4: ocean    /* the under-ribbon glow  */
--aurora-opacity: 0.5 dark / 0.4 light
```

The class names (`aurora-blob`, `aurora-grain`) are historical. The palette
they carry is GENYX.

---

## 3. Surfaces

The interface is **glass**, not paint: translucent panels with a backdrop
blur over the orbital backdrop, so the light moves *through* the UI as the
page scrolls.

| class | use |
|---|---|
| `.surface-card` | cards and panels |
| `.surface-raised` | floating menus, popovers, the composer |
| `.glass-panel` | the theme toggle and other small chrome |
| `.glass-tabbar` | the studio's bottom tab bar |
| `.stage` | the video preview — always dark, lit from within |

Each glass surface carries an inset top highlight (`--glass-highlight`) and a
soft shadow (`--glass-shadow`), so it reads as a lit edge rather than a flat
rectangle.

---

## 4. Motion

Restrained, orbital, and always optional.

| animation | duration | easing | use |
|---|---|---|---|
| `rise-in` | 500 ms | `cubic-bezier(0.22, 1, 0.36, 1)` | content entering |
| `float` | 6 s | ease-in-out | a single element, drifting |
| `orbit` | 18 s | linear | the mark, turning slowly |
| `aurora-drift-*` | 26–44 s | ease-in-out | the backdrop blobs |

**`prefers-reduced-motion: reduce` disables every one of them.** This is not
optional — it is in the stylesheet and it is checked.

---

## 5. Accessibility

* Contrast: body text meets WCAG AA against its background in both themes.
  Secondary text (`--muted-foreground`) is AA at its size.
* Focus is visible everywhere — `--ring` drives `outline-ring/50` on every
  element, and inputs focus with a coloured border *and* a ring.
* Interactive controls are real `<button>`s with `aria-label`s; the icon
  buttons in the studio name their action.
* The theme toggle is a `radiogroup` with `aria-checked` on each option.
* Reduced motion is respected, as described above.
* Every image has an `alt`; decorative artwork is `aria-hidden`.

---

## 6. Voice

Short, concrete, and about what the tool does.

* Headlines say what you get: *"Your Complete AI Studio"*, not *"Welcome!"*.
* Body copy names the mechanism: *"a 3D U-Net we trained ourselves on
  UCF-101 actions"*.
* Claims are scoped to what was measured. The interface does not say the
  model is production ready, because the benchmark does not say it is.

---

## 7. Checklist for a new screen

1. Use tokens, never literal hex values.
2. Give the screen its light and dark values if it introduces a new token.
3. Surface it as glass over the orbital backdrop.
4. Animate with the existing curves; add a new one only if nothing fits.
5. Check it at 320 px wide and at 200% zoom.
6. Check it with reduced motion on.
7. Check the contrast in both themes.
