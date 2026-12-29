```
  ██████╗  ██████╗ ███╗   ██╗██████╗       ███████╗██████╗  █████╗ ██╗    ██╗███╗   ██╗
  ██╔══██╗██╔═══██╗████╗  ██║██╔══██╗      ██╔════╝██╔══██╗██╔══██╗██║    ██║████╗  ██║
  ██████╔╝██║   ██║██╔██╗ ██║██║  ██║      ███████╗██████╔╝███████║██║ █╗ ██║██╔██╗ ██║
  ██╔═══╝ ██║   ██║██║╚██╗██║██║  ██║      ╚════██║██╔═══╝ ██╔══██║██║███╗██║██║╚██╗██║
  ██║     ╚██████╔╝██║ ╚████║██████╔╝      ███████║██║     ██║  ██║╚███╔███╔╝██║ ╚████║
  ╚═╝      ╚═════╝ ╚═╝  ╚═══╝╚═════╝       ╚══════╝╚═╝     ╚═╝  ╚═╝ ╚══╝╚══╝ ╚═╝  ╚═══╝
```

[![Rust Tests](https://github.com/codepapayas/pond_spawn/actions/workflows/rust-test.yml/badge.svg)](https://github.com/codepapayas/pond_spawn/actions/workflows/rust-test.yml)
[![Clippy](https://github.com/codepapayas/pond_spawn/actions/workflows/rust-clippy.yml/badge.svg)](https://github.com/codepapayas/pond_spawn/actions/workflows/rust-clippy.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Language](https://img.shields.io/badge/language-rust-orange)

*************************

## ⚙️ RUST REFACTOR — READ THIS FIRST
*************************

**The simulation has been refactored from Python to Rust.** The canonical
engine is now [`pond_core`](pond_core/README.md) — a pure-Rust, seeded,
WASM-compilable crate — driven in the browser by the [`pond_web`](pond_web/)
Canvas2D renderer. The original Python implementation is archived under
[`legacy_python/`](legacy_python/README.md) for reference and no longer
reflects the live sim.

See [`REFACTOR_RUST_ROADMAP.md`](REFACTOR_RUST_ROADMAP.md) for the full refactor log
and [`pond_core/README.md`](pond_core/README.md) for the engine + renderer spec.

What the refactor changed at a glance:

- **Engine:** Python + PyTorch → hand-rolled Rust MLP (`7→12→12→12→8`, 512
  parameters including biases), SoA `World`, seeded `ChaCha8Rng`, native + WASM targets.
- **Physics:** discrete tile actions (MOVE/TURN/EAT) → continuous-space
  steering forces (seek/wander/separate/flee) + sigmoid trigger gates
  (eat/reproduce/sleep). Positions are `f32`, interpolated between 20 Hz ticks.
- **Renderer (`pond_web`):** trait-driven agent **morphology** (body shape
  reads genome traits), **lineage-derived colors** with strategy encoded in glow,
  stable cluster labels across k-means re-fits, a
  click-to-inspect **neuron panel**, a color/shape **legend**, and a running
  **average-genome** panel. Pond fills the whole window.

*************************

### Pond Spawn
![Simulation Visualization GIF](assets/gifs/rust_pond_main_interface.gif)

## Neural Network and Genome Expanded View
![Simulation GIF](assets/gifs/rust_pond_nn_inspector.gif)
**Inspect individual agents genetic makeup and neural network**
Click on any agent and view their genome and neural network to see how an agent makes their decisions in real time.

> **Status: in development.** [Run the published browser build on itch.io](https://codepapayas.itch.io/pond-spawn),
> or build locally from this repository. The browser build packages for itch.io
> with `./scripts/package_itch.sh`; see [`ITCH_RELEASE.md`](ITCH_RELEASE.md).
> Desktop mouse/keyboard controls are currently required.

*************************

## Features
*************************

- **Evolving neural-network agents** — feedforward brain (`7→12→12→12→8`,
  512 parameters including biases) per agent, inherited and mutated on
  single-parent reproduction. Eleven physiological traits (nine mutable, two
  locked) are stored alongside the neural parameters. No backprop; evolution
  is the optimizer.
- **Continuous-space physics** — agents steer via seek/wander/separate/flee forces
  and sigmoid trigger gates (eat/reproduce/sleep) instead of discrete grid
  steps; positions are `f32`, interpolated between fixed 20 Hz sim ticks.
- **Genome-driven morphology** — each agent's body shape, size, and coloring
  is derived directly from its own genome traits, so lineages are visually
  distinguishable at a glance. Named lineages anchor body shape and hue; an
  individual's traits vary the shape and its combat strategy affects the glow.
- **Opens on a living pond** — the page starts a calibrated run on load
  (24×24, 150 agents, wound 4,200 ticks forward so it already has named
  lineages in it) behind a card that explains the controls and offers a custom
  run instead. The old 12×12/100 default went extinct in about a third of seeds
  inside 10,000 ticks; the numbers and the measurements behind them are in
  [`RULES.md`](RULES.md#opening-run).
- **Run setup + live stat graphs** — choose grid size, starting population and
  seed and ecological rule dials before a run; a toggleable panel plots population,
  food, average energy, the lifespan band and per-cause deaths over the last ~6000 steps, sampled
  engine-side so nothing is lost to a dropped frame.
- **God mode** — comet, spreading salt, a sweep that empties the pond,
  immortality and player-summoned hunters. Automatic triangle hunters create
  ambient and capacity-related predation pressure; they can be disabled
  independently of player summons. See [the rules](RULES.md#ambient-predation).
- **Predators that swim** — a hunter's velocity is state, not a per-tick
  recomputation: it commits to one animal, banks onto it at a bounded turn rate,
  eases its speed between hunting, patrolling and leaving, and patrols on a
  smoothed wander when there is nothing left to cull.
- **Named species and phylogeny** — trait clusters must demonstrate persistence
  across generations and survive a mutation-rate probation period before earning
  a name. Birth membership supports lineage budding; extinct species retain
  permanent records. Press `p` for the live tree and PNG/SVG exports.
- **Disease ecology** — named pathogens can emerge at species promotion, spread
  through local contact, cross species, and cause illness or death. Resistance
  has heritable and non-inherited, acquired components.
- **Behavioral archetypes** — optional neural-parameter clustering (`b`) runs
  incrementally when enabled, separately from trait clustering. Its groups are
  similarities in parameter space, not measured behavioral classifications.
- **Click-to-inspect agent panel** — click any agent to see its energy, age,
  full trait bars, and a live-activation diagram of its neural network as it
  makes decisions in real time.
- **Running population panels** — a colors/shapes legend and an average-genome
  panel (population mean per trait, ~1200-step rolling history) update live
  alongside the sim.
- **Pond interaction** — drag to stir (disturbs food, fertility, and nearby
  agent velocity), double-click to pour in new agents at a point, wheel to zoom
  and right-drag to pan around the pond.
- **Seeded experiments** — the Rust engine uses `ChaCha8Rng` and supports
  headless native and WASM builds. Match the build, seed, run parameters and
  interventions when reproducing an experiment. Exact native/WASM parity is
  currently unresolved; the runner and `m` overlay expose a diagnostic state
  fingerprint for comparing checkpoints.

## Running locally
*************************

Prereqs: [Rust toolchain](https://rustup.rs/) + `wasm-pack`
(`cargo install wasm-pack`).

```bash
# Build the engine to WASM
wasm-pack build pond_core --target web --features wasm

# Serve the repo root and open /pond_web/ in a browser
python3 -m http.server
# then visit http://localhost:8000/pond_web/
```

Controls in the browser:

| Input | Action |
|-------|--------|
| Click agent | Open inspector panel (genome, energy, live neuron activations) |
| Click + drag | Stir the pond at that point |
| Double-click | Pour in a batch of new agents |
| Wheel | Zoom |
| Right-drag | Pan |
| `Space` | Pause / resume |
| `+` / `-` | Speed up / slow down |
| `g` | Stat graphs |
| `p` | Phylogeny tree |
| `b` | Behavioural archetypes |
| `l` | Legend column (species, traits, average genome) |
| `k` | Controls key, bottom left |
| `d` | Cluster debug overlay |
| `m` | Render timings (per-pass milliseconds, frame rate, zoom, state fingerprint) |
| `;` | Sprite drawing: auto / forced on / forced off |
| `x` | Death epitaphs (also hidden below ×3 zoom, where they cover the pond) |
| `c` | Clear the interface for an unobstructed pond |
| `n` | New run panel (grid, population, seed, rule dials) |
| `f` | Fit the whole pond |
| `[` / `]` | Zoom out / in |
| `0` | Reset the camera |
| `Esc` | Deselect agent |

To package the browser build for itch.io:

```bash
./scripts/package_itch.sh
# → dist/pond_spawn_itch.zip — upload as an HTML project
```

Upload steps and embed settings are in [`ITCH_RELEASE.md`](ITCH_RELEASE.md).

To run the sim headless (no renderer, for testing/perf work):

```bash
cargo run -p pond_core --bin run --release
```

The original Python implementation (PyTorch brains, pygame visualizer, CLI
menu) is archived in [`legacy_python/`](legacy_python/README.md) — frozen,
unmaintained, not covered by CI.
