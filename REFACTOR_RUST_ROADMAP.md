# pond_spawn → Rust Refactor

> Historical design record. Some milestones, parameter counts and mechanics below
> describe earlier implementations. See [the current engine guide](pond_core/README.md)
> and [RULES.md](RULES.md) for the shipped behavior.


**Engine status: complete.** All phases shipped, and the browser GUI with them.
Speciation and the brain-cluster view have landed too. What is left is a
speciation **tuning** pass (`PLAN_SPECIATION.md` Step 5, never validated across
seeds) and Phase 9, publishing to itch.io. Outstanding items are tracked in
[HANDOFF.md](HANDOFF.md).

---

## Status

| Phase | Description | Status |
|-------|-------------|--------|
| 0 | Pin spec, golden harness (Python seed + JSON trace) | ✅ Done |
| 1 | `pond_core` crate — data structures, brain, genome, biome, spatial | ✅ Done |
| 2 | Step loop, single-threaded — all 9 phases, SoA World, combat, reproduction | ✅ Done |
| 3 | WASM exports — `WasmWorld`, `step_n`, `get_state`, `inject_food`, `stir` | ✅ Done |
| 4 | Memory + clustering — `AgentMemory` ring buffer, dual k-means, suppression | ✅ Done |
| 5 | Performance hardening — scratch buffers, spatial combat, rayon feature, native runner | ✅ Done |
| Pass A | Continuous-space physics — steering forces, velocity integration, SpatialHashGrid | ✅ Done |
| Pass B | Canvas2D renderer — kinematic body chains, additive glow, stir + pour interaction | ✅ Done |
| 6 | Interactive GUI — morphology, cluster UI, full HUD, camera, setup, god mode, stat graphs | ✅ Done |
| 7 | Speciation — stable clusters lock in as named species (see [PLAN_SPECIATION.md](PLAN_SPECIATION.md)) | ✅ Done — `species.rs`, `naming.rs`, legend + inspector. Step 5 tuning still unvalidated |
| 8 | Brain cluster view + clustering perf — behavioural archetypes made visible, and the 50-step frame hitch removed (see [PLAN_BRAIN_VIEW.md](PLAN_BRAIN_VIEW.md)) | ✅ Done — warm start, amortized iterations, reused scratch, view gate, `archetypes.js` |
| 9 | **Publish to itch.io** | 🔜 Next |

---

## Delivery target

```
pond_core (pure Rust, no Bevy)
    └─ wasm-pack → pond_core/pkg/*.wasm  (122 KB, optimized)
          └─ Phase 6: JS renderer (Canvas2D / WebGL + physics)
```

---

## What is built

### `pond_core` crate (`pond_core/`)

All simulation logic. WASM-safe, deterministic, seeded with `ChaCha8Rng`.

**Modules:**

| File | Contents |
|------|----------|
| `src/biome.rs` | `BiomeTile` — fertility, food, movement_speed, visibility; BFS barren cluster init |
| `src/brain.rs` | Hand-rolled 5→12→12→12→8 MLP, 488 weights, ReLU, sigmoid output gates (softmax/sample retained but dead — see D1) |
| `src/genome.rs` | `Genome` + `Traits` (12 fields), mutation with D3 locked traits, `effective_mutation_rate` (D4) |
| `src/memory.rs` | `AgentMemory` — 10-action ring buffer, success detection, suppression factor |
| `src/cluster.rs` | Genome k-means (k=6) over the normalized 7-trait species signature, k-means++ init, label matching against the previous run |
| `src/brain_cluster.rs` | Brain k-means (k=24, cosine via normalized euclidean) — warm-started, amortized across steps, allocation-free, gated on the view |
| `src/species.rs` | Species registry — signature, promotion lifecycle, membership, drift, extinction |
| `src/naming.rs` | Deterministic binomial names from `(species_id, world_seed)`, inherited genus |
| `src/stats.rs` | Sampled time series for the graph panel: population, food, energy, age band, per-interval deaths |
| `src/spatial.rs` | `SpatialHashGrid` — tile-aligned buckets, f32 coords, toroidal `agents_near(radius)` |
| `src/world.rs` | `World` — SoA arrays, full step loop, scratch buffers, `get_stats()` |
| `src/wasm.rs` | `WasmWorld` — `#[wasm_bindgen]` wrapper, `get_state() → Float32Array`, state buffer layout |
| `src/bin/run.rs` | Headless native runner: `cargo run -p pond_core --bin run --release` |

**Features:**

| Feature | Effect |
|---------|--------|
| *(default)* | Single-threaded, WASM-safe |
| `wasm` | Enables `wasm-bindgen` exports (`WasmWorld`) |
| `native` | Enables `rayon` for parallel perception |

**Test suite:** 146 tests across all modules. All pass.

**Release perf (12×12, 100 agents):** ~0.003 ms/step baseline. 500 steps in 16 ms total.

**Clustering ticks are the exception, and they are expensive** — measured native
release, so the browser is slower still:

| population | cluster tick | genome k-means | brain k-means |
|---|---|---|---|
| 100 | 14.2 ms | 0.04 ms | 14.1 ms |
| 300 | 41.2 ms | 0.12 ms | 41.1 ms |
| 600 | 82.2 ms | 0.25 ms | 82.3 ms |
| 1200 | 164 ms | 0.61 ms | 156 ms |

Brain k-means is ~99.5% of it: `n × k(24) × 488 dims × 15 iters`, re-initialized
from scratch with k-means++ every run (42% of the cost is init alone). At a
16.7 ms frame budget this is a visible stutter every 50 steps even at 100
agents. *(An earlier revision of this file claimed ~4 ms here; that was never
measured and is wrong by 3–4×.)*

**Phase 8 fixed this** — the numbers above are the pre-Phase-8 measurement, kept
because they are what the work was aimed at. Brain clustering is now warm-started
(4 iterations instead of 15 once converged), amortized across steps, runs out of
reused flat buffers, and is skipped entirely unless the archetype view is open —
so the default path pays nothing at all. Re-measure with
`cargo run -p pond_core --bin run --features native --release -- --bench-cluster`.

### WASM package (`pond_core/pkg/`)

Built with `wasm-pack build pond_core --target web --features wasm`.

- `pond_core_bg.wasm` — 122 KB, wasm-opt optimized
- `pond_core.js` — ES module glue
- `pond_core.d.ts` — TypeScript types

**JS API:**
```js
import init, { WasmWorld, state_header_len, state_agent_stride, state_tile_stride } from './pond_core.js';
await init();

const world = new WasmWorld(12, 100, 42n);  // grid_size, population, seed

// Fixed-timestep loop (preferred):
function frame(ts) {
    world.update(deltaMs);          // drains accumulator in 50ms ticks
    const alpha = world.get_alpha(); // interpolation factor in [0,1)
    draw(world.get_state(), alpha);
    requestAnimationFrame(frame);
}

// Or legacy step-by-step:
world.step_n(1);

const buf = world.get_state();  // Float32Array
// buf[0..6]               → header: [agent_count, grid_size, step, total_food, avg_energy, alpha]
// buf[6 + i*12 .. +12]    → per agent: [x, y, prev_x, prev_y, energy_norm, vel_x, vel_y,
//                                        genome_cluster, brain_cluster, age_norm, aggression, speed]
// buf[6 + n*12 + t*3..]   → per tile:  [food_units, fertility, movement_speed]

world.inject_food(cx, cy, amount);               // float world coords
world.stir(cx, cy, radius, intensity);           // disturbs food, fertility, agent velocities (scatter outward)
world.pour_agents(cx, cy, count);               // spawn agents near a point
```

**Pass A changes (continuous-space physics):**

| Before | After |
|--------|-------|
| `pos_x/y: Vec<u16>` (tile grid) | `pos_x/y: Vec<f32>` (continuous [0, grid_size)) |
| `heading: Vec<u8>` (0–3 cardinal) | `vel_x/y: Vec<f32>` (tiles/sec) + `prev_x/y` for lerp |
| Discrete actions (MOVE/TURN/EAT/…) | Steering force weights (seek/wander/separate) + trigger gates (eat/reproduce/sleep) |
| `SpatialIndex` (u16 tile lookup) | `SpatialHashGrid` (f32, toroidal `agents_near(radius)`) |
| `step_n(n)` only | `update(delta_ms)` accumulator + `get_alpha()` for interpolation |
| `inject_food(x: u16, y: u16, …)` | `inject_food(cx: f32, cy: f32, …)` (world coords) |
| `stir` rotates heading | `stir` applies velocity impulse (scatter outward) |
| Agent stride = 8 | Agent stride = 12 (adds prev_x/y, vel_x/y, speed) |

**NN input/output contract (locked):**
```
Inputs  [0] energy_norm          own energy / 100
        [1] food_dist_norm        dist to nearest food / vision_radius (1.0 = none visible)
        [2] food_angle_norm       angle to food relative to velocity [-1, 1]
        [3] agent_density_norm    neighbors within 1.2 tiles / 8.0
        [4] speed_norm            |vel| / max_speed

Outputs [0] seek_weight          → force toward nearest food
        [1] wander_weight        → random perturbation force
        [2] separation_weight    → repulsion from nearby agents
        [3] flee_weight          → dormant (future)
        [4] eat_trigger          → gate > 0.5 fires do_eat()
        [5] reproduce_trigger    → gate > 0.5 fires do_reproduce()
        [6] attack_weight        → dormant (passive combat via aggression trait)
        [7] sleep_trigger        → gate > 0.5 gives back 0.05×metabolism
```

### Sim economy changes (vs Python)

| Mechanic | Before | After | Reason |
|----------|--------|-------|--------|
| Sleep | `+0.15 × metabolism` | `-0.05 × metabolism` | Rest, not recovery |
| Child energy | `= reproduction_cost` (full) | `= cost × 0.40` | Thermodynamic loss — 60% overhead |
| Memory suppression | — | `1 / (1 + success_count × 0.05)` | Successful lineages compress mutation rate |

---

## Locked-in decisions (carried from Python ratification)

| ID | Decision |
|----|----------|
| D1 | ~~Softmax-sampled action (not argmax)~~ **Superseded by Pass A.** The continuous-space physics refactor replaced discrete softmax-sampled action selection with independent per-output **sigmoid gates** (`sigmoid_outputs`): steering needs several simultaneous continuous force weights, not one mutually-exclusive action drawn from a probability simplex — softmax action selection had no meaning once agents moved by force integration instead of grid steps. `softmax`/`sample_action` remain in `brain.rs` (dead, `#[allow(dead_code)]`) for the Python-parity golden harness. |
| D2 | Food unit = 33.3 energy |
| D3 | `energy_capacity`, `mutation_rate` locked — skip RNG draw in mutate |
| D4 | `effective_mutation_rate: f32` separate heritable field; suppressed at reproduction by memory |

---

## Phase 6 — Interactive GUI (shipped)

`pond_web/` is the renderer: Canvas2D, kinematic body chains with additive glow,
stir/pour/god-mode interaction, cluster and species coloring, camera, run setup,
the inspector, and the stat graph panel. The engine stays authoritative for all
sim state; physics interpolation between ticks is client-side via `get_alpha()`.

Modules: `renderer.js`, `body.js`, `chain.js`, `morphology.js`, `color.js`,
`decode.js`, `panels.js`, `graphs.js`, `species.js`, `archetypes.js`,
`inspector.js`, `god.js`, `setup.js`, `floating.js`.

---

## Detailed plans

| Plan | Scope |
|------|-------|
| [PLAN_GRAPHS.md](PLAN_GRAPHS.md) | Live stat graphs, parity w/ the old Python matplotlib panel |
| [PLAN_SPECIATION.md](PLAN_SPECIATION.md) | Stable genome clusters lock in as named species |
| [PLAN_BRAIN_VIEW.md](PLAN_BRAIN_VIEW.md) | Behavioural archetypes made visible; clustering perf |
| [PLAN_TUNABLES.md](PLAN_TUNABLES.md) | Food regen, hunt threshold and clustering `k` as live dials (built) |

---

## Dropped — native Bevy renderer

Phase 7 was a second, native renderer built on Bevy. It is cut: the project is a
browser demo, and a second renderer is cost with no payoff for that. `pond_core`
keeps its `native` feature and headless runner, so nothing about the engine
depends on this decision being permanent.

One piece of the plan shipped and is worth keeping: `stir` and `inject_food` now
live on `World` rather than `WasmWorld`, so every interaction is reachable from
native code and the wasm layer is a thin wrapper.

---

## TODO — Phase 9: Publish to itch.io

The browser build is the deliverable. Once Phase 6 (web GUI) is solid:

- Package `pond_web/` + `pond_core/pkg/*.wasm` as an itch.io HTML5 project (zip of the static bundle, `index.html` at root of the zip).
- Verify itch.io's iframe/CSP sandboxing doesn't block the WASM fetch/instantiate path — may need to inline or same-origin the `.wasm` load.
- Confirm perf/asset size for browser play (current wasm build ~122 KB, should be fine).
- Add itch.io page copy + screenshots/GIFs (reuse `assets/gifs/*`).

---

## 1. Original Python Architecture (reference)

### Data model
- **`Environment`** owns: `grid` (`list[list[Biome]]`), `agents` (list), `agents_by_id` (dict), `position_map` (dict `(x,y)→set`)
- **`Agent`**: `energy`, `age`, `position`, `heading` 0–3, `skip_turn`, reproduction bookkeeping, `death_age`, `parent_id`, `parent_defense_bonus`, `cause_of_death`, owns a `Genome` and a `Brain` (`torch.nn.Module`)
- **`Genome`**: `id`, `traits` (12-entry dict `{min, max, mutable, value}`), `brain_weights` (flat list, 488 floats)
- **`Biome`**: `movement_speed`, `visibility`, `fertility`, `food_units`

### Performance bottlenecks (now resolved in Rust)
1. Per-agent PyTorch inference loop — 488-op MLP run through CUDA launch overhead
2. Per-agent `Brain` nn.Module construction on reproduction
3. Three-container bookkeeping (`agents`, `agents_by_id`, `position_map`) with per-step list rebuilds
4. `deepcopy` of genome dicts on every `mutate()`

### Neural net
- 5 → 12 → 12 → 12 → 8, ReLU between layers, 488 total params
- Weight layout per layer: `[weights(in×out), bias(out)]`
- Init: weights `uniform(-0.5, 0.5)`, biases `0.001`
- Output: softmax → multinomial sample (D1)

---

## 2. Crate dependencies

| Crate | Purpose |
|-------|---------|
| `rand` | RNG traits, distributions |
| `rand_chacha` | `ChaCha8Rng` — deterministic, WASM-safe |
| `serde` + `serde_json` | JSON config loading, golden snapshots |
| `smallvec` | Per-tile occupancy buckets |
| `wasm-bindgen` *(optional, `wasm` feature)* | JS↔WASM boundary |
| `rayon` *(optional, `native` feature)* | Parallel perception on native builds |
| `approx` *(dev)* | Float tolerance in tests |
