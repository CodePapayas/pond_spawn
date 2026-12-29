# pond_core

The canonical Rust engine for Pond Spawn. The same crate builds for a native
headless runner and for the browser through WebAssembly; `pond_web/` owns
rendering and the interactive analytical interface. The archived Python version
is not the current engine.

[Play the browser release](https://codepapayas.itch.io/pond-spawn) ·
[Current simulation rules](../RULES.md) · [Release packaging](../ITCH_RELEASE.md)

## Build and run

From the repository root:

```bash
# WASM build (requires wasm-pack)
wasm-pack build pond_core --target web --features wasm
python3 -m http.server
# open http://localhost:8000/pond_web/

# Native runner: grid size, initial population, steps, seed
cargo run -p pond_core --bin run --release --features native -- 24 150 10000 21
# Defaults: 12×12, 100 agents, 500 steps, seed 42.
```

The native runner supports `--dump-stats PATH` (CSV time-series), `--brains`
(optional behavioral clustering), `--no-predators`, and `--regen VALUE`.
The runner reports speciation events, population statistics and a diagnostic
state fingerprint. The browser's `m` overlay shows the same fingerprint.

**Reproducibility:** the engine uses seeded `ChaCha8Rng` and fixed simulation
steps. Record the build, seed, grid size, starting population, rule dials,
predator/disease settings and interventions. Native and WASM parity is not
currently established; compare checkpoints rather than assume exact equality.
The fingerprint covers agent IDs, positions and energy, not every field of
world state, and equal fingerprints are not proof that every field agrees.

## Architecture

| Module | Responsibility |
|---|---|
| `biome.rs` | Fertility, food units, movement modifier and visibility per tile |
| `brain.rs` | Hand-rolled 7→12→12→12→8 MLP, including traced evaluation for inspection |
| `genome.rs` | Eleven physiological traits, 512 neural parameters, generation and effective mutation rate |
| `memory.rs` | Action memory and heritable mutation-rate suppression |
| `morphology.rs` | Normalized body-shape parameters derived from traits and species founding signatures |
| `cluster.rs` | Physiological trait k-means and stable family labels |
| `brain_cluster.rs` | Optional incremental neural-parameter k-means (24 groups) |
| `species.rs`, `naming.rs` | Named lineages, promotion, natal ancestry, extinction and nomenclature |
| `disease.rs` | Pathogen definitions and epidemic parameters |
| `spatial.rs` | Tile-aligned spatial hash for toroidal neighbourhood queries |
| `stats.rs` | Engine-side rolling population and mortality samples |
| `world.rs` | SoA world state, 20 Hz continuous-space simulation, ecological mechanics |
| `schema.rs`, `wasm.rs` | Versioned flat-buffer contract with the browser; state, controls and analytics |
| `bin/run.rs` | Headless native runner and diagnostic reporting |

### Simulation step

The order is fixed in `World::step()`:

1. Regenerate food and reset per-tick food consumption.
2. Advance age, passive metabolism and illness; mark deaths.
3. Rebuild spatial buckets and collect acting agents.
4. Sense threats and compute the seven inputs for agents due to think.
5. Evaluate the MLP or reuse the agent's previous decision.
6. Integrate movement and fire at most one discrete trigger; process contagion.
7. Resolve ordinary agent-on-agent combat.
8. Spawn offspring and reap dead agents; rebuild spatial buckets.
9. Run predator hunts and manage the automatic predator pack.
10. Refit trait clusters and update the species registry every 50 ticks (or on
    a dirty cluster configuration); potentially seed a pathogen on promotion
    and update predator search images. Advance optional neural clustering
    incrementally and sample statistics every 10 ticks.

### Neural network contract

`brain.rs` derives the parameter count and slice offsets from the network
shape. There are 512 inherited parameter slots including biases
(7×12+12, twice 12×12+12, and 12×8+8). No gradient-based training takes place;
offspring inherit and mutate the parent's parameters.

Hidden layers use ReLU; output logits are converted into independent sigmoid
gates. See `World::perceive` and `integrate_agent` for the authoritative mapping.

| Input | Meaning |
|---|---|
| 0 | Own energy / energy capacity |
| 1 | Distance to nearest visible food / vision radius |
| 2 | Food bearing relative to velocity |
| 3 | Living neighbours within the agent's vision radius / 8, clamped to 0–1 |
| 4 | Current speed / maximum speed |
| 5 | Distance to the nearest visible predator / vision radius, intelligence-dependent lag |
| 6 | Threat bearing relative to velocity, same lag |

A distance input value of 1 indicates no visible target; angles are normalized to [−1, 1].
Intelligence controls neural decision cadence (1–10 ticks) and threat lag
(0–8 ticks), and incurs an energy cost.

| Output | Effect |
|---|---|
| 0 | Seek-food steering weight |
| 1 | Wander steering weight |
| 2 | Separation steering weight |
| 3 | Flee-threat steering weight |
| 4 | Eat trigger |
| 5 | Reproduce trigger |
| 6 | Attack output (dormant; combat uses the aggression-based ecological rules) |
| 7 | Sleep trigger |

Steering weights combine continuously. Of eat, reproduce and sleep, only the
highest gate above 0.5 fires in a tick. Sleep reduces energy drain; it is not
a net energy source. The inspector uses the shared traced forward pass.

## Genetics, ecology and observation

- **Genome:** eleven physiological traits, including intelligence and immunity.
  Nine can mutate; the founding energy-capacity and mutation-rate traits are
  locked. A separately stored effective mutation rate is heritable and can be
  suppressed by successful action memory. Reproduction is single-parent with
  mutation, not crossover.
- **Speciation:** k-means is an input, not a species definition. Candidate
  clusters must persist across generations, hold their shape and share of
  population, and survive a temporary mutation-rate clamp. Promoted lineages
  receive names and stable IDs; extinct records are retained. Species
  membership is established at birth or founding, rather than reclassifying
  living agents at every cluster tick. Parentage prefers recorded natal
  descent, with nearest-kin inference as a fallback.
- **Disease:** a pathogen may emerge with a newly promoted species, spread by
  proximity and cross species. Heritable immunity affects infection, duration
  and severity; survivors may acquire pathogen-specific, non-inherited
  resistance.
- **Predation:** hungry, sufficiently aggressive ordinary agents can fight
  co-tile agents. Separate automatic hunters and player-summoned hunters exert
  predation pressure. Automatic hunters are not counted as evolving agents.
- **Behavioral archetypes:** on-demand k-means over neural parameters, with
  warm-started centroids and incremental iterations. Similar parameters are
  not proof of identical behavior; the groups are intentionally unnamed.
- **Statistics:** samples every 10 ticks, retaining 600 samples (~6,000
  steps), including population, food, energy, lifespan/age distribution,
  per-cause deaths and generation statistics. The native CSV and browser use
  this same sampler.

The full rules, tradeoffs, constants, promotion thresholds and historical tuning
notes live in [RULES.md](../RULES.md).

## Renderer visual key

The browser renderer uses Canvas2D kinematic body chains and glow. Named
species have lineage-derived hue and shape; the founding centroid anchors
their silhouette with individual variation. Unassigned agents use their own
traits. Combat strategy is encoded in the halo, not the lineage's body hue.

| Visual property | Driven by |
|---|---|
| Pointed head, swept fins | Aggression |
| Length / taper | Speed |
| Body width / armour rings | Defense |
| Spikes | Attack |
| Eye size and spread | Vision |
| Glow pulse | Metabolism |
| Belly | Energy capacity |
| Brightness | Current energy |

Darker barren tiles do not regenerate food, fertile tiles support food
regrowth, and glowing green nodes represent food units.

### Browser panels and controls

The browser opens a warm-started 24×24 pond with 150 founding agents, seed 21
and 4,200 elapsed simulation ticks. A user-created run begins at tick 0.
The setup panel accepts grid sizes 6–64, starting populations 1–5,000 and
rule dials for food regeneration, aggression threshold and trait-cluster count.

| Input | Action |
|---|---|
| Click agent | Inspect traits, lineage, brain activations and energy |
| Left drag / double click | Stir the pond / pour in new agents |
| Wheel / right drag | Zoom / pan |
| Space | Pause or resume |
| + / - | Adjust simulation speed |
| G | Live population, food, energy, lifespan and death graphs |
| P | Species phylogeny (PNG and SVG exports) |
| B | Neural-parameter archetypes (enables optional clustering) |
| L | Species roster, visual legend, disease roster and population trait means |
| K | Controls key |
| D | Cluster debug overlay |
| M | Render timings, frame rate and diagnostic state fingerprint |
| ; | Sprite drawing auto / on / off |
| X | Death indicators |
| C | Hide the interface for ambient observation |
| N | New run and rule configuration |
| F / 0 | Fit / reset camera |
| [ / ] | Zoom out / in |
| Esc | Deselect / close setup where applicable |

God mode offers targeted environmental disruptions, a pond sweep, immortality
and hunter summons. Automatic predator ecology and disease have independent
controls. The phylogeny uses recorded natal ancestry when available and
nearest-kin inference otherwise; it is not an individual pedigree.

## Development notes

- The original Python engine is archived under [legacy_python](../legacy_python/README.md).
- The [Rust refactor roadmap](../REFACTOR_RUST_ROADMAP.md) and
  [speciation plan](../PLAN_SPECIATION.md) are historical design records.
  The implemented source and current [rules](../RULES.md) take precedence.
- The renderer is currently optimized for desktop mouse/keyboard input.
  Large populations can be rendering-bound; Canvas2D per-agent draw overhead
  and sprite-atlas limitations are documented in [PERF_PROBLEM.md](../PERF_PROBLEM.md).
- Keep the WASM wire format and JS readers synchronized. If a buffer layout,
  stride, brain shape or death-cause contract changes, bump the schema
  version and rebuild the bundle; the frontend checks the version at boot.
