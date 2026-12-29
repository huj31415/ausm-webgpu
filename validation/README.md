# Validation tests

Runs the simulation in Node with the same scripts and shaders as the web page, and compares the results to exact solutions.

```
npm install
npm test
```

Needs Node 20 or newer, a GPU, and the `shared` folder next to this repository. Takes about a minute. To run only some of the tests:

```
node tests.mjs flux diamond
```

| Test | What it checks |
| --- | --- |
| `flux` | Every flux function against a separate double precision version (`reference.mjs`), for random states |
| `grid` | No inverted cells and closed cells, for all objects with both grid types, 2D and as bodies of revolution, and the rocket nozzle |
| `resize` | Changing the resolution and domain size while running |
| `freestream` | Uniform flow stays uniform when the object is removed |
| `seam` | Both sides of the seam are in the same place and have the same fluxes |
| `vortex` | A vortex crosses the seam without changing, and the error decreases with resolution |
| `diamond` | Lift and drag of a diamond airfoil against shock-expansion theory, no flow through the wall |
| `cylinder` | Stagnation pressure behind the bow shock against the Rayleigh pitot formula |
| `cone` | Pressure on a cone against the Taylor-Maccoll solution |
| `nozzle` | Mass flow and thrust of a rocket nozzle against 1D theory |
| `ui`, `uiRevolved` | The test cases in the Validation section of the page, including the numbers that it shows |

Tests use a 256x192 grid unless they need a finer one. Limits are set slightly above the current error, so a failure means that something got worse.

`app.mjs` loads the simulation. It can also be used for other experiments:

```js
import { loadApp } from "./app.mjs";

const app = await loadApp({ resolution: [512, 384] });
await app.setup({ object: "naca-4", gridType: "C-grid", mach: 0.8, AoA: 2 }); // revolve: true for a body of revolution
await app.advance(1);
const state = await app.read("state"); // any buffer or texture in storage
console.log(app.primitives(state, 0, 0)); // density, velocity, pressure
process.exit();
```
