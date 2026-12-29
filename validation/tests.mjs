// Usage: node tests.mjs [test names...]
import { execFile } from "node:child_process";
import { fileURLToPath } from "node:url";
import { loadApp } from "./app.mjs";
import { slau, slau2, ausmPlusUp, coneFlow } from "./reference.mjs";

const gridTypes = ["O-grid", "C-grid"];
const objects = ["polygon", "circle", "naca-4", "airfoil-dat", "sears-haack", "haack-projectile"];
const max = (values) => values.reduce((a, b) => Math.max(a, b), -Infinity);

let failed = 0;
const format = (value) => Math.abs(value) >= 1e-3 || value === 0 ? value.toFixed(4) : value.toExponential(1);
function check(name, value, limit) {
  const pass = value <= limit; // false for NaN
  if (!pass) failed++;
  console.log(`  ${pass ? "pass" : "FAIL"}  ${name}: ${format(value)} (limit ${format(limit)})`);
}
const checkExact = (name, value, exact, tolerance) =>
  check(`${name}: ${format(value)}, exact ${format(exact)}, relative error`, Math.abs(value / exact - 1), tolerance);
const checkErrors = (app) => {
  check("GPU errors", app.errors.length, 0);
  if (app.errors.length) console.log(app.errors[0]);
};

// force coefficients from the shader used for the graphs
async function forceCoefficients(app) {
  const [forceX, forceY] = await app.read("forceVector");
  const [cos, sin] = app.run("[...xyAoA]");
  const q = app.run("referenceForce()");
  return { Cl: (forceY * cos - forceX * sin) / q, Cd: (forceX * cos + forceY * sin) / q };
}

// mass flux through the object relative to the mass flux through its frontal area
async function wallLeakage(app) {
  const fluxY = await app.read("fluxY");
  const [start, end] = app.run("[...uni.values.wallRange]");
  let leakage = 0;
  for (let x = start; x < end; x++) leakage += Math.abs(fluxY[app.faceIndex(x, 0)]);
  return leakage / app.run("inRho * actualInflowVel * currentObject.frontalArea / currentObject.forceScale[0]");
}

// number of cells that don't have the right orientation
async function countInvertedCells(app) {
  const grid = await app.read("gridPoints0");
  const point = (x, y) => grid.subarray(app.vertexIndex(x, y), app.vertexIndex(x, y) + 2);
  let inverted = 0;
  for (let y = 0; y < app.N; y++) {
    for (let x = 0; x < app.M; x++) {
      const [a, b, c, d] = [point(x, y), point(x + 1, y), point(x, y + 1), point(x + 1, y + 1)];
      if (!((d[0] - a[0]) * (c[1] - b[1]) - (c[0] - b[0]) * (d[1] - a[1]) < 0)) inverted++;
    }
  }
  return inverted;
}

const tests = {
  // every cell has to be closed and have the same orientation, at the resolution that the app uses
  async grid() {
    const app = await loadApp({ resolution: [512, 384] });
    const cases = [
      ...gridTypes.flatMap((gridType) => objects.flatMap((object) => [[object, gridType, false], [object, gridType, true]])),
      ["rocket-nozzle", "", false], ["rocket-nozzle", "", true],
    ];
    for (const [object, gridType, revolve] of cases) {
      app.run(`updateGridBoundaries("${object}", "${gridType}", ${revolve}); prepareGrid()`);
      await app.idle();
      const [normals, areas] = [await app.read("faceNormals"), await app.read("gridArea")];
      const normal = (x, y, isEta) => normals.subarray(app.vertexIndex(x, y) + 2 * isEta, app.vertexIndex(x, y) + 2 * isEta + 2);
      let openness = 0;
      for (let y = 0; y < app.N; y++) {
        for (let x = 0; x < app.M; x++) {
          const faces = [normal(x, y, 0), normal(x + 1, y, 0), normal(x, y, 1), normal(x, y + 1, 1)];
          const sum = [0, 1].map((axis) => faces[1][axis] - faces[0][axis] + faces[3][axis] - faces[2][axis]);
          sum[1] -= areas[4 * (x + y * app.M) + 1]; // the two sides of the slice for bodies of revolution
          openness = Math.max(openness, Math.hypot(...sum) / max(faces.map((face) => Math.hypot(...face))));
        }
      }
      const name = [gridType, object, revolve && "revolved"].filter(Boolean).join(" ");
      check(`${name}, inverted cells`, await countInvertedCells(app), 0);
      check(`${name}, sum of normals`, openness, 1e-4);
    }
    checkErrors(app);
  },

  // change the resolution and domain size while running, using the inputs in the UI
  async resize() {
    const app = await loadApp();
    await app.frames(2, 20);
    for (const [inputs, cells] of [
      [{ cellsX: 508, cellsY: 252, domainWidth: 20, domainHeight: 16, objectType: "naca-4", gridType: "C-grid" }, [508, 252]],
      [{ cellsX: 130, cellsY: 1, domainWidth: 1, domainHeight: 2, objectType: "circle", gridType: "O-grid" }, [124, 124]], // moved to allowed values
      [{ cellsX: 252, cellsY: 188, domainWidth: 40, domainHeight: 40, objectType: "polygon", gridType: "O-grid" }, [252, 188]],
    ]) {
      await app.updateGrid(inputs);
      const name = `${app.M}x${app.N} cells, ${app.io.domainWidth.value}x${app.io.domainHeight.value} domain`;
      check(`${name}, difference from expected cells`, Math.abs(app.M - cells[0]) + Math.abs(app.N - cells[1]), 0);
      check(`${name}, inverted cells`, await countInvertedCells(app), 0);
      await app.frames(20, 50);
      await app.updateOutputs();
      check(`${name}, wall leakage`, app.run("errorHistory.samples.at(-1).leak"), 1e-4);
      check(`${name}, invalid states`, (await app.read("state")).filter(Number.isNaN).length, 0);
    }
    // two updates at the same time
    await Promise.all([app.updateGrid({ cellsX: 508 }), app.updateGrid({ cellsX: 252, cellsY: 252 })]);
    await app.frames(2, 20);
    checkErrors(app);
  },

  // the shaders have to calculate the same fluxes as a separate implementation for random states
  async flux() {
    const app = await loadApp();
    const { device, run } = app;
    app.callbacks.muscl(false); // first order, so that each flux only depends on the two cells next to the face
    const normals = await app.read("faceNormals");
    let seed = 1;
    const random = (min, max) => min + (max - min) * (seed = seed * 48271 % 2147483647) / 2147483647;
    const flows = {
      "Mach 0.05": { machInf: 0.05, state: () => [random(0.995, 1.005), random(0.05, 0.07), random(-0.01, 0.01), random(0.995, 1.005) / 1.4] },
      "subsonic": { machInf: 0.5, state: () => [random(0.5, 1.5), random(-0.8, 0.8), random(-0.8, 0.8), random(0.4, 1.4)] },
      "supersonic": { machInf: 2, state: () => [random(0.2, 2.2), random(-3, 3), random(-3, 3), random(0.2, 2.2)] },
    };
    const solvers = {
      "SLAU": ["SLAUFluxShaderCode", slau],
      "SLAU2": ["SLAU2FluxShaderCode", slau2],
      "AUSM+-up": ["AUSMupFluxShaderCode", ausmPlusUp],
    };
    for (const [flowName, { machInf, state }] of Object.entries(flows)) {
      const cells = Array.from({ length: run("totalCellCount[0] * totalCellCount[1]") }, state);
      const cell = (x, y) => cells[app.cellIndex(x, y) / 4];
      device.queue.writeBuffer(run("storage.state"), 0,
        new Float32Array(cells.flatMap(([rho, u, v, p]) => [rho, rho * u, rho * v, p / 0.4 + 0.5 * rho * (u * u + v * v)])));
      const [Kp, Ku] = [0.25, 0.75];
      run(`uni.values.K_p.set([${Kp}]); uni.values.K_u.set([${Ku}]); uni.values.inflowV.set([${machInf}, 0]); uni.update(device.queue)`);

      for (const [solver, [shader, reference]] of Object.entries(solvers)) {
        const pipeline = device.createComputePipeline({
          layout: "auto",
          compute: { module: device.createShaderModule({ code: run(shader) }), constants: { WG_X: 16, WG_Y: 16, STRIDE: run("totalCellCount[0]") } },
        });
        const encoder = device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, device.createBindGroup({
          layout: pipeline.getBindGroupLayout(0),
          entries: [{ buffer: run("uni.gpuBuffer") }, run("storage.faceNormals").createView(), ...["state", "fluxX", "fluxY"].map((name) => ({ buffer: run(`storage.${name}`) }))]
            .map((resource, binding) => ({ binding, resource })),
        }));
        pass.dispatchWorkgroups(Math.ceil((app.M + 1) / 16), Math.ceil((app.N + 1) / 16));
        pass.end();
        device.queue.submit([encoder.finish()]);

        const fluxes = [await app.read("fluxX"), await app.read("fluxY")];
        let [sum, count] = [0, 0];
        for (let y = 0; y < app.N; y++) {
          for (let x = 0; x < app.M; x++) {
            for (const isEta of [0, 1]) {
              const vertex = app.vertexIndex(x, y) + 2 * isEta;
              const length = Math.hypot(normals[vertex], normals[vertex + 1]);
              const normal = [normals[vertex] / length, normals[vertex + 1] / length];
              const expected = reference(cell(x - 1 + isEta, y - isEta), cell(x, y), normal, { machInf, Kp, Ku });
              const difference = expected.map((value, i) => fluxes[isEta][app.faceIndex(x, y) + i] / length - value);
              sum += Math.hypot(...difference) / Math.max(Math.hypot(...expected), 1e-3); // both can be exactly 0 when the flow separates
              count++;
            }
          }
        }
        check(`${solver}, ${flowName}, mean relative difference`, sum / count, 1e-5);
      }
    }
    checkErrors(app);
  },

  // uniform flow has to stay uniform on any grid, tests the metrics and connections when the object is replaced with a farfield boundary
  async freestream() {
    const app = await loadApp();
    app.run(`{
      const original = buildGhostCells;
      buildGhostCells = (edges) => original({ ...edges, bottom: (x) => edges.bottom(x) === "wall" ? "farfield" : edges.bottom(x) });
    }`);
    for (const [gridType, revolve] of gridTypes.flatMap((gridType) => [[gridType, false], [gridType, true]])) {
      await app.setup({ object: "naca-4", gridType, revolve, mach: 0.8, AoA: 20 }); // the angle is ignored for bodies of revolution
      await app.frames(5, 100);
      const state = await app.read("state");
      const inflow = app.run("[...uni.values.inState]");
      let error = 0;
      for (let y = 0; y < app.N; y++) {
        for (let x = 0; x < app.M; x++) {
          for (let i = 0; i < 4; i++) error = Math.max(error, Math.abs(state[app.cellIndex(x, y) + i] - inflow[i]));
        }
      }
      check(`${gridType}${revolve ? " revolved" : ""}, max difference from inflow after 500 steps`, error, 1e-3);
    }
    checkErrors(app);
  },

  // both sides of the seam have to be in the same place and have exactly the same fluxes, otherwise mass isn't conserved
  async seam() {
    const app = await loadApp();
    for (const gridType of gridTypes) {
      await app.setup({ object: "naca-4", gridType, mach: 0.9, AoA: 8 });
      await app.advance(0.5);
      await app.updateOutputs(); // the next frame measures errors again, which calculates all fluxes from the same state
      await app.frames(1, 1);
      const grid = await app.read("gridPoints0");
      const isCGrid = gridType === "C-grid";
      const flux = await app.read(isCGrid ? "fluxY" : "fluxX");
      const seamLength = isCGrid ? app.run("uni.values.wallRange[0]") : app.N;
      let [gap, difference, largest] = [0, 0, 0];
      for (let i = 0; i < seamLength; i++) {
        const [a, b] = isCGrid ? [[i, 0], [app.M - i, 0]] : [[0, i], [app.M, i]];
        gap = Math.max(gap, Math.hypot(...[0, 1].map((axis) => grid[app.vertexIndex(...a) + axis] - grid[app.vertexIndex(...b) + axis])));
        // both sides of a C-grid seam are eta = 0, so the normals point in opposite directions
        const [faceA, faceB, sign] = isCGrid ? [[i, 0], [app.M - 1 - i, 0], -1] : [a, b, 1];
        for (let k = 0; k < 4; k++) {
          const [fluxA, fluxB] = [flux[app.faceIndex(...faceA) + k], flux[app.faceIndex(...faceB) + k]];
          difference = Math.max(difference, Math.abs(fluxA - sign * fluxB));
          largest = Math.max(largest, Math.abs(fluxA));
        }
      }
      check(`${gridType}, distance between sides`, gap, 0);
      check(`${gridType}, relative flux difference`, difference / largest, 1e-6);
    }
    checkErrors(app);
  },

  // an isentropic vortex should move with the flow without changing, here it crosses the seam
  async vortex() {
    const [mach, strength, radius, duration] = [0.5, 0.3, 0.15, 0.3];
    const velocity = [mach * Math.cos(Math.PI / 6), mach * Math.sin(Math.PI / 6)];
    const start = [0.25, -0.04];
    const exact = (x, y, time) => {
      const dx = (x - start[0] - velocity[0] * time) / radius;
      const dy = (y - start[1] - velocity[1] * time) / radius;
      const profile = strength * Math.exp((1 - dx * dx - dy * dy) / 2);
      const temperature = (1 - 0.2 * profile ** 2) / 1.4; // p / rho
      const rho = (1.4 * temperature) ** 2.5;
      return [rho, velocity[0] - profile * dy, velocity[1] + profile * dx, rho * temperature];
    };
    for (const gridType of gridTypes) {
      const errors = [];
      for (const resolution of [[256, 192], [512, 384]]) {
        const app = await loadApp({ resolution });
        await app.setup({ object: "circle", gridType, mach, AoA: 30 });
        await app.setState((x, y) => exact(x, y, 0));
        const [maxWaveSpeed] = await app.read("maxWaveSpeed");
        const steps = Math.ceil(duration * maxWaveSpeed / 0.8 / 100) * 100;
        app.run(`uni.values.maxdt.set([maxdt = ${duration / steps}])`);
        await app.frames(steps / 100, 100);

        const [state, grid, areas] = [await app.read("state"), await app.read("gridPoints0"), await app.read("gridArea")];
        let [error, totalArea] = [0, 0];
        for (let y = 0; y < app.N; y++) {
          for (let x = 0; x < app.M; x++) {
            const center = app.cellCenter(grid, x, y);
            if (Math.hypot(...center.map((c, axis) => c - start[axis] - velocity[axis] * duration)) > 3 * radius) continue;
            const area = areas[4 * (x + y * app.M)];
            error += area * Math.abs(app.primitives(state, x, y)[0] - exact(...center, duration)[0]);
            totalArea += area;
          }
        }
        errors.push(error / totalArea);
        checkErrors(app);
        app.device.destroy();
      }
      check(`${gridType}, mean density error at full resolution`, errors[1], 1e-3);
      check(`${gridType}, error ratio when doubling the resolution (0.25 for 2nd order)`, errors[1] / errors[0], 0.35);
    }
  },

  // compare to shock-expansion theory, wave drag and lift are determined by the pressure on each of the 4 sides
  async diamond() {
    const app = await loadApp();
    for (const [mach, AoA] of [[2, 0], [3, 4]]) {
      const exact = app.run(`theory.diamondAirfoil(${mach}, diamondHalfAngle, ${AoA * Math.PI / 180})`);
      for (const gridType of gridTypes) {
        await app.setup({ object: "polygon", gridType, mach, AoA });
        await app.advance(2);
        const name = `${gridType}, Mach ${mach}, ${AoA}° AoA`;
        const { Cl, Cd } = await forceCoefficients(app);
        checkExact(`${name}, Cd`, Cd, exact.Cd, 0.03);
        if (AoA) checkExact(`${name}, Cl`, Cl, exact.Cl, 0.03);
        check(`${name}, wall leakage`, await wallLeakage(app), 1e-5);
      }
    }
    checkErrors(app);
  },

  // bow shock in front of a cylinder
  async cylinder() {
    const app = await loadApp();
    const mach = 3;
    for (const gridType of gridTypes) {
      for (const solver of ["SLAU2", "AUSM+-up"]) {
        await app.setup({ object: "circle", gridType, mach, solver });
        await app.advance(1.5);
        const state = await app.read("state");
        const wallPressures = Array.from({ length: app.M }, (_, x) => app.primitives(state, x, 0)[3]).slice(...app.run("[...uni.values.wallRange]"));
        checkExact(`${gridType}, ${solver}, stagnation pressure`, max(wallPressures) * 1.4, app.run(`theory.pitotPressure(${mach})`), 0.01);
      }
    }
    checkErrors(app);
  },

  // pressure is constant along the front of a cone in supersonic flow, much lower than on a wedge with the same angle
  async cone() {
    const app = await loadApp();
    // thicker than the default, a thin cone needs a finer grid: with a slope of 0.1 the error is 11% here, 7% at 512x384, and 2% at 1024x768
    const slope = 0.3;
    app.run(`objectOutlines.polygon = (n) => sampleOutline((t) => generatePolygonBoundary(t, 0.1, 4, ${slope}, 0, objectXOffset), n)`);
    for (const [mach, gridType, solver] of [[2, "O-grid", "SLAU2"], [2, "C-grid", "SLAU"], [3, "O-grid", "AUSM+-up"]]) {
      await app.setup({ object: "polygon", gridType, revolve: true, mach, solver });
      await app.advance(2);
      const [state, grid] = [await app.read("state"), await app.read("gridPoints0")];
      const middle = app.run("objectXOffset - 0.05"); // of the front half
      let closest = 0;
      for (let x = app.run("uni.values.wallRange[0]"); x < app.M; x++) {
        const distance = (cell) => Math.abs(app.cellCenter(grid, cell, 0)[0] - middle);
        if (!closest || distance(x) < distance(closest)) closest = x;
      }
      const pressure = (value) => (value * 1.4 - 1) / (0.7 * mach ** 2); // coefficient
      checkExact(`${gridType}, ${solver}, Mach ${mach}, pressure coefficient`, pressure(app.primitives(state, closest, 0)[3]),
        pressure(coneFlow(mach, Math.atan(slope)) / 1.4), 0.03);
      check(`${gridType}, ${solver}, Mach ${mach}, wall leakage`, await wallLeakage(app), 1e-5);
    }
    checkErrors(app);
  },

  // mass flow and thrust of a rocket nozzle, starting with the ramp that the app uses, with each solver at the default CFL factor
  async nozzle() {
    const app = await loadApp();
    const angle = Math.PI / 12; // of the diverging cone
    for (const [revolve, chamberPressure, solver] of [[true, 100, "SLAU2"], [true, 25, "SLAU"], [true, 400, "AUSM+-up"], [false, 100, "SLAU2"]]) {
      app.callbacks.solver(solver);
      app.callbacks.inflowVel(0);
      app.callbacks.chamberPressure(chamberPressure);
      app.io.revolve.checked = revolve;
      await app.updateGrid({ objectType: "rocket-nozzle" });
      const measurements = [];
      for (let i = 0; i < 80; i++) {
        await app.frames(5, 100);
        await app.updateOutputs();
        if (i >= 60) measurements.push(app.run("nozzleMeasurement"));
      }
      const mean = (key) => measurements.reduce((sum, measurement) => sum + measurement[key] / measurements.length, 0);
      const name = `${revolve ? "revolved" : "planar"}, ${solver}, chamber pressure ${chamberPressure}`;
      const { ideal } = measurements.at(-1);
      checkExact(`${name}, mass flow`, mean("massFlow"), ideal.massFlow, 0.02);
      // part of the momentum is lost since the flow leaves at an angle
      const pressureThrust = (ideal.exitPressure - 1 / chamberPressure) * app.run("nozzleAreaRatio");
      const divergence = revolve ? (1 + Math.cos(angle)) / 2 : Math.sin(angle) / angle;
      checkExact(`${name}, thrust`, mean("thrust"), (ideal.thrust - pressureThrust) * divergence + pressureThrust, 0.02);
      check(`${name}, wall leakage`, app.run("errorHistory.samples.at(-1).leak"), 1e-4);
      check(`${name}, invalid states`, (await app.read("state")).filter(Number.isNaN).length, 0);
    }
    checkErrors(app);
  },

  // run the test cases from the UI and check the numbers that it displays
  ui: () => runTestCases((name) => !isRevolved(name)),
  uiRevolved: () => runTestCases(isRevolved),
};

const isRevolved = (name) => ["Sphere, Mach 3", "Rocket nozzle"].includes(name);
async function runTestCases(filter) {
  const limits = { "Diamond, Mach 2": 0.03, "Diamond, Mach 3, 4°": 0.03, "Cylinder, Mach 3": 0.01, "Cylinder, Mach 0.3": 0.1, "Sphere, Mach 3": 0.025, "Rocket nozzle": 0.02 };
  const app = await loadApp();
  for (const name of app.run("Object.keys(validationCases)").filter(filter)) {
    app.io.validationCase.value = name;
    await app.callbacks.runValidation();
    const updates = { "Cylinder, Mach 0.3": 120, "Rocket nozzle": 160 }[name] ?? 60; // pressure waves from the start take longer to leave in slow flow
    for (let i = 0; i < updates; i++) {
      await app.frames(5, 50);
      await app.updateOutputs();
    }
    const last = app.run("errorHistory.samples.at(-1)") ?? {};
    console.log(`  ${name}: ${app.outputs.exactName}, ${app.outputs.exactValues}`);
    check(`${name}, error vs exact`, last.exact, limits[name]);
    check(`${name}, wall leakage`, last.leak, 1e-4);
    if (name !== "Rocket nozzle") check(`${name}, mean enthalpy error`, last.enthalpy, 0.02); // different in the jet
    check(`${name}, residual`, last.residual, name === "Rocket nozzle" ? 0.15 : 0.05); // the edge of the jet is never completely steady
  }
  checkErrors(app);
}

const names = process.argv.length > 2 ? process.argv.slice(2) : Object.keys(tests);
const unknown = names.find((name) => !tests[name]);
if (unknown) throw new Error(`unknown test ${unknown}, available: ${Object.keys(tests).join(", ")}`);

if (names.length === 1) {
  const startTime = performance.now();
  console.log(names[0]);
  await tests[names[0]]();
  console.log(`  ${((performance.now() - startTime) / 1000).toFixed(1)} s`);
} else {
  // each test gets its own process, run a few at the same time
  const queue = [...names];
  await Promise.all(Array.from({ length: 3 }, async () => {
    while (queue.length) {
      const name = queue.shift();
      await new Promise((resolve) => execFile(process.execPath, [fileURLToPath(import.meta.url), name], (error, stdout, stderr) => {
        if (error) failed++;
        console.log(stdout.trimEnd() + (stderr ? `\n${stderr.trimEnd()}` : ""));
        resolve();
      }));
    }
  }));
  console.log(failed ? `${failed} tests failed` : "all tests passed");
}
process.exit(failed ? 1 : 0);
