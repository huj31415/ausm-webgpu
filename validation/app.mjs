// Runs the actual simulation (all scripts listed in index.html) in Node, using Dawn for WebGPU and a stand-in for the page and GUI
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";
import { create, globals } from "webgpu";

Object.assign(globalThis, globals);
const gpu = create([]); // has to stay referenced, otherwise Dawn is garbage collected while in use
const projectDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/**
 * @param {object} options
 * @param {[number, number]} [options.resolution] Grid size including ghost cells, has to be a multiple of 16
 * @param {string[]} [options.features] Only offer these optional GPU features to the app, default is everything that is supported
 * @param {string} [options.dir] Project folder
 */
export async function loadApp({ resolution = [256, 192], features, dir = projectDir } = {}) {
  const [errors, io, outputs, callbacks] = [[], {}, {}, {}];
  let [frameQueue, intervals] = [new Map(), new Map()];
  let nextId = 1;
  const schedule = (map, callback) => {
    map.set(nextId, callback);
    return nextId++;
  };
  let device;

  const newCanvas = () => {
    let config, texture;
    const canvas = {
      style: {}, width: 640, height: 480, clientWidth: 320,
      getContext: (type) => type === "2d"
        ? new Proxy({ canvas }, { get: (target, key) => target[key] ?? (() => {}), set: () => true }) // ignores all drawing
        : {
          configure: (newConfig) => { config = newConfig; texture = undefined; },
          getCurrentTexture: () => texture ??= device.createTexture({ size: [640, 480], format: config.format, usage: GPUTextureUsage.RENDER_ATTACHMENT }),
        },
    };
    return canvas;
  };

  const newInput = (id, callback = () => {}, properties, getValue) => {
    callbacks[id] = callback;
    io[id] = { ...properties, dispatchEvent: () => callback(getValue(io[id])) };
  };
  const newOutput = (id) => io[id] = (value) => outputs[id] = value;
  class GUI {
    io = io;
    addGroup() {}
    addMultiColGroup() {}
    updateAllVisibility() {}
    addStringOutput(id) { newOutput(id); }
    addNumericOutput(id) { newOutput(id); }
    addNDimensionalOutput(ids) { ids.forEach(newOutput); }
    addNumericInput(id, isRange, label, { val }, group, callback) { newInput(id, callback, { value: val }, (input) => Number(input.value)); }
    addCheckbox(id, label, checked, group, callback) { newInput(id, callback, { checked }, (input) => input.checked); }
    addDropdown(id, label, options, group, toggles, callback) { newInput(id, callback, { value: options[0] }, (input) => input.value); }
    addButton(id, label, fill, group, callback) { newInput(id, callback, {}, () => {}); }
    addFileInput(id, label, group, callback) { newInput(id, callback, {}, () => {}); }
    addCanvas(id, label, legend, cols, aspect, type) { return (io[id] = newCanvas()).getContext(type); }
  }

  const requestAdapter = async () => {
    const adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
    return {
      limits: adapter.limits,
      info: adapter.info,
      features: features ? new Set(features.filter((feature) => adapter.features.has(feature))) : adapter.features,
      requestDevice: async (descriptor) => {
        device = await adapter.requestDevice(descriptor);
        device.addEventListener("uncapturederror", ({ error }) => errors.push(error.message));
        return device;
      },
    };
  };

  const elements = {};
  const context = vm.createContext({
    ...globals, GUI, Event, performance, setTimeout, clearTimeout,
    console: { ...console, log() {} },
    window: { innerWidth: 640, innerHeight: 480, devicePixelRatio: 1, addEventListener() {} },
    document: { getElementById: (id) => elements[id] ??= newCanvas() },
    navigator: { gpu: { getPreferredCanvasFormat: () => "bgra8unorm", requestAdapter } },
    alert: (message) => errors.push(message),
    requestAnimationFrame: (callback) => schedule(frameQueue, callback),
    cancelAnimationFrame: (id) => frameQueue.delete(id),
    setInterval: (callback) => schedule(intervals, callback),
    clearInterval: (id) => intervals.delete(id),
    FileReader: class {},
  });
  const run = (code) => vm.runInContext(code, context);

  const scripts = [
    ...["gpuTiming.js", "uniforms.js", "asyncBufferRead.js"].map((name) => path.join(dir, "../shared", name)),
    ...[...fs.readFileSync(path.join(dir, "index.html"), "utf8").matchAll(/src="\.\/(src\/[^"]+)"/g)].map(([, name]) => path.join(dir, name)),
  ];
  for (const file of scripts) {
    let code = fs.readFileSync(file, "utf8");
    if (file === path.join(dir, "src/grid.js")) {
      const newCode = code.replace(/gridResolution = \[.*?\]/, `gridResolution = [${resolution}]`);
      if (!newCode.includes(`gridResolution = [${resolution}]`)) throw new Error("couldn't set the grid resolution");
      code = newCode;
    }
    vm.runInContext(code, context, { filename: file });
  }
  for (let i = 0; i < 1000 && !frameQueue.size; i++) await sleep(10);
  if (!frameQueue.size) throw new Error(`the app didn't start ${errors.join("\n")}`);
  run("autoStepsPerFrame = false");

  // read a storage buffer or float texture as Float32Array (4 values per texel), works without COPY_SRC
  const read = async (name) => {
    const resource = run(`storage.${name}`);
    const isTexture = resource.width !== undefined;
    const size = isTexture ? resource.width * resource.height * 16 : resource.size;
    const pipeline = device.createComputePipeline({
      layout: "auto",
      compute: {
        module: device.createShaderModule({
          code: isTexture
            ? `@group(0) @binding(0) var input: texture_2d<f32>;
               @group(0) @binding(1) var<storage, read_write> output: array<vec4f>;
               @compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) id: vec3u) {
                 let size = textureDimensions(input);
                 if (all(id.xy < size)) { output[id.x + id.y * size.x] = textureLoad(input, id.xy, 0); }
               }`
            : `@group(0) @binding(0) var<storage, read_write> input: array<u32>;
               @group(0) @binding(1) var<storage, read_write> output: array<u32>;
               @compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) id: vec3u) {
                 let index = id.x + id.y * 4096;
                 if (index < arrayLength(&input)) { output[index] = input[index]; }
               }`
        }),
      },
    });
    const output = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const staging = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: isTexture ? resource.createView() : { buffer: resource } },
        { binding: 1, resource: { buffer: output } },
      ],
    }));
    if (isTexture) pass.dispatchWorkgroups(Math.ceil(resource.width / 16), Math.ceil(resource.height / 16));
    else pass.dispatchWorkgroups(256, Math.ceil(size / 4 / 4096 / 16));
    pass.end();
    encoder.copyBufferToBuffer(output, 0, staging, 0, size);
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const data = new Float32Array(staging.getMappedRange().slice(0));
    staging.destroy();
    output.destroy();
    return data;
  };

  const idle = () => device.queue.onSubmittedWorkDone();
  const ghostCells = run("ghostCells");
  let M, N, stride;
  const updateSize = () => {
    [M, N] = run("simulationDomain");
    stride = M + 2 * ghostCells;
  };
  updateSize();
  const app = {
    run, read, idle, callbacks, io, outputs, errors,
    get device() { return device; },
    get M() { return M; },
    get N() { return N; },
    cellIndex: (x, y) => 4 * (x + ghostCells + (y + ghostCells) * stride), // in state
    faceIndex: (x, y) => 4 * (x + y * stride), // in fluxX and fluxY
    vertexIndex: (x, y) => 4 * (x + y * (M + 1)), // in grid textures except gridArea

    // draw frames, with a number of time steps each
    async frames(count, steps) {
      run(`stepsPerFrame = ${steps}`);
      for (let i = 0; i < count; i++) {
        const callbacks = frameQueue;
        frameQueue = new Map();
        callbacks.forEach((callback) => callback(performance.now()));
        await idle();
        await sleep(0);
      }
    },

    // press "Update grid" after changing inputs, e.g. { cellsX: 252, domainWidth: 10 }
    async updateGrid(inputs) {
      Object.entries(inputs).forEach(([id, value]) => io[id].value = value);
      await callbacks.updateGrid();
      await idle();
      updateSize();
    },

    // run the functions passed to setInterval, updates the validation outputs
    async updateOutputs() {
      intervals.forEach((callback) => callback());
      await sleep(20);
    },

    /**
     * Fill the grid with a state and calculate its wave speeds
     * @param {(x: number, y: number) => number[]} primitives Returns density, x and y velocity, and pressure
     */
    async setState(primitives) {
      const grid = await read("gridPoints0");
      const state = new Float32Array(run("storage.state.size") / 4);
      for (let y = -ghostCells; y < N + ghostCells; y++) {
        for (let x = -ghostCells; x < M + ghostCells; x++) {
          const cell = [Math.max(0, Math.min(M - 1, x)), Math.max(0, Math.min(N - 1, y))];
          const [rho, u, v, p] = primitives(...app.cellCenter(grid, ...cell));
          state.set([rho, rho * u, rho * v, p / 0.4 + 0.5 * rho * (u * u + v * v)], app.cellIndex(x, y));
        }
      }
      device.queue.writeBuffer(run("storage.state"), 0, state);
      // wave speeds are calculated after stepping, so take a tiny step
      const setMaxdt = (value) => run(`uni.values.maxdt.set([maxdt = ${value}])`);
      const maxdt = run("maxdt");
      setMaxdt(1e-9);
      await app.frames(1, 1);
      setMaxdt(maxdt);
    },

    cellCenter: (grid, x, y) => [0, 1].map((axis) =>
      [[x, y], [x + 1, y], [x, y + 1], [x + 1, y + 1]].reduce((sum, vertex) => sum + grid[app.vertexIndex(...vertex) + axis] / 4, 0)),

    // [density, x velocity, y velocity, pressure] of a cell
    primitives(state, x, y) {
      const [rho, rhoU, rhoV, rhoE] = state.subarray(app.cellIndex(x, y));
      return [rho, rhoU / rho, rhoV / rho, 0.4 * (rhoE - 0.5 * (rhoU ** 2 + rhoV ** 2) / rho)];
    },

    // create a grid, and start with uniform flow at the final velocity to skip the ramp
    async setup({ object = "polygon", gridType = "O-grid", revolve = false, mach = 2, AoA = 0, solver = "SLAU2", cfl = 1 }) {
      run(`updateGridBoundaries("${object}", "${gridType}", ${revolve}); prepareGrid()`);
      callbacks.inflowVel(mach);
      callbacks.AoA(AoA);
      callbacks.solver(solver);
      callbacks.cflFactor(cfl);
      callbacks.maxdt(0); // 10^0
      const speed = mach * Math.sqrt(run("gamma * inPressure / inRho"));
      const velocity = run("[...xyAoA]").map((component) => component * speed);
      const [rho, p] = run("[inRho, inPressure]");
      run(`
        actualInflowVel = ${speed};
        uni.values.inflowV.set([${velocity}]);
        uni.values.inState.set([${[rho, rho * velocity[0], rho * velocity[1], p / 0.4 + 0.5 * rho * speed ** 2]}]);
      `);
      await app.setState(() => [rho, ...velocity, p]);
    },

    // advance by a duration in units of (clip space length) / (time), returns false if the simulation diverged
    async advance(duration, steps = 100) {
      for (let time = 0; time < duration;) {
        const [maxWaveSpeed] = await read("maxWaveSpeed");
        const dt = Math.min(run("maxdt"), run("cflFactor") / maxWaveSpeed);
        if (!(dt > 0)) return false;
        await app.frames(1, steps);
        time += dt * steps;
      }
      return !(await read("state")).some(Number.isNaN);
    },
  };
  await idle();
  return app;
}
