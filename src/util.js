const uni = new Uniforms();
uni.addUniform("simDomain", "vec2f");
uni.addUniform("resRatio", "vec2f");

uni.addUniform("pan", "vec2f");

uni.addUniform("inflowV", "vec2f");
uni.addUniform("zoom", "f32");
uni.addUniform("maxdt", "f32");

uni.addUniform("inPressure", "f32");
uni.addUniform("inRho", "f32");
uni.addUniform("K_p", "f32");
uni.addUniform("K_u", "f32");

uni.addUniform("inState", "vec4f");

uni.addUniform("gamma", "f32");
uni.addUniform("gridDisplayMode", "f32");
uni.addUniform("simDisplayMode", "f32");
uni.addUniform("cflFactor", "f32");

uni.addUniform("contourLevels", "f32");
uni.addUniform("muscl", "f32");
uni.addUniform("contourCompression", "f32");
uni.addUniform("visMultiplier", "f32");

uni.addUniform("wallRange", "vec2f"); // cells along the bottom edge of the grid that touch the object
uni.addUniform("gridEdges", "vec2f"); // movement of vertices on the left and right edge, see updateGridBoundaries
uni.addUniform("topIsAxis", "f32");
uni.addUniform("keepSpacing", "f32");
uni.addUniform("growthRatio", "f32"); // height of each cell relative to the one below it

uni.addUniform("axisymmetric", "f32"); // body of revolution around the x axis
uni.addUniform("chamber", "vec2f"); // total pressure and density in the rocket nozzle reservoir

uni.finalize();

const graphUni = new Uniforms("GraphUniforms");
graphUni.addUniform("nPoints", "f32");
graphUni.addUniform("maxF", "f32"); // value at the top edge of the graph
graphUni.addUniform("writeHead", "f32");
graphUni.addUniform("refForce", "f32"); // dynamic pressure * reference area, for normalizing Cl and Cd
graphUni.addUniform("forceScale", "vec2f"); // from the simulated half to the whole object
graphUni.addUniform("flowDirection", "vec2f");
graphUni.finalize();



const Int16Max = 32767;

const storage = {
  // conformal structured grid of MxN cells
  gridPoints0: null,      // rg32float (M+1)x(N+1)  xy points in clip space
  gridPoints1: null,      //                        same as above, used for ping-ponging during iterative Poisson solve
  // for bodies of revolution, areas become volumes and face lengths become areas (per radian around the axis)
  gridArea: null,         // rg32float (M)x(N)      cell areas, 2nd component is only for bodies of revolution: area before revolving
  faceNormals: null,      // rgba32float (M+1)x(N+1) normal vectors of the left and bottom faces of each cell, scaled by face length

  // connections and boundary conditions at the edges of the grid, see buildGhostCells
  ghostCells: null,       // 4*u32 per ghost cell

  // 4*f32 (M+4)x(N+4) rho, rho*u, rho*v, rho*E, with 2 ghost cells on every side
  state: null,            // Qn
  stateK: null,           // intermediate RK stages

  // fluxes at left and bottom faces, multiplied by face length, 4*f32 (M+4)x(N+4)
  fluxX: null,
  fluxY: null,

  // CFL
  maxWaveSpeed: null, // 1*u32 for dt

  // visualization
  vis: null, // (M+4)x(N+4)

  // force calculation and graphing
  forceValues: null,
  forceVector: null,
  ringBuffer: null,

  // error measurements
  validationRows: null, // 4*f32 (N)
  validationMetrics: null, // 9*f32
}

let deltaTime = lastFrameTime = fps = jsTime = renderTime = postprocessingTime = gridTime = targetFrameTime = computeTime = forceTime = graphTime = 0;
let poissonTime = 0;
let maxdt = 1e-4;
let paused = false;
let stepsPerFrame = 70;
let autoStepsPerFrame = true;
let totalSteps = 0; // since the last restart
let cflFactor = 1.5;
const dtUpdateInterval = 10; // steps

// angle of attack is ignored when only half of the domain is simulated
function updateFlowDirection() {
  const angle = isHalfPlane ? 0 : AoA * Math.PI / 180;
  xyAoA = [Math.cos(angle), Math.sin(angle)];
  document.getElementById("AoA-container").style.display = isHalfPlane ? "none" : "";
}

// total pressure and density of the rocket nozzle reservoir
function chamberState() {
  const pressure = inPressure * (1 + (chamberPressure - 1) * chamberLevel);
  return { pressure, density: pressure / (chamberTemperature * inPressure / inRho) };
}

// for normalizing forces: dynamic pressure * reference area, or chamber pressure * throat area for a rocket nozzle
function referenceForce() {
  const pressure = currentObject.isNozzle ? chamberState().pressure : 0.5 * inRho * actualInflowVel ** 2;
  return pressure * currentObject.refArea;
}

// will be set in main.js after pipelines are created
let prepareState = () => {};

let inflowMach = 3.8;
let actualInflowVel = 0;
let velRampUpStrength = 128;
let AoA = 0;
let xyAoA = [1, 0];
let isHalfPlane = false; // bodies of revolution and nozzles, the flow has to be symmetric about the x axis
let chamberPressure = 100; // relative to the inflow
let chamberTemperature = 10;
let chamberLevel = 0; // from inflow pressure to chamber pressure, ramps up to 1
let gamma = 1.4;
let inPressure = 1.0 / gamma;
let inRho = 1.0;
let K_p = 0;//.25;
let K_u = 0.75;

let graphPoints = 256;
graphUni.values.nPoints.set([graphPoints]);
graphUni.values.maxF.set([2]);

const simDisplayModes = Object.freeze({
  schlieren: 0,
  vorticity: 1,
  density: 2,
  temperature: 3,
  pressure: 4,
  mach: 5,
  "mach/m_inf": 6,
  velocity: 7,
  entropy: 8,
  // pressureLoss: 9,
});

const solvers = Object.freeze({
  "SLAU2": 0,
  "SLAU": 1,
  "AUSM+-up": 2,
});

// will be set in main.js after pipelines are created
let updateSolver = (solver) => {};

let displayMode = simDisplayModes.schlieren;
uni.values.simDisplayMode.set([displayMode]);

const canvas = document.getElementById("canvas");
const colorbar = document.getElementById("colorbar");
let pixelRatio = window.devicePixelRatio || 1;

const gui = new GUI("AUSM-family compressible inviscid fluid sim", canvas);

gui.addMultiColGroup("perf", "Performance", "", 2);
gui.addStringOutput("res", "Res", "", "perf");

gui.addNumericOutput("fps", "FPS", "", 1, "perf");
gui.addNumericOutput("frameTime", "Frame", "ms", 2, "perf");
gui.addNumericOutput("jsTime", "JS", "ms", 2, "perf");
gui.addNumericOutput("stepsPerFrame", "dt/frame", "", 0, "perf");

gui.addNumericOutput("computeTime", "Compute", "ms", 2, "perf");
gui.addNumericOutput("postTime", "Post", "us", 2, "perf");
gui.addNumericOutput("renderTime", "Render", "ms", 2, "perf");
gui.addNumericOutput("forceTime", "Force calc", "us", 2, "perf");
gui.addNumericOutput("graphTime", "Draw graph", "us", 2, "perf");

gui.addGroup("grid", "Grid");
gui.addNDimensionalOutput(["gridResX", "gridResY"], "Grid res", "", ", ", 0, "grid");
gui.addNDimensionalOutput(["domainX", "domainY"], "Domain size / object length", "", " x ", 1, "grid");
gui.addNumericOutput("poissonIterations", "Poisson iterations", "", 0, "grid");
gui.addNumericOutput("gridTime", "Grid gen time", "ms", 2, "grid");

gui.addGroup("sim", "Simulation");
gui.addNumericOutput("dt", "dt", "*10^-6", 3, "sim");
gui.addDropdown("solver", "Flux solver", ["SLAU2", "SLAU", "AUSM+-up"], "sim", {
  "SLAU2": [],
  "SLAU": [],
  "AUSM+-up": ["K_p", "K_u"],
}, (value) => updateSolver(value));
gui.addDropdown("simDisplayMode", "Visualization mode",
  ["schlieren", "density", "temperature", "pressure", "mach", "mach/m_inf", "velocity", "vorticity", "entropy"],
  "sim", null, (value) => uni.values.simDisplayMode.set([displayMode = simDisplayModes[value]])
);
gui.addNumericInput("cflFactor", true, "CFL factor", { min: 0.1, max: 3, step: 0.1, val: cflFactor, float: 1 }, "sim",
  (value) => uni.values.cflFactor.set([cflFactor = value])
);
gui.addNumericInput("maxdt", true, "Max dt (exp10)", { min: -6, max: 0, step: 0.1, val: Math.log10(maxdt), float: 1 }, "sim",
  (value) => uni.values.maxdt.set([maxdt = 10 ** value])
);
gui.addCheckbox("autoSimSpeed", "Auto sim speed", true, "sim", (value) => {
  document.getElementById("dtPerFrame-container").style.display = value ? "none" : "";
  autoStepsPerFrame = value;
  if (!value) stepsPerFrame = gui.io.dtPerFrame.value;
});
gui.addNumericInput("dtPerFrame", true, "dt/frame", { min: 1, max: 100, step: 1, val: stepsPerFrame, float: 0 }, "sim", (value) => stepsPerFrame = value);
document.getElementById("dtPerFrame-container").style.display = "none";

gui.addNumericOutput("mach", "Mach number", "", 2, "sim");
gui.addNumericInput("inflowVel", true, "Inflow Mach", { min: 0, max: 20, step: 0.01, val: inflowMach, float: 2 }, "sim", (value) => inflowMach = value);
gui.addNumericInput("rampFactor", true, "V smoothing", { min: 0, max: 10, step: 0.1, val: 7, float: 1 }, "sim", (value) => velRampUpStrength = Math.pow(2, value),
  "How fast the velocity changes when ramping up or down");
gui.addNumericInput("AoA", true, "Angle of attack", { min: -180, max: 180, step: 1, val: 0, float: 0 }, "sim", (value) => {
  AoA = value;
  updateFlowDirection();
});
gui.addNumericInput("inPressure", true, "Inflow pressure", { min: 0.01, max: 2, step: 0.01, val: inPressure, float: 3 }, "sim", (value) => uni.values.inPressure.set([inPressure = value]));
gui.addNumericInput("inRho", true, "Inflow density", { min: 0.01, max: 2, step: 0.01, val: inRho, float: 3 }, "sim", (value) => uni.values.inRho.set([inRho = value]));
gui.addGroup("nozzle-container", "", "", "sim"); // only visible for the rocket nozzle
gui.addNumericInput("chamberPressure", true, "Chamber pressure", { min: 2, max: 500, step: 1, val: chamberPressure, float: 0 }, "nozzle-container", (value) => chamberPressure = value,
  "Total pressure in the reservoir / inflow pressure");
gui.addNumericInput("chamberTemperature", true, "Chamber temp", { min: 1, max: 15, step: 0.1, val: chamberTemperature, float: 1 }, "nozzle-container", (value) => chamberTemperature = value,
  "Total temperature in the reservoir / inflow temperature");
gui.addStringOutput("nozzleExit", "Ideal exit Mach, p/p∞", "", "nozzle-container");
gui.addStringOutput("nozzleThrust", "Thrust coefficient / ideal", "", "nozzle-container");
gui.addNumericInput("K_p", true, "K_p", { min: 0, max: 1, step: 0.01, val: K_p, float: 2 }, "sim", (value) => uni.values.K_p.set([value]));
gui.addNumericInput("K_u", true, "K_u", { min: 0, max: 1, step: 0.01, val: K_u, float: 2 }, "sim", (value) => uni.values.K_u.set([value]));
gui.addCheckbox("muscl", "MUSCL reconstruction", true, "sim", (value) => uni.values.muscl.set([value ? 1 : 0]));

gui.addButton("toggleSim", "Play / Pause", false, "sim", () => paused = !paused);
gui.addButton("restart", "Restart", false, "sim", () => prepareState());

gui.addGroup("rendering", "Rendering");
gui.addNumericInput("contourLevels", true, "Contour levels", { min: 0, max: 10, step: 1, val: 0, float: 0 }, "rendering", (value) => uni.values.contourLevels.set([value]));
gui.addNumericInput("visMultiplier", true, "Contrast", { min: 0.1, max: 10, step: 0.1, val: 1, float: 1 }, "rendering", (value) => uni.values.visMultiplier.set([value]));

gui.addGroup("graphs", "Graphs");
const lineGraphCtx = gui.addCanvas("graphCanvas", "Aero force, C<sub><i>l</i></sub>, C<sub><i>d</i></sub>", {
  "F<sub><i>total</i></sub>": "white",
  "C<sub><i>l</i></sub>": "green",
  "C<sub><i>d</i></sub>": "red",
  "C<sub><i>l</i></sub>/C<sub><i>d</i></sub>": "blue"
}, 2, 2, "webgpu", "graphs");

// handle resizing
window.onresize = window.onload = () => {
  pixelRatio = window.devicePixelRatio || 1;
  // canvas.style.zoom = 1 / pixelRatio;
  canvas.width = window.innerWidth * pixelRatio;
  canvas.height = window.innerHeight * pixelRatio;
  // uni.values.resolution.set([canvas.width, canvas.height]);
  const invMinRes = 1 / Math.min(canvas.width, canvas.height);
  uni.values.resRatio.set([canvas.width * invMinRes, canvas.height * invMinRes]);
  gui.io.res([canvas.width, canvas.height]);
};

// handle panning and zooming
let isPanning = false;
let lastMousePos = [0, 0];
let currentZoom = 1.0;
canvas.onmousedown = (e) => {
  isPanning = true;
}
canvas.onmouseup = canvas.onmouseleave = () => {
  isPanning = false;
}
canvas.onmousemove = (e) => {
  if (isPanning) {
    let size = Math.min(canvas.width, canvas.height);
    uni.values.pan[0] += e.movementX / size * 2 * pixelRatio;
    uni.values.pan[1] -= e.movementY / size * 2 * pixelRatio;
  }
}
canvas.onwheel = (e) => {
  const zoomAmount = 1.1;
  // same space as pan: clip space scaled by the aspect ratio correction
  const mousePos = [
    (e.clientX / window.innerWidth * 2 - 1) * uni.values.resRatio[0],
    (1 - e.clientY / window.innerHeight * 2) * uni.values.resRatio[1]
  ]
  const worldMousePos = [
    (mousePos[0] - uni.values.pan[0]) / currentZoom,
    (mousePos[1] - uni.values.pan[1]) / currentZoom
  ];
  if (e.deltaY < 0) {
    currentZoom *= zoomAmount;
    uni.values.zoom[0] = currentZoom;
  } else {
    currentZoom /= zoomAmount;
    uni.values.zoom[0] = currentZoom;
  }
  const panOffset = [
    mousePos[0] - worldMousePos[0] * currentZoom,
    mousePos[1] - worldMousePos[1] * currentZoom
  ];
  uni.values.pan[0] = panOffset[0];
  uni.values.pan[1] = panOffset[1];
}