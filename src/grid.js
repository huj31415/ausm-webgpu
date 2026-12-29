// will be set in main.js
let prepareGrid = () => {};

let poissonIterations = 0;
let maxPoissonIterations = 1e4;

// Grid layout: x (xi) runs along the object, y (eta) from the object to the outer boundary
// Both layouts are the same block of cells, only the connections between its edges differ
//
// O-grid: wraps around the object, left and right edges are connected
//   top:    outer boundary
//   bottom: object
//
// C-grid: wraps around the leading edge, starts and ends at the downstream boundary
//   top:    outer boundary
//   bottom: | wake cut | object (upper surface -> leading edge -> lower surface) | wake cut |
//           the two wake cuts are the upper and lower side of the seam between the trailing edge and the downstream boundary
//   left and right: downstream boundary
const ghostCells = 2; // on every side, needed for 2nd order muscl
let gridResolution = [512, 384]; // including ghost cells, use multiples of the workgroup size
let simulationDomain, totalCellCount, gridVertexCount, wakeCells, gridVtxData, gridDisplayProperties, numVertices;
let gridDisplayMode = "full";

// everything on the GPU has to be recreated afterwards, see updateGrid
function setGridResolution(resolution) {
  gridResolution = resolution;
  simulationDomain = gridResolution.map((n) => n - 2 * ghostCells); // interior cells
  totalCellCount = gridResolution;
  gridVertexCount = simulationDomain.map((n) => n + 1); // seams have a vertex on both sides
  wakeCells = 2 * Math.round(simulationDomain[0] * 0.095); // C-grid cells along each side of the wake cut
  gridVtxData = new Float32Array(gridVertexCount[0] * gridVertexCount[1] * 2);
  gridDisplayProperties = {
    full: [0, gridVertexCount[0] * 2 * simulationDomain[1]],
    mesh: [1, (simulationDomain[0] * 2 + 1) * simulationDomain[1]],
    vertices: [2, gridVertexCount[0] * gridVertexCount[1]],
  };
  setGridDisplayMode(gridDisplayMode);
  uni.values.simDomain.set(simulationDomain);
  gui.io.gridResX(simulationDomain[0]);
  gui.io.gridResY(simulationDomain[1]);
}
function setGridDisplayMode(mode) {
  gridDisplayMode = mode;
  const [modeIndex, vertexCount] = gridDisplayProperties[mode];
  numVertices = vertexCount;
  uni.values.gridDisplayMode.set([modeIndex]);
}
setGridResolution(gridResolution);
gui.addDropdown("gridDisplayMode", "Grid display mode", ["full", "mesh", "vertices"], "grid", null, setGridDisplayMode);

const vtxIdx = (x, y) => (y * gridVertexCount[0] + x) * 2;

function generateNACA4Boundary(t, naca4, size=1.0, xOffset=0, pointDistExponent = 7/5) {
  t *= 2;
  size *= 2;
  const thickness = naca4 % 100 / 100;
  const m = Math.floor(naca4 / 1000) / 100; // maximum camber
  const p = Math.floor(naca4 / 100) % 10 / 10; // location of maximum camber
  const thicknessFunction = (t) => 5 * thickness * (0.2969 * Math.sqrt(t) - 0.126 * t - 0.3516 * t**2 + 0.2843 * t**3 - 0.1036 * t**4);
  const camberFunction = (t) => t < p ? (m / p**2) * (2*p*t - t**2) : (m / (1-p)**2) * ((1 - 2*p) + 2*p*t - t**2);
  const camberDerivativeFunction = (t) => (t < p ? (m / p**2) : (m / (1-p)**2)) * (2*p - 2*t);
  const symmetricAirfoil = (t) => [thicknessFunction(t) * -Math.sin(Math.atan(camberDerivativeFunction(t))), thicknessFunction(t) / Math.sqrt(1 + camberDerivativeFunction(t)**2)];
  const airfoilUpper = (t) => [(t - 0.5 + symmetricAirfoil(t)[0]) * size + xOffset, (camberFunction(t) + symmetricAirfoil(t)[1]) * size];
  const airfoilLower = (t) => [(t - 0.5 - symmetricAirfoil(t)[0]) * size + xOffset, (camberFunction(t) - symmetricAirfoil(t)[1]) * size];
  // return points in counterclockwise order starting from trailing edge
  return (t <= 1) ? airfoilUpper((1 - t) ** pointDistExponent) : airfoilLower((t - 1) ** pointDistExponent);
}
function generateSearsHaackBoundary(t, V = 0.2, L = 10, xOffset = -0.7) {
  t *= 2;
  const r = (x) => 8 / Math.PI * Math.sqrt(2 * V / (3 * L)) * (x * (1 - x))**(3/4);
  if (t < 1) {
    return [L * (-t) + xOffset, r(t)];
  }
  t -= 1;
  return [L * (t-1) + xOffset, -r(t)];
}

/**
 * Generates a haack nosecone projectile boundary
 * @param {Number} t parameter coordinate, [0,1)
 * @param {Number} F Nosecone fineness ratio
 * @param {Number} R Max radius
 * @param {Number} L Body length (fraction of nosecone length)
 * @param {Number} Rb Boat tail radius fraction
 * @param {Number} Lb Boat tail length fraction
 * @param {Number} C Haack cone parameter
 * @param {Number} xOffset X offset from origin relative to nosecone base, negative -> upstream
 * @returns [x, y] at t, starts at middle trailing edge, CCW around object, ends at middle trailing edge
 */
function generateHaackProjectileBoundary(t, F = 6, R = 0.03, L = 0.5, Rb = 0.5, Lb = 0.2, C = 0, xOffset = -0.7) {
  t *= 2;
  const r = (T) => R * Math.sqrt((T - Math.sin(2 * T) * 0.5 + C / 3 * (Math.sin(T) ** 3)) / Math.PI);
  // approximate as triangle hypot
  const coneLength = R * Math.hypot(1, 2 * F);
  const FR = F * R;
  const bodyLength = FR * L * (1 - Lb);
  const boatTailXLength = L * FR * Lb;
  const boatTailLength = Math.hypot(boatTailXLength, (1 - Rb) * R);
  const boatTailSlope = -(1 - Rb) * R / (boatTailXLength);
  const tailLength = R * Rb;
  // uniformly distribute points along surface
  const totalLengthInv = 1 / (coneLength + bodyLength + boatTailLength + tailLength);
  const tailFrac = tailLength * totalLengthInv;
  const boatTailFrac = boatTailLength * totalLengthInv + tailFrac;
  const bodyFrac = bodyLength * totalLengthInv + boatTailFrac;
  if (t < 1) {
    if (t < tailFrac) {
      t /= tailFrac;
      return [FR * L + xOffset, R * Rb * t];
    } else if (t < boatTailFrac) {
      t = (t - tailFrac) / (boatTailFrac - tailFrac);
      const x = FR * L - boatTailXLength * t;
      return [x + xOffset, R + boatTailSlope * (x - bodyLength)];
    } else if (t < bodyFrac) {
      t = (t - boatTailFrac) / (bodyFrac - boatTailFrac);
      return [bodyLength * (1 - t) + xOffset, R];
    }
    t = (t - bodyFrac) / (1 - bodyFrac);
    const T = Math.acos(2 * t - 1);
    return [2 * F * R * (-t) + xOffset, r(T)];
  }
  t -= 1;
  if (t < 1 - bodyFrac) {
    t = t / (1 - bodyFrac);
    const T = Math.acos(1 - 2 * t);
    return [2 * F * R * (t - 1) + xOffset, -r(T)];
  } else if (t < 1 - boatTailFrac) {
    t = (t - (1 - bodyFrac)) / ((1 - boatTailFrac) - (1 - bodyFrac));
    return [bodyLength * t + xOffset, -R];
  } else if (t < 1 - tailFrac) {
    t = (t - (1 - boatTailFrac)) / ((1 - tailFrac) - (1 - boatTailFrac));
    const x = FR * L - boatTailXLength * (1 - t);
    return [x + xOffset, -R - boatTailSlope * (x - bodyLength)];
  }
  t = (t - (1 - tailFrac)) / tailFrac;
  return [FR * L + xOffset, -R * Rb * (1 - t)];
}

function generatePolygonBoundary(t, R = 0.2, N = 4, F = 0.1, a = 0, xOffset = -0.7) {
  t *= 2 * Math.PI;

  const b = 2 * Math.PI / N;
  const r = R / Math.cos(((t + a + b) % b) - Math.PI / N);
  const x = r * Math.cos(t) + xOffset;
  const y = r * F * Math.sin(t);
  return [x, y];
}
function generateRectangularOuterBoundary(t, [halfWidth, halfHeight]) {
  t = (t + 0.125) % 1; // rotate to align with object boundary
  if (t < 0.25) {
    t *= 4;
    return [halfWidth, (t*2-1) * halfHeight];
  } else if (t < 0.5) {
    t = (t - 0.25) * 4;
    return [((1 - t)*2-1) * halfWidth, halfHeight];
  } else if (t < 0.75) {
    t = (t - 0.5) * 4;
    return [-halfWidth, ((1 - t)*2-1) * halfHeight];
  } else {
    t = (t - 0.75) * 4;
    return [(t*2-1) * halfWidth, -halfHeight];
  }
}

/**
 * Distances from 0 to length in n steps, where the first step has the given size and the rest grow geometrically
 * @returns {number[]} n + 1 distances
 */
function geometricSpacing(firstStep, length, n) {
  const total = (ratio) => Math.abs(ratio - 1) < 1e-9 ? n : (ratio ** n - 1) / (ratio - 1);
  let [low, high] = [0.5, 2];
  for (let i = 0; i < 60; i++) {
    const mid = (low + high) / 2;
    if (firstStep * total(mid) < length) low = mid;
    else high = mid;
  }
  const distances = [0];
  for (let i = 0; i < n; i++) distances.push(distances[i] + firstStep * low ** i);
  return distances.map((d) => d * length / distances[n]);
}

// Ratio between the heights of neighboring cells going outwards
// Keeps cells next to the object about as small as in the default domain when it gets larger, 1 (no clustering) for the default size
function outwardGrowthRatio([halfWidth, halfHeight]) {
  const relativeSize = Math.sqrt(halfWidth / 1.5 * halfHeight);
  if (relativeSize <= 1) return 1;
  const heights = geometricSpacing(1 / simulationDomain[1], relativeSize, simulationDomain[1]);
  return (heights[2] - heights[1]) / heights[1];
}

/**
 * Inner and outer boundary of a C-grid. The seam leaves the trailing edge along the bisector of the upper and lower surfaces,
 * then levels out towards the downstream boundary.
 * @param {[number, number][]} object Closed outline, starts and ends at the trailing edge
 * @param {number} cut Number of cells along the seam
 */
function generateCGridBoundaries(object, cut, [halfWidth, halfHeight]) {
  const n = object.length - 1;
  const [xTE, yTE] = object[0];
  const direction = ([x, y]) => [x - xTE, y - yTE].map((d) => d / (Math.hypot(x - xTE, y - yTE) || 1));
  const [upper, lower] = [direction(object[1]), direction(object[n - 1])];
  const bisector = [-(upper[0] + lower[0]), -(upper[1] + lower[1])];
  // blunt trailing edges don't have a well defined bisector, use a horizontal seam
  const slope = bisector[0] > 0.5 ? Math.max(-0.5, Math.min(0.5, bisector[1] / bisector[0])) : 0;
  const levelOutLength = 0.2 * (Math.max(...object.map(([x]) => x)) - Math.min(...object.map(([x]) => x)));
  const seamY = (d) => yTE + slope * levelOutLength * (1 - Math.exp(-d / levelOutLength));

  // cells grow with distance from the trailing edge, both along the seam and the outer boundary so that grid lines cross the seam straight
  const wakeLength = halfWidth - xTE;
  const surfaceStep = 0.5 * (Math.hypot(object[1][0] - xTE, object[1][1] - yTE) + Math.hypot(object[n - 1][0] - xTE, object[n - 1][1] - yTE));
  const seam = geometricSpacing(surfaceStep, wakeLength, cut).map((d) => [xTE + d, seamY(d)]);
  const quarterArc = geometricSpacing(surfaceStep / halfHeight, Math.PI / 2, n / 2);
  const frontArc = Array.from({ length: n + 1 }, (_, i) => {
    const angle = Math.PI / 2 + (i <= n / 2 ? quarterArc[i] : Math.PI - quarterArc[n - i]);
    return [xTE + (xTE + halfWidth) * Math.cos(angle), halfHeight * Math.sin(angle)];
  });

  return {
    inner: [...seam.toReversed(), ...object.slice(1, -1), ...seam],
    outer: [...seam.toReversed().map(([x]) => [x, halfHeight]), ...frontArc.slice(1, -1), ...seam.map(([x]) => [x, -halfHeight])],
  };
}

const airfoilSize = 0.3; // half chord
const objectXOffset = -0.7;
let outerBoundarySize = [1.5, 1]; // half width, half height
let naca4Digits = 4412;
let airfoilDat = whitcombIntegral;

// closed outlines with n + 1 points, the last point is the same as the first
const closeOutline = (points) => [...points, points[0]];
const sampleOutline = (pointFunction, n) => closeOutline(Array.from({ length: n }, (_, i) => pointFunction(i / n)));
const objectOutlines = {
  "polygon": (n) => sampleOutline((t) => generatePolygonBoundary(t, 0.1, 4, 0.1, 0, objectXOffset), n),
  "circle": (n) => sampleOutline((t) => generatePolygonBoundary(t, 0.1, 400, 1, 0, objectXOffset), n),
  "naca-4": (n) => sampleOutline((t) => generateNACA4Boundary(t, naca4Digits, airfoilSize, objectXOffset), n),
  "airfoil-dat": (n) => closeOutline(sampleAirfoil(airfoilDat, n, airfoilSize, objectXOffset)),
  "sears-haack": (n) => sampleOutline((t) => generateSearsHaackBoundary(t, 0.0002, 0.4, objectXOffset), n),
  "haack-projectile": (n) => sampleOutline((t) => generateHaackProjectileBoundary(t), n),
};

/**
 * List of all ghost cells and where they get their state from, see ghostCellShaderCode for the format.
 * This is the only place that knows how the edges of the grid are connected. To add another layout, change which interior cell
 * each ghost cell is paired with: any cell can be the donor, including ones along a different edge or in the opposite direction.
 * @param {number} cut Number of cells along the C-grid seam, 0 for O-grid
 */
const ghostTypes = Object.freeze({ connected: 0, wall: 1, farfield: 2 });
function buildGhostCells(cut) {
  const [M, N] = simulationDomain;
  const cellIndex = ([x, y]) => (x + ghostCells) + (y + ghostCells) * totalCellCount[0];
  const entries = [];
  const add = (ghost, donor, type, { face = [0, 0], isEta = 0, flipNormal = 0, layer = 0 } = {}) =>
    entries.push(cellIndex(ghost), cellIndex(donor), face[0] | face[1] << 16, type | isEta << 2 | flipNormal << 3 | layer << 4);

  for (let layer = 0; layer < ghostCells; layer++) {
    // left and right
    for (let y = 0; y < N; y++) {
      if (cut) {
        add([-1 - layer, y], [0, y], ghostTypes.farfield, { face: [0, y], flipNormal: 1, layer });
        add([M + layer, y], [M - 1, y], ghostTypes.farfield, { face: [M, y], layer });
      } else {
        add([-1 - layer, y], [M - 1 - layer, y], ghostTypes.connected);
        add([M + layer, y], [layer, y], ghostTypes.connected);
      }
    }
    // bottom and top
    for (let x = 0; x < M; x++) {
      if (x >= cut && x < M - cut) add([x, -1 - layer], [x, layer], ghostTypes.wall, { face: [x, 0], isEta: 1 });
      else add([x, -1 - layer], [M - 1 - x, layer], ghostTypes.connected);
      add([x, N + layer], [x, N - 1], ghostTypes.farfield, { face: [x, N], isEta: 1, layer });
    }
  }
  // corners aren't used by the solver, only for interpolating the visualization
  for (let i = 0; i < ghostCells; i++) {
    for (let j = 0; j < ghostCells; j++) {
      for (const [ghostY, donorY] of [[-1 - j, 0], [N + j, N - 1]]) {
        add([-1 - i, ghostY], [cut ? 0 : M - 1 - i, donorY], ghostTypes.connected);
        add([M + i, ghostY], [cut ? M - 1 : i, donorY], ghostTypes.connected);
      }
    }
  }
  return new Uint32Array(entries);
}

let ghostCellData;
let currentObject; // shape that the current grid was made for

function updateGridBoundaries(objectType = "polygon", gridType = "O-grid") {
  const cut = gridType === "C-grid" ? wakeCells : 0;
  const object = objectOutlines[objectType](simulationDomain[0] - 2 * cut);
  const { inner, outer } = cut
    ? generateCGridBoundaries(object, cut, outerBoundarySize)
    : { inner: object, outer: sampleOutline((t) => generateRectangularOuterBoundary(t, outerBoundarySize), simulationDomain[0]) };

  for (let x = 0; x < gridVertexCount[0]; x++) {
    gridVtxData.set(inner[x], vtxIdx(x, 0));
    gridVtxData.set(outer[x], vtxIdx(x, gridVertexCount[1] - 1));
  }
  ghostCellData = buildGhostCells(cut);
  uni.values.isCGrid.set([cut ? 1 : 0]);
  uni.values.growthRatio.set([outwardGrowthRatio(outerBoundarySize)]);
  uni.values.wallRange.set([cut, simulationDomain[0] - cut]);

  const size = (axis) => Math.max(...object.map((p) => p[axis])) - Math.min(...object.map((p) => p[axis]));
  currentObject = { type: objectType, length: size(0), height: size(1) };
  graphUni.values.refLength.set([currentObject.length]);
  gui.io.domainX(outerBoundarySize[0] * 2 / currentObject.length);
  gui.io.domainY(outerBoundarySize[1] * 2 / currentObject.length);
}
updateGridBoundaries();


gui.addDropdown("gridType", "Grid type", ["O-grid", "C-grid"], "grid", null, () => {}); // applied when updating the grid
gui.addDropdown("objectType", "Object type", ["polygon", "circle", "naca-4", "airfoil-dat", "sears-haack", "haack-projectile"], "grid", {
  "polygon": [],
  "circle": [],
  "naca-4": ["naca4"],
  "airfoil-dat": ["airfoilDatFile"],
  "sears-haack": [],
  "haack-projectile": [],
});
gui.addFileInput("airfoilDatFile", "Airfoil .dat file", "grid", (file) => {
  const reader = new FileReader();
  reader.onload = (event) => {
    airfoilDat = event.target.result;
  }
  reader.readAsText(file);
});
gui.addNumericInput("naca4", false, "NACA 4-digit", { min: 1, max: 9999, step: 1, val: naca4Digits, float: 0 }, "grid", (value) => naca4Digits = value);

// all of these are applied when updating the grid
const cellLimits = { min: 124, max: 2044, step: 16, float: 0 }; // multiples of the workgroup size after adding ghost cells
gui.addNumericInput("cellsX", false, "Cells around object", { ...cellLimits, val: simulationDomain[0] }, "grid", () => {});
gui.addNumericInput("cellsY", false, "Cells outward", { ...cellLimits, val: simulationDomain[1] }, "grid", () => {});
gui.addNumericInput("domainWidth", false, "Domain width", { min: 2.5, max: 100, step: 0.5, val: outerBoundarySize[0] * 2, float: 1 }, "grid", () => {},
  "Same units as the default view, which is 2 high");
gui.addNumericInput("domainHeight", false, "Domain height", { min: 0.5, max: 100, step: 0.5, val: outerBoundarySize[1] * 2, float: 1 }, "grid", () => {},
  "Same units as the default view, which is 2 high");

// read a number from the UI, move it to the closest allowed value
function readGridInput(id, { min, max, step }, fallback) {
  const value = parseFloat(gui.io[id].value);
  const steps = step ? Math.round((value - min) / step) * step + min : value;
  return gui.io[id].value = Number.isFinite(value) ? Math.max(min, Math.min(max, steps)) : fallback;
}

// apply the grid settings from the UI, updates run one after another since changing the resolution takes a few frames
let gridUpdates; // will be set in main.js, resolves after the simulation has started
function updateGrid() {
  return gridUpdates = gridUpdates.then(async () => {
    const cells = ["cellsX", "cellsY"].map((id, i) => readGridInput(id, cellLimits, simulationDomain[i]));
    outerBoundarySize = [
      readGridInput("domainWidth", { min: 2.5, max: 100 }, outerBoundarySize[0] * 2) / 2,
      readGridInput("domainHeight", { min: 0.5, max: 100 }, outerBoundarySize[1] * 2) / 2,
    ];
    const resized = cells.some((n, i) => n !== simulationDomain[i]);
    if (resized) {
      await stopSimulation();
      // keep the time per frame about the same
      const [oldM, oldN] = simulationDomain;
      if (autoStepsPerFrame) stepsPerFrame = Math.max(1, Math.round(stepsPerFrame * oldM * oldN / (cells[0] * cells[1])));
      setGridResolution(cells.map((n) => n + 2 * ghostCells));
    }
    updateGridBoundaries(gui.io.objectType.value, gui.io.gridType.value);
    if (resized) await main();
    else prepareGrid();
  });
}
gui.addButton("updateGrid", "Update grid", true, "grid", updateGrid);