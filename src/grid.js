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
//
// Bodies of revolution only need the half above the axis, which is the first half of a symmetric O-grid or C-grid
//   O-grid: left and right edges are the axis behind and in front of the object
//   C-grid: the wake cut is on the axis, left: downstream boundary, right: axis in front of the object
//
// Rocket nozzle: x runs downstream, y from the wall to the axis
//   top:    axis
//   bottom: | nozzle wall | exit plane, from the lip up to the outer boundary | outer boundary |
//   left:   reservoir, right: downstream boundary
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
    full: [0, (gridVertexCount[0] * 2 + 2) * simulationDomain[1]],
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

/**
 * Distances from 0 to length in n steps, where the steps grow by 10% each until they reach the size that is needed to fill the length evenly
 * @param {number} firstStep Relative to length / n
 * @returns {number[]} n + 1 distances
 */
function clusteredSpacing(firstStep, length, n) {
  let [low, high] = [length / n, length];
  const step = (i, largest) => Math.min(firstStep * length / n * 1.1 ** i, largest);
  for (let i = 0; i < 60; i++) {
    const mid = (low + high) / 2;
    let total = 0;
    for (let j = 0; j < n; j++) total += step(j, mid);
    if (total < length) low = mid;
    else high = mid;
  }
  const distances = [0];
  for (let i = 0; i < n; i++) distances.push(distances[i] + step(i, low));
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

/**
 * Inner wall of a conical rocket nozzle: chamber, converging cone, throat, and diverging cone, connected by circular arcs
 * @param {number} areaRatio Exit area / throat area
 * @param {number} n Number of cells along the wall
 * @returns {{wall: [number, number][], throatRadius: number}} n + 1 points from the chamber to the exit, clustered towards the exit
 */
function generateNozzleWall(areaRatio, axisymmetric, n, xStart) {
  const radiusRatio = (area) => axisymmetric ? Math.sqrt(area) : area;
  const throatRadius = nozzleExitRadius / radiusRatio(areaRatio);
  const chamberRadius = throatRadius * radiusRatio(4);
  const [convergingAngle, divergingAngle] = [Math.PI / 4, Math.PI / 12];
  const [chamberArc, throatArcIn, throatArcOut] = [throatRadius, 1.5 * throatRadius, throatRadius];
  const convergingHeight = chamberRadius - throatRadius - (chamberArc + throatArcIn) * (1 - Math.cos(convergingAngle));
  const divergingHeight = nozzleExitRadius - throatRadius - throatArcOut * (1 - Math.cos(divergingAngle));

  // length and change in direction of each section
  const sections = [
    [nozzleExitRadius, 0],
    [chamberArc * convergingAngle, -convergingAngle],
    [convergingHeight / Math.sin(convergingAngle), 0],
    [throatArcIn * convergingAngle, convergingAngle],
    [throatArcOut * divergingAngle, divergingAngle],
    [divergingHeight / Math.sin(divergingAngle), 0],
  ];
  const totalLength = sections.reduce((sum, [length]) => sum + length, 0);
  const wall = clusteredSpacing(nozzleLipSpacing, totalLength, n).reverse().map((distanceFromExit) => {
    let remaining = totalLength - distanceFromExit;
    let [x, y, angle] = [xStart, chamberRadius, 0];
    for (const [length, turn] of sections) {
      const step = Math.min(remaining, length);
      const stepTurn = turn * step / length;
      const chord = stepTurn ? step * Math.sin(stepTurn / 2) / (stepTurn / 2) : step;
      x += chord * Math.cos(angle + stepTurn / 2);
      y += chord * Math.sin(angle + stepTurn / 2);
      angle += stepTurn;
      remaining -= step;
    }
    return [x, y];
  });
  return { wall, throatRadius };
}

const airfoilSize = 0.3; // half chord
const objectXOffset = -0.7;
let outerBoundarySize = [1.5, 1]; // half width, half height
let naca4Digits = 4412;
let airfoilDat = whitcombIntegral;
const nozzleExitRadius = 0.2;
const nozzleBoundaryAngle = Math.PI / 3; // slope of the outer boundary next to the exit
const nozzleLipSpacing = 0.5; // cell size at the lip compared to the rest of the wall, cells have to be about as long as they are high to get around the corner
let nozzleAreaRatio = 6;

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

// closed outline that is symmetric about the x axis, using the upper surface of an outline with n + 1 points
function symmetricOutline(object) {
  const half = (object.length - 1) / 2;
  const upper = object.slice(0, half + 1).map(([x, y], i) => [x, i % half ? Math.max(0, y) : 0]);
  return [...upper, ...upper.slice(0, -1).reverse().map(([x, y]) => [x, -y])];
}

/**
 * Grid boundaries and connections, see the top of this file for how each one is arranged
 * @typedef {object} GridLayout
 * @property {[number, number][]} inner Vertices along the bottom edge
 * @property {[number, number][]} outer Vertices along the top edge
 * @property {{left: string, right: string, top: string, bottom: (x: number) => string}} edges Type of each edge, see ghostTypes
 * @property {[number, number]} wallRange Cells along the bottom edge that touch the object
 * @property {number} growthRatio Height of each cell relative to the one below it
 * @property {boolean} keepSpacing Keep the spacing of the bottom edge inside the grid
 * @property {object} object Dimensions for normalizing forces, forceScale converts from the simulated half (per radian for bodies of revolution) to the whole object
 */

/** @returns {GridLayout} */
function objectLayout(objectType, gridType, axisymmetric) {
  const M = simulationDomain[0];
  // for bodies of revolution, make a symmetric grid with twice as many cells and only keep the first half
  const scale = axisymmetric ? 2 : 1;
  const cut = gridType === "C-grid" ? wakeCells * scale : 0;
  const cells = M * scale - 2 * cut;
  const outline = objectOutlines[objectType](cells);
  const object = axisymmetric ? symmetricOutline(outline) : outline;
  const { inner, outer } = cut
    ? generateCGridBoundaries(object, cut, outerBoundarySize)
    : { inner: object, outer: sampleOutline((t) => generateRectangularOuterBoundary(t, outerBoundarySize), cells) };

  const size = (axis) => Math.max(...object.map((p) => p[axis])) - Math.min(...object.map((p) => p[axis]));
  const [length, height] = [size(0), size(1)];
  const frontalArea = axisymmetric ? Math.PI * (height / 2) ** 2 : height;
  const wallRange = [cut, axisymmetric ? M : M - cut];
  const side = axisymmetric ? "axis" : "connected";
  return {
    inner: inner.slice(0, M + 1),
    outer: outer.slice(0, M + 1),
    edges: {
      left: cut ? "farfield" : side,
      right: cut && !axisymmetric ? "farfield" : side,
      bottom: (x) => x >= wallRange[0] && x < wallRange[1] ? "wall" : side,
      top: "farfield",
    },
    wallRange,
    growthRatio: outwardGrowthRatio(outerBoundarySize),
    keepSpacing: cut > 0,
    object: { length, frontalArea, refArea: axisymmetric ? frontalArea : length, forceScale: axisymmetric ? [2 * Math.PI, 0] : [1, 1] },
  };
}

/** @returns {GridLayout} */
function nozzleLayout(axisymmetric) {
  const M = simulationDomain[0];
  const halfWidth = outerBoundarySize[0];
  const wallCells = Math.round(M * 0.4);
  const { wall, throatRadius } = generateNozzleWall(nozzleAreaRatio, axisymmetric, wallCells, -halfWidth);
  const [exitX, exitY] = wall.at(-1);
  // high enough for the jet, and low enough for the sloped boundary to end halfway downstream
  const maxHeight = exitY + 0.5 * (halfWidth - exitX) * Math.tan(nozzleBoundaryAngle);
  const halfHeight = Math.min(Math.max(outerBoundarySize[1], 2 * exitY), maxHeight);

  // outside of the nozzle: sloped up from the lip, then along the outer boundary, with a vertex at the corner between them
  // the grid would fold over at the lip if it had to go straight up
  const slopeEnd = [exitX + (halfHeight - exitY) / Math.tan(nozzleBoundaryAngle), halfHeight];
  const slopeLength = (halfHeight - exitY) / Math.sin(nozzleBoundaryAngle);
  const outsideCells = M - wallCells;
  const wallStep = Math.hypot(exitX - wall.at(-2)[0], exitY - wall.at(-2)[1]);
  const spacing = (length) => clusteredSpacing(wallStep * outsideCells / length, length, outsideCells);
  const distances = spacing(slopeLength + halfWidth - slopeEnd[0]);
  const corner = distances.findIndex((d) => d >= slopeLength);
  const lerp = (a, b, t) => a.map((n, axis) => n + (b[axis] - n) * t);
  const outside = distances.map((d, i) => i <= corner
    ? lerp([exitX, exitY], slopeEnd, d / distances[corner])
    : lerp(slopeEnd, [halfWidth, halfHeight], (d - distances[corner]) / (distances.at(-1) - distances[corner])));

  const throatArea = axisymmetric ? Math.PI * throatRadius ** 2 : 2 * throatRadius;
  return {
    inner: [...wall, ...outside.slice(1)],
    // only the initial guess, vertices slide along the axis
    outer: [...wall, ...spacing(halfWidth - exitX).slice(1).map((d) => [exitX + d])].map(([x]) => [x, 0]),
    edges: {
      left: "reservoir",
      right: "farfield",
      bottom: (x) => x < wallCells ? "wall" : "farfield",
      top: "axis",
    },
    wallRange: [0, wallCells],
    growthRatio: Math.exp(-2.3 / simulationDomain[1]) / outwardGrowthRatio(outerBoundarySize), // smaller cells in the jet
    keepSpacing: true,
    object: { length: exitX + halfWidth, refArea: throatArea, forceScale: axisymmetric ? [2 * Math.PI, 0] : [2, 0] },
  };
}

/**
 * List of all ghost cells and where they get their state from, see ghostCellShaderCode for the format.
 * This is the only place that knows how the edges of the grid are connected. To add another layout, change which interior cell
 * each ghost cell is paired with: any cell can be the donor, including ones along a different edge or in the opposite direction.
 * @param {GridLayout["edges"]} edges
 */
const ghostTypes = Object.freeze({ connected: 0, wall: 1, axis: 1, farfield: 2, reservoir: 3 }); // both sides of the axis are mirror images
function buildGhostCells({ left, right, bottom, top }) {
  const [M, N] = simulationDomain;
  const cellIndex = ([x, y]) => (x + ghostCells) + (y + ghostCells) * totalCellCount[0];
  const entries = [];
  const add = (type, ghost, connected, mirrored, { face = [0, 0], isEta = 0, flipNormal = 0, layer = 0 } = {}) => {
    const nearest = ghost.map((n, axis) => Math.max(0, Math.min(simulationDomain[axis] - 1, n)));
    const donor = [connected, mirrored][ghostTypes[type]] ?? nearest;
    entries.push(cellIndex(ghost), cellIndex(donor), face[0] | face[1] << 16, ghostTypes[type] | isEta << 2 | flipNormal << 3 | layer << 4);
  };

  for (let layer = 0; layer < ghostCells; layer++) {
    for (let y = 0; y < N; y++) {
      add(left, [-1 - layer, y], [M - 1 - layer, y], [layer, y], { face: [0, y], flipNormal: 1, layer });
      add(right, [M + layer, y], [layer, y], [M - 1 - layer, y], { face: [M, y], layer });
    }
    for (let x = 0; x < M; x++) {
      add(bottom(x), [x, -1 - layer], [M - 1 - x, layer], [x, layer], { face: [x, 0], isEta: 1, flipNormal: 1, layer });
      add(top, [x, N + layer], null, [x, N - 1 - layer], { face: [x, N], isEta: 1, layer });
    }
  }
  // corners aren't used by the solver, only for interpolating the visualization
  for (let i = 0; i < ghostCells; i++) {
    for (let j = 0; j < ghostCells; j++) {
      for (const [ghostY, donorY] of [[-1 - j, 0], [N + j, N - 1]]) {
        add("connected", [-1 - i, ghostY], [left === "connected" ? M - 1 - i : 0, donorY]);
        add("connected", [M + i, ghostY], [right === "connected" ? i : M - 1, donorY]);
      }
    }
  }
  return new Uint32Array(entries);
}

let ghostCellData;
let currentObject; // shape that the current grid was made for

function updateGridBoundaries(objectType = "polygon", gridType = "O-grid", axisymmetric = false) {
  const isNozzle = objectType === "rocket-nozzle";
  const { inner, outer, edges, wallRange, growthRatio, keepSpacing, object } = isNozzle ? nozzleLayout(axisymmetric) : objectLayout(objectType, gridType, axisymmetric);

  for (let x = 0; x < gridVertexCount[0]; x++) {
    gridVtxData.set(inner[x], vtxIdx(x, 0));
    gridVtxData.set(outer[x], vtxIdx(x, gridVertexCount[1] - 1));
  }
  ghostCellData = buildGhostCells(edges);

  // how vertices on the edges move: 0 = like interior vertices of a connected grid, 1 = along a vertical line, 2 = along the axis
  const edgeMovement = (type) => ({ connected: 0, farfield: 1, reservoir: 1, axis: 2 })[type];
  uni.values.gridEdges.set([edgeMovement(edges.left), edgeMovement(edges.right)]);
  uni.values.topIsAxis.set([edges.top === "axis" ? 1 : 0]);
  uni.values.keepSpacing.set([keepSpacing ? 1 : 0]);
  uni.values.growthRatio.set([growthRatio]);
  uni.values.wallRange.set(wallRange);
  uni.values.axisymmetric.set([axisymmetric ? 1 : 0]);

  isHalfPlane = isNozzle || axisymmetric;
  updateFlowDirection();

  currentObject = { type: objectType, axisymmetric, isNozzle, ...object };
  graphUni.values.forceScale.set(object.forceScale);
  gui.io.domainX(outerBoundarySize[0] * 2 / object.length);
  gui.io.domainY(outerBoundarySize[1] * 2 / object.length);
}
updateGridBoundaries();


gui.addDropdown("gridType", "Grid type", ["O-grid", "C-grid"], "grid", null, () => {}); // applied when updating the grid
gui.addDropdown("objectType", "Object type", ["polygon", "circle", "naca-4", "airfoil-dat", "sears-haack", "haack-projectile", "rocket-nozzle"], "grid", {
  "polygon": ["gridType"],
  "circle": ["gridType"],
  "naca-4": ["gridType", "naca4"],
  "airfoil-dat": ["gridType", "airfoilDatFile"],
  "sears-haack": ["gridType"],
  "haack-projectile": ["gridType"],
  "rocket-nozzle": ["expansionRatio", "nozzle"],
}, (type) => { if (type === "rocket-nozzle") gui.io.revolve.checked = true; });
gui.addCheckbox("revolve", "Body of revolution", false, "grid", () => {});
gui.addFileInput("airfoilDatFile", "Airfoil .dat file", "grid", (file) => {
  const reader = new FileReader();
  reader.onload = (event) => {
    airfoilDat = event.target.result;
  }
  reader.readAsText(file);
});
gui.addNumericInput("naca4", false, "NACA 4-digit", { min: 1, max: 9999, step: 1, val: naca4Digits, float: 0 }, "grid", (value) => naca4Digits = value);
gui.addNumericInput("expansionRatio", false, "Expansion ratio", { min: 2, max: 40, step: 0.5, val: nozzleAreaRatio, float: 1 }, "grid", () => {},
  "Exit area / throat area");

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
    nozzleAreaRatio = readGridInput("expansionRatio", { min: 2, max: 40 }, nozzleAreaRatio);
    updateGridBoundaries(gui.io.objectType.value, gui.io.gridType.value, gui.io.revolve.checked);
    if (resized) await main();
    else prepareGrid();
  });
}
gui.addButton("updateGrid", "Update grid", true, "grid", updateGrid);

// set inputs by id, the ones that change the grid still need updateGrid()
function applySettings(settings) {
  for (const [id, value] of Object.entries(settings)) {
    const input = gui.io[id];
    if (typeof value === "boolean") {
      input.checked = value; // only used when updating the grid
      continue;
    }
    input.value = value;
    input.dispatchEvent(new Event(id === "objectType" ? "change" : "input"));
  }
}

// a hot jet flowing into still air, change the chamber pressure while it is running to see under- and overexpanded flow
const nozzlePreset = Object.freeze({
  objectType: "rocket-nozzle", revolve: true, expansionRatio: 6, domainWidth: 3, domainHeight: 2,
  chamberPressure: 100, chamberTemperature: 10, inflowVel: 0,
});
gui.addButton("loadNozzle", "Load rocket nozzle preset", true, "grid", async () => {
  applySettings(nozzlePreset);
  await updateGrid();
});