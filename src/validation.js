// Compares the simulation to exact solutions and conservation laws, and graphs the errors over time
// The same functions are used by the headless tests in validation/

// ---------------------------------------------------------------------------
// Exact solutions for inviscid flow of a perfect gas
// ---------------------------------------------------------------------------

const theory = (() => {
  const totalPressureRatio = (M) => (1 + (gamma - 1) / 2 * M * M) ** (gamma / (gamma - 1)); // p0 / p

  // find x in [low, high] where func changes sign
  const bisect = (func, low, high) => {
    const signLow = Math.sign(func(low));
    for (let i = 0; i < 100; i++) {
      const mid = (low + high) / 2;
      if (Math.sign(func(mid)) === signLow) low = mid;
      else high = mid;
    }
    return (low + high) / 2;
  };

  // Prandtl-Meyer angle
  const prandtlMeyer = (M) => {
    const k = Math.sqrt((gamma + 1) / (gamma - 1));
    const b = Math.sqrt(M * M - 1);
    return k * Math.atan(b / k) - Math.atan(b);
  };

  /**
   * Weak oblique shock turning the flow by angle theta
   * @returns {{pressureRatio: number, M: number} | null} State behind the shock, null if the shock is detached
   */
  const obliqueShock = (M, theta) => {
    const deflection = (beta) => Math.atan(2 / Math.tan(beta) * ((M * Math.sin(beta)) ** 2 - 1) / (M * M * (gamma + Math.cos(2 * beta)) + 2));
    const machAngle = Math.asin(1 / M);
    // shock angle with the largest deflection separates weak and strong shocks
    let betaMax = machAngle;
    for (let i = 0; i <= 1000; i++) {
      const beta = machAngle + (Math.PI / 2 - machAngle) * i / 1000;
      if (deflection(beta) > deflection(betaMax)) betaMax = beta;
    }
    if (theta > deflection(betaMax)) return null;
    const beta = bisect((b) => deflection(b) - theta, machAngle, betaMax);
    const Mn2 = (M * Math.sin(beta)) ** 2;
    return {
      pressureRatio: 1 + 2 * gamma / (gamma + 1) * (Mn2 - 1),
      M: Math.sqrt((1 + (gamma - 1) / 2 * Mn2) / (gamma * Mn2 - (gamma - 1) / 2)) / Math.sin(beta - theta),
    };
  };

  // turn supersonic flow by angle theta, compresses through a shock if positive, expands if negative
  const turnFlow = (M, theta) => {
    if (theta >= 0) return obliqueShock(M, theta);
    const M2 = bisect((m) => prandtlMeyer(m) - (prandtlMeyer(M) - theta), 1, 100);
    return { pressureRatio: totalPressureRatio(M) / totalPressureRatio(M2), M: M2 };
  };

  /**
   * Shock-expansion theory for a diamond airfoil
   * @param {number} halfAngle Half angle of the leading edge in radians
   * @param {number} alpha Angle of attack in radians
   * @returns {{Cl: number, Cd: number, pressures: number[]} | null} pressures are p / p_inf on the upper front, upper rear, lower front, lower rear faces
   */
  const diamondAirfoil = (M, halfAngle, alpha = 0) => {
    if (M <= 1) return null;
    const pressures = [];
    let [axial, normal] = [0, 0]; // force coefficients relative to the airfoil
    for (const side of [1, -1]) { // upper, lower
      const front = turnFlow(M, halfAngle - side * alpha);
      const rear = front && front.M > 1 && turnFlow(front.M, -2 * halfAngle);
      if (!rear) return null;
      const [p1, p2] = [front.pressureRatio, front.pressureRatio * rear.pressureRatio];
      pressures.push(p1, p2);
      axial += (p1 - p2) * Math.tan(halfAngle) / 2;
      normal -= side * (p1 + p2) / 2;
    }
    const q = 0.5 * gamma * M * M; // dynamic pressure / p_inf
    return {
      Cl: (normal * Math.cos(alpha) - axial * Math.sin(alpha)) / q,
      Cd: (normal * Math.sin(alpha) + axial * Math.cos(alpha)) / q,
      pressures,
    };
  };

  // Rayleigh pitot formula, stagnation pressure behind a normal shock / p_inf
  const pitotPressure = (M) =>
    ((gamma + 1) / 2 * M * M) ** (gamma / (gamma - 1)) * ((gamma + 1) / (2 * gamma * M * M - (gamma - 1))) ** (1 / (gamma - 1));

  /**
   * Quasi one-dimensional flow through a choked nozzle without shocks or separation
   * @param {number} areaRatio Exit area / throat area
   * @param {number} pressureRatio Ambient pressure / chamber pressure
   * @returns {{exitMach: number, exitPressure: number, massFlow: number, thrust: number}} exitPressure is relative to the chamber pressure p0,
   *   massFlow to throat area * sqrt(p0 * rho0), and thrust to throat area * p0
   */
  const nozzle = (areaRatio, pressureRatio) => {
    const area = (M) => (2 / (gamma + 1) * (1 + (gamma - 1) / 2 * M * M)) ** ((gamma + 1) / (2 * (gamma - 1))) / M;
    const exitMach = bisect((M) => area(M) - areaRatio, 1, 100);
    const exitPressure = 1 / totalPressureRatio(exitMach);
    const massFlow = Math.sqrt(gamma) * (2 / (gamma + 1)) ** ((gamma + 1) / (2 * (gamma - 1)));
    const exitVelocity = Math.sqrt(2 * gamma / (gamma - 1) * (1 - exitPressure ** ((gamma - 1) / gamma))); // relative to sqrt(p0 / rho0)
    return { exitMach, exitPressure, massFlow, thrust: massFlow * exitVelocity + (exitPressure - pressureRatio) * areaRatio };
  };

  return Object.freeze({ totalPressureRatio, prandtlMeyer, obliqueShock, diamondAirfoil, pitotPressure, nozzle });
})();

const diamondHalfAngle = Math.atan(0.1); // of the "polygon" object

let nozzleMeasurement; // latest result of measureNozzle

// mass flow and thrust coefficient of the rocket nozzle, normalized like theory.nozzle
function measureNozzle({ force: [forceX], leftMassFlux, leftMomentumFlux }) {
  const { refArea, forceScale: [scale] } = currentObject;
  const { pressure, density } = chamberState();
  // thrust is the momentum leaving through the exit: what enters from the chamber plus the force of the wall on the flow
  const exitArea = refArea * nozzleAreaRatio;
  return {
    massFlow: leftMassFlux * scale / (refArea * Math.sqrt(pressure * density)),
    thrust: ((leftMomentumFlux - forceX) * scale - inPressure * exitArea) / (refArea * pressure),
    ideal: theory.nozzle(nozzleAreaRatio, inPressure / pressure),
  };
}

/**
 * Exact solution that applies to the current object and flow, if there is one
 * @param {{maxWallPressure: number, force: number[], leftMassFlux: number, leftMomentumFlux: number}} metrics
 * @returns {{name: string, value: number, exact: number, error: number} | null}
 */
function compareToExact(metrics) {
  const relative = (name, value, exact) => ({ name, value, exact, error: Math.abs(value / exact - 1) });
  if (currentObject.isNozzle) {
    if (chamberLevel < 0.99) return null; // still increasing pressure
    const { massFlow, ideal } = measureNozzle(metrics);
    return relative("mass flow, choked 1D", massFlow, ideal.massFlow);
  }

  const { maxWallPressure, force: [forceX, forceY] } = metrics;
  const M = actualInflowVel / Math.sqrt(gamma * inPressure / inRho);
  if (!(M > 0) || Math.abs(M / inflowMach - 1) > 0.01) return null; // still changing velocity
  const [scaleX, scaleY] = currentObject.forceScale;
  const Cd = (forceX * scaleX * xyAoA[0] + forceY * scaleY * xyAoA[1]) / referenceForce();

  if (currentObject.type === "polygon" && !currentObject.axisymmetric) {
    const exact = theory.diamondAirfoil(M, diamondHalfAngle, AoA * Math.PI / 180);
    return exact && relative("Cd, shock-expansion", Cd, exact.Cd);
  } else if (currentObject.type === "circle") {
    if (M > 1.2) return relative("max p/p∞, Rayleigh pitot", maxWallPressure / inPressure, theory.pitotPressure(M));
    if (M < 0.4) return { name: "Cd, d'Alembert", value: Cd, exact: 0, error: Math.abs(Cd) }; // no shocks, no drag
  }
  return null;
}

// ---------------------------------------------------------------------------
// UI
// ---------------------------------------------------------------------------

const validationCases = Object.freeze({
  "Diamond, Mach 2": { objectType: "polygon", revolve: false, inflowVel: 2, AoA: 0 },
  "Diamond, Mach 3, 4°": { objectType: "polygon", revolve: false, inflowVel: 3, AoA: 4 },
  "Cylinder, Mach 3": { objectType: "circle", revolve: false, inflowVel: 3, AoA: 0 },
  "Cylinder, Mach 0.3": { objectType: "circle", revolve: false, inflowVel: 0.3, AoA: 0 },
  "Sphere, Mach 3": { objectType: "circle", revolve: true, inflowVel: 3, AoA: 0 },
  "Rocket nozzle": nozzlePreset,
});

const errorSeries = Object.freeze([
  { key: "residual", label: "Residual", color: "#3987e5" },
  { key: "exact", label: "vs exact", color: "#d95926" },
  { key: "enthalpy", label: "Enthalpy", color: "#199e70" },
  { key: "leak", label: "Wall leak", color: "#c98500" },
]);

gui.addGroup("validation", "Validation");
gui.addDropdown("validationCase", "Test case", Object.keys(validationCases), "validation", null, () => {});
gui.addButton("runValidation", "Run test case", true, "validation", async () => {
  applySettings({ ...validationCases[gui.io.validationCase.value], cflFactor: 1 });
  await updateGrid();
  // start at the final velocity, reaches steady state sooner than accelerating from rest
  // not for the rocket nozzle, pressure waves would bounce around in the chamber for a long time after a sudden start
  if (!currentObject.isNozzle) prepareState(inflowMach * Math.sqrt(gamma * inPressure / inRho));
  paused = false;
});
gui.addStringOutput("exactName", "Exact solution", "", "validation");
gui.addStringOutput("exactValues", "Simulated / exact", "", "validation");
errorSeries.forEach(({ key, label }) => gui.addStringOutput(`${key}Error`, label, "", "validation"));
const errorGraphCtx = gui.addCanvas("errorGraph", "Error history",
  Object.fromEntries(errorSeries.map(({ label, color }) => [label, color])), 2, 1.5, "2d", "validation");

// samples cover the whole run: when full, drop every other sample and record half as often
const errorHistory = { samples: [], interval: 1, count: 0, maxSamples: 512 };

function resetErrorHistory() {
  Object.assign(errorHistory, { samples: [], interval: 1, count: 0 });
}

/**
 * Normalize measurements from the GPU, display them, and add them to the graph
 * @param {Float32Array} data Metrics struct from validationSumShaderCode
 */
function updateErrors([residual, enthalpy, maxEnthalpy, wallMassFlux, maxWallPressure, forceX, forceY, leftMassFlux, leftMomentumFlux]) {
  const { isNozzle, length, frontalArea, forceScale } = currentObject;
  const chamber = chamberState();
  // mass flow per area to compare the residual and wall leakage to
  const refMassFlux = isNozzle ? Math.sqrt(chamber.pressure * chamber.density) : inRho * actualInflowVel;
  if (!(refMassFlux > 0)) return;
  const metrics = { maxWallPressure, force: [forceX, forceY], leftMassFlux, leftMomentumFlux };
  const comparison = compareToExact(metrics);
  const errors = {
    step: totalSteps,
    residual: residual * length / (refMassFlux + inRho * Math.sqrt(gamma * inPressure / inRho)), // relative change while crossing the object
    exact: comparison?.error,
    enthalpy: isNozzle ? undefined : enthalpy, // only conserved along streamlines when steady, jet and ambient air have different values
    leak: wallMassFlux * forceScale[0] / (refMassFlux * (isNozzle ? currentObject.refArea : frontalArea)), // relative to mass flow through the frontal area or throat
  };

  if (isNozzle) {
    const { thrust, ideal } = nozzleMeasurement = measureNozzle(metrics);
    gui.io.nozzleExit(`${ideal.exitMach.toFixed(2)}, ${(ideal.exitPressure * chamber.pressure / inPressure).toFixed(2)}`);
    gui.io.nozzleThrust(`${thrust.toFixed(3)} / ${ideal.thrust.toFixed(3)}`);
  }
  gui.io.exactName(comparison?.name ?? "none for this setup");
  gui.io.exactValues(comparison ? `${comparison.value.toFixed(4)} / ${comparison.exact.toFixed(4)}` : "-");
  errorSeries.forEach(({ key }) => gui.io[`${key}Error`](errors[key]?.toExponential(1) ?? "-"));

  if (errorHistory.count++ % errorHistory.interval === 0) errorHistory.samples.push(errors);
  if (errorHistory.samples.length >= errorHistory.maxSamples) {
    errorHistory.samples = errorHistory.samples.filter((_, i) => i % 2 === 0);
    errorHistory.interval *= 2;
  }
  drawErrorGraph();
}

let errorGraphHoverX = null; // 0 to 1 across the canvas

function drawErrorGraph() {
  const ctx = errorGraphCtx;
  const { width, height } = ctx.canvas;
  const scale = width / 300; // css pixels to canvas pixels
  const plot = { left: 32 * scale, right: width - 8 * scale, top: 8 * scale, bottom: height - 18 * scale };
  const [minExponent, maxExponent] = [-8, 0];
  const { samples } = errorHistory;
  const lastStep = Math.max(1, samples.at(-1)?.step ?? 1);
  const xPos = (step) => plot.left + (plot.right - plot.left) * step / lastStep;
  const yPos = (error) => {
    const exponent = Math.max(minExponent, Math.min(maxExponent, Math.log10(error)));
    return plot.bottom + (plot.top - plot.bottom) * (exponent - minExponent) / (maxExponent - minExponent);
  };

  ctx.fillStyle = "#1a1a19";
  ctx.fillRect(0, 0, width, height);
  ctx.font = `${10 * scale}px sans-serif`;
  ctx.textBaseline = "middle";

  // grid lines every 2 decades
  ctx.lineWidth = scale;
  ctx.strokeStyle = "#383835";
  ctx.fillStyle = "#c3c2b7";
  ctx.textAlign = "right";
  for (let exponent = minExponent; exponent <= maxExponent; exponent += 2) {
    const y = yPos(10 ** exponent);
    ctx.beginPath();
    ctx.moveTo(plot.left, y);
    ctx.lineTo(plot.right, y);
    ctx.stroke();
    ctx.fillText(exponent === 0 ? "1" : `1e${exponent}`, plot.left - 4 * scale, y);
  }
  ctx.fillText(`${lastStep.toLocaleString()} steps`, plot.right, height - 8 * scale);

  ctx.lineWidth = 2 * scale;
  ctx.lineJoin = "round";
  for (const { key, color } of errorSeries) {
    ctx.strokeStyle = color;
    ctx.beginPath();
    let drawing = false; // leave gaps where there is no value
    for (const sample of samples) {
      const hasValue = Number.isFinite(sample[key]);
      if (hasValue) ctx[drawing ? "lineTo" : "moveTo"](xPos(sample.step), yPos(sample[key]));
      drawing = hasValue;
    }
    ctx.stroke();
  }

  // values at the mouse position
  if (errorGraphHoverX === null || !samples.length) return;
  const hoverStep = (errorGraphHoverX * width - plot.left) / (plot.right - plot.left) * lastStep;
  const sample = samples.reduce((best, s) => Math.abs(s.step - hoverStep) < Math.abs(best.step - hoverStep) ? s : best);
  const x = xPos(sample.step);
  ctx.lineWidth = scale;
  ctx.strokeStyle = "#898781";
  ctx.beginPath();
  ctx.moveTo(x, plot.top);
  ctx.lineTo(x, plot.bottom);
  ctx.stroke();

  const lineHeight = 14 * scale;
  const box = { width: 112 * scale, height: lineHeight * (errorSeries.length + 1) + 6 * scale };
  const boxX = x < width / 2 ? x + 6 * scale : x - box.width - 6 * scale;
  ctx.fillStyle = "#383835";
  ctx.fillRect(boxX, plot.top, box.width, box.height);
  const rowY = (row) => plot.top + 3 * scale + lineHeight * (row + 0.5);
  ctx.textAlign = "left";
  ctx.fillStyle = "#ffffff";
  ctx.fillText(`step ${sample.step.toLocaleString()}`, boxX + 6 * scale, rowY(0));
  errorSeries.forEach(({ key, label, color }, i) => {
    ctx.fillStyle = color;
    ctx.fillRect(boxX + 6 * scale, rowY(i + 1) - scale, 8 * scale, 2 * scale);
    ctx.fillStyle = "#ffffff";
    ctx.textAlign = "left";
    ctx.fillText(label, boxX + 18 * scale, rowY(i + 1));
    ctx.textAlign = "right";
    ctx.fillText(Number.isFinite(sample[key]) ? sample[key].toExponential(1) : "-", boxX + box.width - 6 * scale, rowY(i + 1));
  });
}

gui.io.errorGraph.onmousemove = (e) => {
  errorGraphHoverX = e.offsetX / gui.io.errorGraph.clientWidth;
  drawErrorGraph();
};
gui.io.errorGraph.onmouseleave = () => {
  errorGraphHoverX = null;
  drawErrorGraph();
};
drawErrorGraph();
