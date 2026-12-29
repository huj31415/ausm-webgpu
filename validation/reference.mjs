// Independent double precision version of the flux functions, for comparing with the shaders one face at a time
// SLAU:     Shima & Kitamura, "Parameter-Free Simple Low-Dissipation AUSM-Family Scheme for All Speeds", AIAA Journal 49(8), 2011
// SLAU2:    Kitamura & Shima, "Towards shock-stable and accurate hypersonic heating computations", J. Comput. Phys. 245, 2013
// AUSM+-up: Liou, "A sequel to AUSM, Part II: AUSM+-up for all speeds", J. Comput. Phys. 214, 2006
const gamma = 1.4;

const sideProperties = ([rho, u, v, p], [nx, ny]) => ({
  rho, u, v, p,
  Un: u * nx + v * ny,
  speedSquared: u * u + v * v,
  H: gamma / (gamma - 1) * p / rho + 0.5 * (u * u + v * v),
});

// fluxes of mass, x and y momentum, and energy per unit length
const upwind = (left, right, [nx, ny], massFlux, p) => {
  const { u, v, H } = massFlux > 0 ? left : right;
  return [massFlux, massFlux * u + p * nx, massFlux * v + p * ny, massFlux * H];
};

function slauFamily(leftState, rightState, normal, pressureDissipation) {
  const [left, right] = [leftState, rightState].map((state) => sideProperties(state, normal));
  const a = (Math.sqrt(gamma * left.p / left.rho) + Math.sqrt(gamma * right.p / right.rho)) / 2;
  const [ML, MR] = [left.Un / a, right.Un / a];
  const speed = Math.sqrt((left.speedSquared + right.speedSquared) / 2);
  const chi = (1 - Math.min(1, speed / a)) ** 2;

  const g = -Math.max(Math.min(ML, 0), -1) * Math.min(Math.max(MR, 0), 1);
  const meanUn = (left.rho * Math.abs(left.Un) + right.rho * Math.abs(right.Un)) / (left.rho + right.rho);
  const absUnL = (1 - g) * meanUn + g * Math.abs(left.Un);
  const absUnR = (1 - g) * meanUn + g * Math.abs(right.Un);
  const massFlux = (left.rho * (left.Un + absUnL) + right.rho * (right.Un - absUnR) - chi / a * (right.p - left.p)) / 2;

  const betaL = Math.abs(ML) < 1 ? (2 - ML) * (ML + 1) ** 2 / 4 : (1 + Math.sign(ML)) / 2;
  const betaR = Math.abs(MR) < 1 ? (2 + MR) * (MR - 1) ** 2 / 4 : (1 - Math.sign(MR)) / 2;
  const meanP = (left.p + right.p) / 2;
  const p = meanP + (betaL - betaR) * (left.p - right.p) / 2
    + (betaL + betaR - 1) * pressureDissipation({ chi, meanP, speed, a, meanRho: (left.rho + right.rho) / 2 });
  return upwind(left, right, normal, massFlux, p);
}

export const slau = (left, right, normal) => slauFamily(left, right, normal, ({ chi, meanP }) => (1 - chi) * meanP);
export const slau2 = (left, right, normal) => slauFamily(left, right, normal, ({ speed, meanRho, a }) => speed * meanRho * a);

export function ausmPlusUp(leftState, rightState, normal, { machInf, Kp, Ku }) {
  const [left, right] = [leftState, rightState].map((state) => sideProperties(state, normal));
  // use the same total enthalpy on both sides for the speed of sound
  const criticalA = Math.sqrt(2 * (gamma - 1) / (gamma + 1) * (left.H + right.H) / 2);
  const a = Math.min(criticalA ** 2 / Math.max(criticalA, left.Un), criticalA ** 2 / Math.max(criticalA, -right.Un));
  const [ML, MR] = [left.Un / a, right.Un / a];
  const meanMachSquared = (ML ** 2 + MR ** 2) / 2;
  const M0 = Math.sqrt(Math.min(1, Math.max(meanMachSquared, machInf ** 2)));
  const fa = M0 * (2 - M0);
  const alpha = 3 / 16 * (-4 + 5 * fa ** 2);
  const beta = 1 / 8;

  // split Mach number (4th degree) and pressure (5th degree) polynomials, sign = 1 for the left side and -1 for the right side
  const splitMach = (M, sign) => Math.abs(M) >= 1 ? (M + sign * Math.abs(M)) / 2 : sign * ((M + sign) ** 2 / 4 + beta * (M ** 2 - 1) ** 2);
  const splitPressure = (M, sign) => Math.abs(M) >= 1
    ? (1 + sign * Math.sign(M)) / 2
    : (M + sign) ** 2 / 4 * (2 - sign * M) + sign * alpha * M * (M ** 2 - 1) ** 2;

  const meanRho = (left.rho + right.rho) / 2;
  const [pressureL, pressureR] = [splitPressure(ML, 1), splitPressure(MR, -1)];
  const M = splitMach(ML, 1) + splitMach(MR, -1) - Kp / fa * Math.max(1 - meanMachSquared, 0) * (right.p - left.p) / (meanRho * a ** 2);
  const p = pressureL * left.p + pressureR * right.p - Ku * pressureL * pressureR * 2 * meanRho * fa * a * (right.Un - left.Un);
  return upwind(left, right, normal, a * M * (M > 0 ? left.rho : right.rho), p);
}

/**
 * Pressure on the surface of a cone in supersonic flow / freestream pressure
 * Integrates the Taylor-Maccoll equation from the shock to the surface, Anderson, "Modern Compressible Flow", ch. 10
 * Velocities are relative to the maximum velocity (expansion into vacuum)
 */
export function coneFlow(mach, halfAngle) {
  const pressureFactor = (speed) => (1 - speed ** 2) ** (gamma / (gamma - 1)); // p / p0
  const solve = (shockAngle) => {
    const Mn2 = (mach * Math.sin(shockAngle)) ** 2;
    const densityRatio = (gamma + 1) * Mn2 / ((gamma - 1) * Mn2 + 2);
    const pressureRatio = 1 + 2 * gamma / (gamma + 1) * (Mn2 - 1);
    const speed = Math.sqrt(1 / (1 + 2 / ((gamma - 1) * mach ** 2)));
    // radial and angular velocity behind the shock
    let [angle, vr, vt] = [shockAngle, speed * Math.cos(shockAngle), -speed * Math.sin(shockAngle) / densityRatio];
    const pressureBehindShock = pressureFactor(Math.hypot(vr, vt));
    const derivative = (angle, vr, vt) => {
      const c = (gamma - 1) / 2 * (1 - vr ** 2 - vt ** 2);
      return [vt, (vt ** 2 * vr - c * (2 * vr + vt / Math.tan(angle))) / (c - vt ** 2)];
    };
    const h = -1e-5;
    while (vt < 0) { // no flow through the surface
      const k1 = derivative(angle, vr, vt);
      const k2 = derivative(angle + h / 2, vr + h / 2 * k1[0], vt + h / 2 * k1[1]);
      vr += h * k2[0];
      vt += h * k2[1];
      angle += h;
    }
    return { surfaceAngle: angle, pressure: pressureRatio * pressureFactor(vr) / pressureBehindShock };
  };
  let [low, high] = [Math.asin(1 / mach) + 1e-6, Math.PI / 4];
  for (let i = 0; i < 30; i++) {
    const mid = (low + high) / 2;
    if (solve(mid).surfaceAngle < halfAngle) low = mid;
    else high = mid;
  }
  return solve(high).pressure;
}
