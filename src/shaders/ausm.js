// state is a (M+4)x(N+4) buffer of vec4f: rho, rho*u, rho*v, rho*E
// interior cells are surrounded by 2 ghost cells on every side, filled in by the ghost cell shader before each flux calculation
// velocity is stored in x and y components, so connecting two edges of the grid is a plain copy regardless of their orientation
const cellIndexCode = /* wgsl */`
override STRIDE: u32; // cells per row including ghost cells
const GHOST = ${ghostCells};
// (0, 0) is the first interior cell, ghost cells are at negative indices and beyond the domain size
fn cellIndex(cell: vec2i) -> u32 {
  return u32(cell.x + GHOST) + u32(cell.y + GHOST) * STRIDE;
}
`;

const prepareStateShaderCode = /* wgsl */`
${uni.uniformStruct}
${cellIndexCode}

@group(0) @binding(0) var<uniform> uni: Uniforms;
@group(0) @binding(1) var<storage, read_write> state: array<vec4f>;

override WG_X: u32;
override WG_Y: u32;

@compute @workgroup_size(WG_X, WG_Y)
fn main(
  @builtin(global_invocation_id) gid: vec3u
) {
  if (gid.x >= STRIDE) { return; }
  // initialize to uniform flow, usually at rest
  let rhoE = uni.inPressure / (uni.gamma - 1.0) + 0.5 * uni.inRho * dot(uni.inflowV, uni.inflowV);
  state[gid.x + gid.y * STRIDE] = vec4f(uni.inRho, uni.inRho * uni.inflowV, rhoE); // + 1000 * f32(all(abs(vec2u(gid.x, gid.y - 192)) < vec2u(10, 10))))); // generate a blast wave
}
`;

// fill in ghost cells, run for each entry in the ghost cell list built by buildGhostCells() in grid.js
// the list describes how the grid is connected, so the rest of the solver doesn't need to know the grid layout
// runs in place: only interior cells are read and only ghost cells are written
const ghostCellShaderCode = /* wgsl */`
${uni.uniformStruct}

struct GhostCell {
  ghost: u32, // index of the ghost cell
  donor: u32, // index of the interior cell it gets its state from
  face: u32,  // boundary face, x | y << 16
  flags: u32, // bits 0-1: type, bit 2: 0 = xi face, 1 = eta face, bit 3: outward normal points along -xi/-eta, bit 4: outer layer
};
const CONNECTED = ${ghostTypes.connected}u;
const WALL = ${ghostTypes.wall}u;
const RESERVOIR = ${ghostTypes.reservoir}u;

@group(0) @binding(0) var<uniform> uni: Uniforms;
@group(0) @binding(1) var<storage, read> ghostCells: array<GhostCell>;
@group(0) @binding(2) var faceNormals: texture_2d<f32>; // rgba32float
@group(0) @binding(3) var<storage, read_write> state: array<vec4f>;

// inflow from a large tank with a given total pressure and density, normal to the boundary
// combines the outgoing Riemann invariant with constant total enthalpy, "Computational Fluid Dynamics: Principles and Applications", Blazek, ch. 8
fn reservoirInflow(rho_int: f32, u_int: vec2f, p_int: f32, normal: vec2f) -> vec4f {
  let p0 = uni.chamber.x;
  let rho0 = uni.chamber.y;
  let a02 = uni.gamma * p0 / rho0;
  let k = 2.0 / (uni.gamma - 1.0);
  let J = dot(u_int, normal) + k * sqrt(uni.gamma * p_int / rho_int);
  // a^2 * k/2 + u^2 / 2 = a0^2 * k/2 with u = k * a - J (into the domain)
  let a = (J + sqrt(max(0.0, (1.0 + k) * a02 - J * J / k))) / (1.0 + k);
  let a_min = sqrt(a02 * k / (k + 1.0)); // sonic
  let a2 = clamp(a, a_min, sqrt(a02)) * clamp(a, a_min, sqrt(a02)); // no backflow
  let rho = rho0 * pow(a2 / a02, 0.5 * k);
  let p = rho * a2 / uni.gamma;
  return vec4f(rho, -normal * rho * sqrt(k * max(0.0, a02 - a2)), 0.5 * k * p + 0.5 * rho * k * max(0.0, a02 - a2));
}

@compute @workgroup_size(64)
fn main(
  @builtin(global_invocation_id) gid: vec3u
) {
  if (gid.x >= arrayLength(&ghostCells)) { return; }
  let cell = ghostCells[gid.x];
  let interiorState = state[cell.donor];
  let boundaryType = cell.flags & 3u;

  if (boundaryType == CONNECTED) {
    state[cell.ghost] = interiorState;
    return;
  }

  // outward pointing normal
  let normals = textureLoad(faceNormals, vec2u(cell.face & 0xffffu, cell.face >> 16u), 0);
  let normal = normalize(select(normals.xy, normals.zw, (cell.flags & 4u) != 0u)) * select(1.0, -1.0, (cell.flags & 8u) != 0u);
  let rho_int = interiorState.x;
  let u_int = interiorState.yz / rho_int;

  if (boundaryType == WALL) {
    // slip condition - reflect velocity across wall, KE doesn't change
    state[cell.ghost] = vec4f(rho_int, reflect(u_int, normal) * rho_int, interiorState.w);
    return;
  }

  var ghostState: vec4f;
  if (boundaryType == RESERVOIR) {
    let p = max(1e-7, (interiorState.w - 0.5 * rho_int * dot(u_int, u_int)) * (uni.gamma - 1.0));
    state[cell.ghost] = reservoirInflow(rho_int, u_int, p, normal);
    return;
  }

  // farfield
  let u_normal_inf = dot(normal, uni.inflowV); // negative for inflow, positive for outflow
  if (u_normal_inf < 0.0) {
    // inflow
    ghostState = uni.inState;
  } else {
    // outflow, number of incoming characteristics depends on the Mach number normal to the boundary
    let gammaMinus1Inv = 1.0 / (uni.gamma - 1.0);
    let u_int2 = dot(u_int, u_int);
    let P_int = max(1e-7, (interiorState.w - 0.5 * u_int2 * rho_int) * (uni.gamma - 1.0));
    let a_int = sqrt(uni.gamma * P_int / rho_int);
    let a_inf = sqrt(uni.gamma * uni.inPressure / uni.inRho);
    let u_normal_int = dot(u_int, normal);

    if (u_normal_int >= a_int) {
      // supersonic outflow, nothing propagates back in, copy interior state
      ghostState = interiorState;
    } else if (u_normal_inf < a_inf) {
      // subsonic outflow using Riemann invariants: outgoing from interior, incoming from freestream
      // both have to be for gas with the same entropy, otherwise there is a false pressure difference between hot and cold gas
      let k = 2.0 * gammaMinus1Inv;
      let expansion = pow(uni.inPressure / P_int, 0.5 / (uni.gamma * gammaMinus1Inv)); // ratio of sound speeds when going from interior to freestream pressure

      // velocity in normal direction from Riemann invariants, tangential velocity and entropy from interior
      var u_normal_ghost = 0.5 * (u_normal_int + u_normal_inf + k * a_int * (1.0 - expansion));
      var a_ghost = 0.5 * ((u_normal_int - u_normal_inf) / k + a_int * (1.0 + expansion));
      var a_ref = a_int;
      var rho_ref = rho_int;
      var u_tangential = u_int - u_normal_int * normal;
      if (u_normal_ghost < 0.0) {
        // flows back in, entropy and tangential velocity from freestream
        u_normal_ghost = 0.5 * (u_normal_int + u_normal_inf + k * a_inf * (1.0 / expansion - 1.0));
        a_ghost = 0.5 * ((u_normal_int - u_normal_inf) / k + a_inf * (1.0 / expansion + 1.0));
        a_ref = a_inf;
        rho_ref = uni.inRho;
        u_tangential = uni.inflowV - u_normal_inf * normal;
      }
      a_ghost = max(a_ref * 0.1, a_ghost);
      let rho_ghost = max(1e-6, rho_ref * pow(a_ghost / a_ref, k));
      let vel_ghost = u_normal_ghost * normal + u_tangential;
      let rhoE_ghost = max(1e-6, (rho_ghost * a_ghost * a_ghost) / uni.gamma) * gammaMinus1Inv + 0.5 * rho_ghost * dot(vel_ghost, vel_ghost);

      ghostState = vec4f(rho_ghost, vel_ghost * rho_ghost, rhoE_ghost);
    } else {
      // subsonic pocket (e.g. wake) leaving through a supersonic freestream boundary, fix pressure to ambient
      let ambientRhoE = uni.inPressure * gammaMinus1Inv + 0.5 * rho_int * u_int2;
      ghostState = vec4f(interiorState.xyz, ambientRhoE);
    }
    // for 2nd order extrapolation in muscl, skipped if the difference is too large for the extrapolated density and energy to stay positive
    if ((cell.flags & 16u) != 0u && all(ghostState.xw > 0.6 * interiorState.xw)) {
      ghostState = 2.0 * ghostState - interiorState;
    }
  }
  state[cell.ghost] = ghostState;
}
`;

// calculate fluxes through all faces, run for each vertex
// fluxX: face between cells (x-1, y) and (x, y), fluxY: face between cells (x, y-1) and (x, y)
// interface states are (rho, u, v, p) with u normal and v tangential to the face
// walls need no special treatment here: the ghost states are mirror images, so the normal velocities and mass fluxes cancel out
const fluxShaderCode = (interfaceFluxCode) => /* wgsl */`
${uni.uniformStruct}
${cellIndexCode}

@group(0) @binding(0) var<uniform> uni: Uniforms;
@group(0) @binding(1) var faceNormals: texture_2d<f32>; // rgba32float
@group(0) @binding(2) var<storage, read> state: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> fluxX: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> fluxY: array<vec4f>;

const epsilon = 1e-6;

// conservative variables to primitive variables aligned with the face
fn loadPrimitive(index: u32, normal: vec2f, tangent: vec2f) -> vec4f {
  let Q = state[index];
  let vel = Q.yz / Q.x;
  let p = max(1e-7, (Q.w - 0.5 * Q.x * dot(vel, vel)) * (uni.gamma - 1.0));
  return vec4f(Q.x, dot(vel, normal), dot(vel, tangent), p);
}

// limiters are zero at extrema (r < 0), required for TVD and keeps reconstructed density and pressure positive
fn vanLeerLimiter(ratio: vec4f) -> vec4f {
  let r = max(ratio, vec4f(0.0));
  return 2.0 * r / (1.0 + r);
}

fn vanAlbadaLimiter(ratio: vec4f) -> vec4f {
  let r = max(ratio, vec4f(0.0));
  let r2 = r * r;
  return (r2 + r) / (r2 + 1.0);
}

// mass flux and pressure at the interface
fn interfaceFlux(L: vec4f, R: vec4f) -> vec2f {
  let gammaMinus1 = uni.gamma - 1.0;
  let rho_L = L.x;
  let rho_R = R.x;
  let u_L = L.y;
  let u_R = R.y;
  let p_L = L.w;
  let p_R = R.w;
${interfaceFluxCode}
  return vec2f(mdot, P_interface);
}

// index: cell on the + side of the face, offset: distance between neighboring cells across the face in the state buffer
// faceNormal: normal vector multiplied by face length
fn faceFlux(index: u32, offset: u32, faceNormal: vec2f) -> vec4f {
  let faceLength = length(faceNormal);
  let normal = faceNormal / faceLength;
  let tangent = vec2f(-normal.y, normal.x);

  let W_L2 = loadPrimitive(index - 2 * offset, normal, tangent);
  var W_L  = loadPrimitive(index - offset, normal, tangent);
  var W_R  = loadPrimitive(index, normal, tangent);
  let W_R2 = loadPrimitive(index + offset, normal, tangent);

  if (uni.muscl > 0) {
    let delta_L = W_L - W_L2;
    let delta_Face = W_R - W_L;
    let delta_R = W_R2 - W_R;
    let denominator = delta_Face * delta_Face + epsilon;
    W_L += 0.5 * vanAlbadaLimiter((delta_L * delta_Face + epsilon) / denominator) * delta_Face;
    W_R -= 0.5 * vanAlbadaLimiter((delta_Face * delta_R + epsilon) / denominator) * delta_Face;
  }

  let massFluxAndPressure = interfaceFlux(W_L, W_R);
  let mdot = massFluxAndPressure.x;

  // upwind convected quantities: 1, velocity, total enthalpy
  let W = select(W_R, W_L, mdot > 0.0);
  let h = uni.gamma / (uni.gamma - 1.0) * W.w / W.x + 0.5 * dot(W.yz, W.yz);
  let momentumFlux = mdot * W.yz + vec2f(massFluxAndPressure.y, 0.0);

  // rotate back to x and y
  return faceLength * vec4f(mdot, normal * momentumFlux.x + tangent * momentumFlux.y, mdot * h);
}

override WG_X: u32;
override WG_Y: u32;

@compute @workgroup_size(WG_X, WG_Y)
fn main(
  @builtin(global_invocation_id) gid: vec3u
) {
  let simDomain = vec2u(uni.simDomain);
  if (any(gid.xy > simDomain)) { return; }
  let index = cellIndex(vec2i(gid.xy));
  let normals = textureLoad(faceNormals, gid.xy, 0);
  let faceIndex = gid.x + gid.y * STRIDE;
  if (gid.y < simDomain.y) { fluxX[faceIndex] = faceFlux(index, 1u, normals.xy); }
  if (gid.x < simDomain.x) { fluxY[faceIndex] = faceFlux(index, STRIDE, normals.zw); }
}
`;

// "A sequel to AUSM, Part II: AUSM+-up for all speeds", Liou 2006, sec. 3.3
// https://www.sciencedirect.com/science/article/pii/S0021999105004274
const AUSMupFluxShaderCode = fluxShaderCode(/* wgsl */`
  let h_L = uni.gamma / gammaMinus1 * p_L / rho_L + 0.5 * dot(L.yz, L.yz);
  let h_R = uni.gamma / gammaMinus1 * p_R / rho_R + 0.5 * dot(R.yz, R.yz);
  let M_inf2 = dot(uni.inflowV, uni.inflowV) / (uni.gamma * uni.inPressure / uni.inRho);
  let sigma = 1.0;

  // more accurate
  let h_t_interface = 0.5 * (h_L + h_R); // total enthalpy
  let aStar = sqrt(max(1e-6, 2 * gammaMinus1 / (uni.gamma + 1) * h_t_interface)); // eq 29
  let aHat_L = aStar * aStar / max(u_L, aStar); // eq 30
  let aHat_R = aStar * aStar / max(-u_R, aStar);
  let a_interface = min(aHat_L, aHat_R); // eq 28

  let M_L = u_L / a_interface; // eq 69
  let M_R = u_R / a_interface;
  let a_interface2 = a_interface * a_interface;

  let Mbar2 = (u_L * u_L + u_R * u_R) / (a_interface2 * 2); // eq 70
  let M_o = sqrt(clamp(max(Mbar2, M_inf2), 1e-6, 1.0)); // eq 71, floor avoids dividing by 0 when everything is at rest
  let f_a = M_o * (2 - M_o); // eq 72
  let rho_interface = 0.5 * (rho_L + rho_R);

  let M_LR = vec2f(M_L, M_R);

  // precompute the M2 components for both L and R
  let M_plus_1  = M_LR + 1.0;
  let M_minus_1 = M_LR - 1.0;
  let M2_plus  =  0.25 * M_plus_1  * M_plus_1;
  let M2_minus = -0.25 * M_minus_1 * M_minus_1;

  // vectorized M4 splitting, eq 20 with beta = 1/8
  let M4_sub = vec2f(
    M2_plus.x  * (1.0 - 2.0 * M2_minus.x),
    M2_minus.y * (1.0 + 2.0 * M2_plus.y)
  );

  // supersonic check for both sides independently
  let is_super = step(vec2f(1.0), abs(M_LR));
  let M4_super = vec2f(max(0.0, M_L), min(0.0, M_R));
  let M4_final = mix(M4_sub, M4_super, is_super);

  let M_interface = M4_final.x + M4_final.y - uni.K_p / f_a * max(1 - sigma * Mbar2, 0) * (p_R - p_L) / (rho_interface * a_interface2); // eq 73

  let alpha16 = 3.0 * (-4 + 5 * f_a * f_a); // eq 76 * 16

  // vectorized P5 splitting
  let P5_sub = vec2f(
    M2_plus.x  * (( 2.0 - M_L) - alpha16 * M_L * M2_minus.x),
    M2_minus.y * ((-2.0 - M_R) + alpha16 * M_R * M2_plus.y)
  );

  let P5_super = vec2f(step(0.0, M_L), step(0.0, -M_R));
  let P5_final = mix(P5_sub, P5_super, is_super);
  let P_interface = dot(P5_final, vec2f(p_L, p_R)) - uni.K_u * P5_final.x * P5_final.y * (rho_L + rho_R) * f_a * a_interface * (u_R - u_L); // eq 75

  let mdot = a_interface * M_interface * select(rho_R, rho_L, M_interface > 0); // eq 74
`);

// Parameter-Free Simple Low-Dissipation AUSM-Family Scheme for All Speeds, Kitamura and Shima 2011
// https://arc.aiaa.org/doi/pdf/10.2514/1.J050905
// Towards shock-stable and accurate hypersonic heating computations: A new pressure flux for AUSM-family schemes, Kitamura and Shima 2013
// https://www.sciencedirect.com/science/article/pii/S0021999113001769
const SLAUFluxCode = (version) => fluxShaderCode(/* wgsl */`
  let a_L = sqrt(uni.gamma * p_L / max(rho_L, 1e-10));
  let a_R = sqrt(uni.gamma * p_R / max(rho_R, 1e-10));
  let a_interface = (a_L + a_R) * 0.5;
  let M_L = u_L / a_interface;
  let M_R = u_R / a_interface;

  let Uarc_unclamped = sqrt(0.5 * (dot(L.yz, L.yz) + dot(R.yz, R.yz)));
  let Marc = min(1.0, Uarc_unclamped / a_interface); // eq 2.3e
  let X = (1 - Marc) * (1 - Marc); // eq 2.3d

  let M_LR = vec2f(M_L, M_R);

  // precompute the M2 components for both L and R
  let M_LRplusminus1 = vec2f(M_L + 1.0, M_R - 1.0);
  let M_LR1sq = 0.5 * M_LRplusminus1 * M_LRplusminus1;
  let plusOrMinus = vec2f(1.0, -1.0);
  let is_super = step(vec2f(1.0), abs(M_LR));

  let f_p_plusminus = saturate(0.5 * mix(
    M_LR1sq * (2 - plusOrMinus * M_LR),
    1 + plusOrMinus * sign(M_LR),
    is_super
  ));

  let f_p_plus = f_p_plusminus.x;
  let f_p_minus = f_p_plusminus.y;
  let P_interface = 0.5 * ((f_p_plus - f_p_minus) * (p_L - p_R) + ${version == 2
    ? "(p_L + p_R) + (Uarc_unclamped * (f_p_plus + f_p_minus - 1) * (rho_L + rho_R) * a_interface)); // eq 3.4 SLAU2"
    : "(1.0 + (1 - X) * (f_p_plus + f_p_minus - 1)) * (p_L + p_R)); // eq 2.3c SLAU original"
  }

  let delta_p = p_R - p_L;
  let ubar_n = (rho_L * abs(u_L) + rho_R * abs(u_R)) / (rho_L + rho_R); // eq 2.3k
  let g = saturate(-M_L) * saturate(M_R); // eq 2.3l
  let ubar_n_plus = mix(ubar_n, abs(u_L), g);
  let ubar_n_minus = mix(ubar_n, abs(u_R), g);
  let mdot = 0.5 * (rho_L * (u_L + ubar_n_plus) + rho_R * (u_R - ubar_n_minus) - X / a_interface * delta_p); // eq 2.3i
`);
const SLAUFluxShaderCode = SLAUFluxCode(1);
const SLAU2FluxShaderCode = SLAUFluxCode(2);

// compute residuals from fluxes and integrate in time using TVD RK3, run for each cell inside domain
// L(Q) = dQ/dt = -1/area * (F_right - F_left + G_up - G_down)
// every stage has the form Q_out = a * Qn + b * (Qk + dt * L(Qk))
// Q1   =                  Qn + dt * L(Qn)
// Q2   = 3/4 * Qn + 1/4 * (Q1 + dt * L(Q1))
// Qn+1 = 1/3 * Qn + 2/3 * (Q2 + dt * L(Q2))
// cells don't depend on each other here, so stateK and state can be overwritten in place
const rk3Stages = [
  { source: "Qn", update: "stateK[index] = Qn + dt * residual;" },
  { source: "Qk", update: "stateK[index] = 0.75 * Qn + 0.25 * (Qk + dt * residual);" },
  { source: "Qk", update: "state[index] = 1.0 / 3.0 * Qn + 2.0 / 3.0 * (Qk + dt * residual);" },
];
const integrationShaderCode = ({ source, update }) => /* wgsl */`
${uni.uniformStruct}
${cellIndexCode}

@group(0) @binding(0) var<uniform> uni: Uniforms;
@group(0) @binding(1) var<uniform> maxWaveSpeed: u32;
@group(0) @binding(2) var gridArea: texture_2d<f32>; // rg32float
@group(0) @binding(3) var<storage, read> fluxX: array<vec4f>;
@group(0) @binding(4) var<storage, read> fluxY: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> state: array<vec4f>;  // Qn
@group(0) @binding(6) var<storage, read_write> stateK: array<vec4f>; // Q1, Q2

override WG_X: u32;
override WG_Y: u32;

@compute @workgroup_size(WG_X, WG_Y)
fn main(
  @builtin(global_invocation_id) gid: vec3u
) {
  if (any(gid.xy >= vec2u(uni.simDomain))) { return; } // only update interior cells
  let dt = min(uni.maxdt, uni.cflFactor / bitcast<f32>(maxWaveSpeed));
  let area = textureLoad(gridArea, gid.xy, 0).xy;
  let faceIndex = gid.x + gid.y * STRIDE;
  // fluxes are already multiplied by face length
  var residual = -(fluxX[faceIndex + 1] - fluxX[faceIndex] + fluxY[faceIndex + STRIDE] - fluxY[faceIndex]) / area.x;

  let index = cellIndex(vec2i(gid.xy));
  let Qn = state[index];
  let Qk = stateK[index];
  if (area.y > 0.0) {
    // body of revolution: pressure on the two sides of the slice pushes away from the axis, balances the larger area of the outer faces
    let Q = ${source};
    let p = max(1e-7, (Q.w - 0.5 * dot(Q.yz, Q.yz) / Q.x) * (uni.gamma - 1.0));
    residual.z += p * area.y / area.x;
  }
  ${update}
}
`;

// find the largest wave speed / cell size in the grid for a stable time step, run every few steps
// Full reduction in 1 dispatch, each invocation handles 1 cell (more if there are fewer workgroups)
// https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf
// maxWaveSpeed must be cleared by a separate dispatch before this, workgroups run in no particular order so it can't be done in here
// read as let dt = uni.cflFactor / bitcast<f32>(maxWaveSpeed);
const clearMaxWaveSpeedShaderCode = /* wgsl */`
@group(0) @binding(0) var<storage, read_write> maxWaveSpeed: atomic<u32>;

@compute @workgroup_size(1)
fn main() {
  atomicStore(&maxWaveSpeed, 0u);
}
`;
const cflReductionShaderCode = /* wgsl */`
${uni.uniformStruct}
${cellIndexCode}

@group(0) @binding(0) var<uniform> uni: Uniforms;
@group(0) @binding(1) var<storage, read> state: array<vec4f>;
@group(0) @binding(2) var faceNormals: texture_2d<f32>; // rgba32float
@group(0) @binding(3) var gridArea: texture_2d<f32>;    // rg32float
@group(0) @binding(4) var<storage, read_write> maxWaveSpeed: atomic<u32>;

const blockSize = 256u;
var<workgroup> wgShared: array<f32, blockSize>;

fn waveSpeed(cell: vec2u) -> f32 {
  let Q = state[cellIndex(vec2i(cell))];
  let velocity = Q.yz / Q.x;
  let pressure = max(1e-7, (Q.w - 0.5 * Q.x * dot(velocity, velocity)) * (uni.gamma - 1.0)); // same floor as fluxes, avoids NaN dt
  let a = sqrt(uni.gamma * pressure / Q.x);

  let normals = textureLoad(faceNormals, cell, 0);
  let normalsRight = textureLoad(faceNormals, cell + vec2u(1, 0), 0);
  let normalsUp = textureLoad(faceNormals, cell + vec2u(0, 1), 0);
  let perimeter = length(normals.xy) + length(normals.zw) + length(normalsRight.xy) + length(normalsUp.zw);
  return (length(velocity) + a) * perimeter / (2.0 * textureLoad(gridArea, cell, 0).x);
}

@compute @workgroup_size(blockSize)
fn main(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
  @builtin(num_workgroups) nwg: vec3u
) {
  let lidx = lid.x;
  let simDomain = vec2u(uni.simDomain);
  var acc = 0.0;
  for (var i = gid.x; i < simDomain.x * simDomain.y; i += blockSize * nwg.x) {
    acc = max(acc, waveSpeed(vec2u(i % simDomain.x, i / simDomain.x)));
  }
  wgShared[lidx] = acc;

  workgroupBarrier();

  // parallel reduction to find max CFL value
  for (var s = blockSize / 2u; s > 0u; s >>= 1u) {
    if (lidx < s) {
      wgShared[lidx] = max(wgShared[lidx], wgShared[lidx + s]);
    }
    workgroupBarrier();
  }
  if (lidx == 0u) {
    atomicMax(&maxWaveSpeed, bitcast<u32>(wgShared[0]));
  }
}
`;

// visualization shader, run for each cell and the first layer of ghost cells, which are needed for interpolating across connected edges
// read state and other variables to calculate color based on display mode
// run once per frame after state update
const visualizationShaderCode = /* wgsl */`
${uni.uniformStruct}
${cellIndexCode}

@group(0) @binding(0) var<uniform> uni: Uniforms;
@group(0) @binding(1) var<storage, read> state: array<vec4f>;
@group(0) @binding(2) var gridPoints: texture_2d<f32>; // rg32float
@group(0) @binding(3) var vis: texture_storage_2d<rgba8unorm, write>;

override WG_X: u32;
override WG_Y: u32;

fn colorMapBRYW(value: f32) -> vec4f {
  return vec4f(value, value - 1.0, saturate(1.0 - value) + saturate(2.0 * (value - 1.0) / value - 1.0), value / (value + uni.contourCompression)); // atan(value) / 1.5708);//
  // return vec4f(saturate(value), saturate(abs(value) - 1.0), mix(saturate(-value), saturate(2.0 * (value - 1.0) / value - 1.0), f32(value > 0.0)), value / (value + uni.contourCompression)); // atan(value) / 1.5708);//
  // return vec4f(
  //   smoothstep(0.0, 1.0, value),
  //   smoothstep(1.0, 2.0, value),
  //   smoothstep(1.0, 0.0, value) + smoothstep(0.0, 1.0, 2.0 * (value - 1.0) / value - 1.0),
  //   value / (value + uni.contourCompression)
  // );
}

@compute @workgroup_size(WG_X, WG_Y)
fn main(
  @builtin(global_invocation_id) gid: vec3u
) {
  let simDomain = vec2i(uni.simDomain);
  let cell = vec2i(gid.xy) - GHOST;
  if (any(cell < vec2i(-1)) || any(cell > simDomain)) { return; }
  let index = cellIndex(cell);

  let state0 = state[index];
  let rho = state0.x;
  let inVelMag = length(uni.inflowV);
  let velocity = state0.yz / rho;
  let pressure = max(1e-7, (state0.w - 0.5 * rho * dot(velocity, velocity)) * (uni.gamma - 1.0)); // same floor as fluxes, avoids NaN dt
  let temperature = pressure / rho;
  let inTemp = uni.inPressure / uni.inRho;
  let a = sqrt(uni.gamma * temperature);
  let speed = length(velocity);

  var color: vec4f;

  if (uni.simDisplayMode <= 1) {
    // schlieren and vorticity

    // gradient of density for numerical schlieren
    let stateLeft = state[index - 1];
    let stateRight = state[index + 1];
    let stateDown = state[index - STRIDE];
    let stateUp = state[index + STRIDE];

    if (uni.simDisplayMode == 0) {
      // numerical schlieren
      let gradX = (stateRight.x - stateLeft.x);
      let gradY = (stateUp.x - stateDown.x);
      let gradMag = length(vec2f(gradX, gradY));
      color = vec4f(exp(-gradMag * 2.0));
    } else {
      // vorticity
      // central differences along the grid directions (xi around object, eta outward), then transformed to x and y
      let vel_xi  = stateRight.yz / stateRight.x - stateLeft.yz / stateLeft.x;
      let vel_eta = stateUp.yz / stateUp.x - stateDown.yz / stateDown.x;
      let vtx = clamp(cell, vec2i(0), simDomain - 1);
      let vtx00 = textureLoad(gridPoints, vtx, 0).xy;
      let vtx10 = textureLoad(gridPoints, vtx + vec2i(1, 0), 0).xy;
      let vtx01 = textureLoad(gridPoints, vtx + vec2i(0, 1), 0).xy;
      let vtx11 = textureLoad(gridPoints, vtx + vec2i(1, 1), 0).xy;
      let xy_xi  = 0.5 * (vtx10 + vtx11 - vtx00 - vtx01);
      let xy_eta = 0.5 * (vtx01 + vtx11 - vtx00 - vtx10);
      let jac = xy_xi.x * xy_eta.y - xy_xi.y * xy_eta.x;
      // dv/dx - du/dy, multiplied by sqrt(area) to keep the velocity change per cell scale used for coloring
      let vorticity = (dot(vel_xi, xy_eta) - dot(vel_eta, xy_xi)) * sign(jac) / sqrt(abs(jac));
      color = vec4f(colorMapBRYW(vorticity * 0.5 + 0.5));
    }
    textureStore(vis, gid.xy, color);
    return;
  } else if (uni.simDisplayMode == 7) {
    // let velND = abs(velocity) - inVelMag; // non-dimensionalize velocity by inflow velocity for visualization
    // textureStore(vis, gid.xy, vec4f(velND.x, velND.y, 0.0, speed / (speed + uni.contourCompression)));
    // relative velocity
    let vRelAbs = abs(velocity - uni.inflowV) * uni.visMultiplier;
    let adjSpeed = speed * uni.visMultiplier;
    let velocityRGB = vec3f(vRelAbs, velocity.y) / (vec3f(vRelAbs, abs(velocity.y)) + 1);
    textureStore(vis, gid.xy, vec4f(velocityRGB, adjSpeed / (adjSpeed + uni.contourCompression)));
    return;
  }
  var localValue: f32;
  var freeStreamValue: f32;
  switch (u32(uni.simDisplayMode)) {
    case 2: {
      localValue = rho;
      freeStreamValue = uni.inRho;
    }
    case 3: {
      localValue = temperature;
      freeStreamValue = inTemp;
    }
    case 4: {
      localValue = pressure;
      freeStreamValue = uni.inPressure;
    }
    case 5,6: {
      localValue = speed / a;
      freeStreamValue = select(0.5, inVelMag / sqrt(uni.gamma * inTemp), uni.simDisplayMode == 6);
    }
    case 8: {
      localValue = log(pressure / pow(rho, uni.gamma));
      freeStreamValue = log(uni.inPressure / pow(uni.inRho, uni.gamma));
    }
    case 9: {
      let mach = speed / a;
      let inMach = inVelMag / sqrt(uni.gamma * inTemp);
      let totalPressure = pressure * pow(1.0 + 0.5 * (uni.gamma - 1.0) * mach * mach, uni.gamma / (uni.gamma - 1.0));
      let totalPressureInf = uni.inPressure * pow(1.0 + 0.5 * (uni.gamma - 1.0) * inMach * inMach, uni.gamma / (uni.gamma - 1.0));
      localValue = totalPressure;
      freeStreamValue = totalPressureInf;
    }
    default: {
      localValue = rho;
      freeStreamValue = uni.inRho;
    }
  }
  textureStore(vis, gid.xy, colorMapBRYW(((localValue - freeStreamValue) * uni.visMultiplier) / (freeStreamValue * 2) + 0.5));
  // textureStore(vis, gid.xy, colorMapBRYW((localValue - freeStreamValue) * uni.visMultiplier));
}
`;