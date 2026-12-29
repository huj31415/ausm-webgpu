// error measurements for the validation graph, run after the fluxes have been calculated for the current state
// step 1: sum over each row of cells, one workgroup per row
const validationRowShaderCode = /* wgsl */`
${uni.uniformStruct}
${cellIndexCode}

@group(0) @binding(0) var<uniform> uni: Uniforms;
@group(0) @binding(1) var<storage, read> state: array<vec4f>;
@group(0) @binding(2) var<storage, read> fluxX: array<vec4f>;
@group(0) @binding(3) var<storage, read> fluxY: array<vec4f>;
@group(0) @binding(4) var gridArea: texture_2d<f32>; // rg32float
@group(0) @binding(5) var<storage, read_write> rows: array<vec4f>; // (drho/dt)^2 * area, enthalpy error * area, max enthalpy error, area

const blockSize = 256u;
var<workgroup> wgShared: array<vec4f, blockSize>;

fn combine(a: vec4f, b: vec4f) -> vec4f {
  return vec4f(a.xy + b.xy, max(a.z, b.z), a.w + b.w);
}

@compute @workgroup_size(blockSize)
fn main(
  @builtin(local_invocation_id) lid: vec3u,
  @builtin(workgroup_id) wid: vec3u
) {
  let y = wid.x;
  let gammaRatio = uni.gamma / (uni.gamma - 1.0);
  let H_inf = gammaRatio * uni.inPressure / uni.inRho + 0.5 * dot(uni.inflowV, uni.inflowV);

  var acc = vec4f(0.0);
  for (var x = lid.x; x < u32(uni.simDomain.x); x += blockSize) {
    let Q = state[cellIndex(vec2i(vec2u(x, y)))];
    let kineticEnergy = 0.5 * dot(Q.yz, Q.yz) / Q.x;
    let p = (Q.w - kineticEnergy) * (uni.gamma - 1.0);
    let H = gammaRatio * p / Q.x + kineticEnergy / Q.x;
    let enthalpyError = abs(H / H_inf - 1.0);

    let area = textureLoad(gridArea, vec2u(x, y), 0).x;
    let faceIndex = x + y * STRIDE;
    let netMassFlux = fluxX[faceIndex + 1].x - fluxX[faceIndex].x + fluxY[faceIndex + STRIDE].x - fluxY[faceIndex].x;

    acc = combine(acc, vec4f(netMassFlux * netMassFlux / area, enthalpyError * area, enthalpyError, area));
  }
  wgShared[lid.x] = acc;
  workgroupBarrier();

  for (var s = blockSize / 2u; s > 0u; s >>= 1u) {
    if (lid.x < s) {
      wgShared[lid.x] = combine(wgShared[lid.x], wgShared[lid.x + s]);
    }
    workgroupBarrier();
  }
  if (lid.x == 0u) {
    rows[y] = wgShared[0];
  }
}
`;

// step 2: combine rows and measure pressure, force, and leakage along the object surface
// fast enough to do in a single invocation since it only runs about 10 times per second
const validationSumShaderCode = /* wgsl */`
${uni.uniformStruct}
${cellIndexCode}

struct Metrics {
  residual: f32,      // area weighted RMS of drho/dt
  enthalpyError: f32, // area weighted mean of |H / H_inf - 1|
  maxEnthalpyError: f32,
  wallMassFlux: f32,  // sum of |mass flux| through the object surface
  maxWallPressure: f32,
  forceX: f32,
  forceY: f32,
  leftMassFlux: f32,  // through the left edge of the grid, inflow of the rocket nozzle
  leftMomentumFlux: f32,
};

@group(0) @binding(0) var<uniform> uni: Uniforms;
@group(0) @binding(1) var<storage, read> state: array<vec4f>;
@group(0) @binding(2) var<storage, read> fluxY: array<vec4f>;
@group(0) @binding(3) var faceNormals: texture_2d<f32>; // rgba32float
@group(0) @binding(4) var<storage, read> rows: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> metrics: Metrics;
@group(0) @binding(6) var<storage, read> fluxX: array<vec4f>;

@compute @workgroup_size(1)
fn main() {
  var total = vec4f(0.0);
  var leftFlux = vec2f(0.0);
  for (var y = 0u; y < u32(uni.simDomain.y); y++) {
    total = vec4f(total.xy + rows[y].xy, max(total.z, rows[y].z), total.w + rows[y].w);
    leftFlux += fluxX[y * STRIDE].xy;
  }

  var wallMassFlux = 0.0;
  var maxWallPressure = 0.0;
  var force = vec2f(0.0);
  for (var x = u32(uni.wallRange.x); x < u32(uni.wallRange.y); x++) {
    let Q = state[cellIndex(vec2i(vec2u(x, 0)))];
    let p = (Q.w - 0.5 * dot(Q.yz, Q.yz) / Q.x) * (uni.gamma - 1.0);
    maxWallPressure = max(maxWallPressure, p);
    force -= p * textureLoad(faceNormals, vec2u(x, 0), 0).zw;
    wallMassFlux += abs(fluxY[x].x); // y = 0 faces
  }

  metrics = Metrics(sqrt(total.x / total.w), total.y / total.w, total.z, wallMassFlux, maxWallPressure, force.x, force.y, leftFlux.x, leftFlux.y);
}
`;
