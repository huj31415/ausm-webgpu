
// calculate forces on aerofoil by integrating pressure along surface, run for the object boundary once per frame or at graph update rate
// calculate pressure * area for each boundary segment and store in buffer for reduction
// currently uses cell center pressures, todo: use pressure splitting to get boundary face pressures
// calculate cross sectional area using unit velocity vector and max/min vertex positions
// d^2 = (u x v) dot (u x v) / (v dot v) = u dot u - (u dot v)^2 / (v dot v)
const forceCalcShaderCode = /* wgsl */`
${uni.uniformStruct}
${cellIndexCode}

@group(0) @binding(0) var<uniform> uni: Uniforms;
@group(0) @binding(1) var<storage, read> state: array<vec4f>;
@group(0) @binding(2) var faceNormals: texture_2d<f32>; // rgba32float
@group(0) @binding(3) var<storage, read_write> forceValues: array<vec2f>;

override WG_X: u32;
override WG_Y: u32;

@compute @workgroup_size(16, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3u,
) {
  let idx = gid.x;
  let simDomain = vec2u(uni.simDomain);
  if (idx >= simDomain.x) {
    return;
  }
  
  if (f32(idx) < uni.wallRange.x || f32(idx) >= uni.wallRange.y) { // C-grid seam
    forceValues[idx] = vec2f(0.0);
    return;
  }

  let state0 = state[cellIndex(vec2i(i32(idx), 0))];
  let rho = state0.x;
  let velocity = state0.yz / rho;
  let pressure = (state0.w - 0.5 * rho * dot(velocity, velocity)) * (uni.gamma - 1.0);

  // normal points away from object and has the length of the face, force is pressure * area * inward normal
  forceValues[idx] = -pressure * textureLoad(faceNormals, vec2u(idx, 0), 0).zw;
}
`;

// integrate aero force vectors to calculate total force vector and store in output buffer for force vector plot
// dispatch 1 workgroup
// calculate magnitude, C_l and C_d and store each in ring buffers for graphing, can also be done in graphing shader
const forceIntegrationShaderCode = /* wgsl */`
${uni.uniformStruct}
${graphUni.uniformStruct}

@group(0) @binding(0) var<uniform> uni: Uniforms;
@group(0) @binding(1) var<uniform> graphUni: GraphUniforms;
@group(0) @binding(2) var<storage, read> forceValues: array<vec2f>;
@group(0) @binding(3) var<storage, read_write> ring: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> currentForce: vec2f;

override WG_X: u32;
override WG_Y: u32;

const blockSize = 256u;
var<workgroup> wgShared: array<vec2f, blockSize>;

@compute @workgroup_size(blockSize)
fn main(
  @builtin(local_invocation_id) lid: vec3u
) {
  let writeIdx = u32(graphUni.writeHead);

  let lidx = lid.x;
  var i = lidx;
  var acc = vec2f(0.0);
  let arraySize = u32(uni.simDomain.x);
  while (i < arraySize) {
    acc += forceValues[i];
    i += blockSize;
  }
  wgShared[lidx] = acc;

  workgroupBarrier();

  // parallel reduction to integrate force
  for (var s = blockSize / 2u; s > 0u; s >>= 1u) {
    if (lidx < s) {
      wgShared[lidx] += wgShared[lidx + s];
    }
    workgroupBarrier();
  }
  if (lidx == 0u) {
    // Cl and Cd should have the same scale factor when graphing
    let totalForce = wgShared[0];
    currentForce = totalForce;
    // clamped to avoid NaN when there is no inflow yet
    let vNorm = uni.inflowV / max(length(uni.inflowV), 1e-6);
    let invQ = 1 / max(0.5 * uni.inRho * dot(uni.inflowV, uni.inflowV) * graphUni.refLength, 1e-6);
    let Cl = dot(totalForce, vec2f(-vNorm.y, vNorm.x)) * invQ;
    let Cd = dot(totalForce, vNorm) * invQ;
    ring[writeIdx] = vec4f(
      length(totalForce) * sign(dot(totalForce, vNorm)),
      Cl,
      Cd,
      Cl / Cd
    );
  }
}
`;

const lineGraphRenderShaderCode = /* wgsl */`
${graphUni.uniformStruct}

@group(0) @binding(0) var<uniform> graphUni: GraphUniforms;
@group(0) @binding(1) var<storage, read> data: array<vec4f>;

struct VertexOut {
  @builtin(position) position: vec4f,
  @location(0) fragCoord: vec2f,
  @location(1) @interpolate(flat) iIdx: u32,
};

const lineColors = array<vec4f, 4>(
  vec4f(1.0), // forceMag - white
  vec4f(0.2, 0.9, 0.4, 1.0), // Cl - green
  vec4f(0.9, 0.3, 0.2, 1.0), // Cd - red
  vec4f(0.3, 0.6, 1.0, 1.0), // Cl/Cd - blue
);

@vertex
fn vs(
  @builtin(vertex_index) vIdx: u32,
  @builtin(instance_index) iIdx: u32
) -> VertexOut {
  // use data to draw triangle strip from bottom of the graph to data point height
  // store the relative data point height for coloring
  // vertex order for area graph: (0,0) -> (0, data[0]) -> (1,0) -> (1, data[1]) -> ...
  // for thick line graph: (0, data[0] - thickness) -> (0, data[0]) -> (1, data[1] - thickness) -> ...
  // need to correct for normal to avoid line thickness decreasing at high slopes

  let idx = vIdx / 2u;
  let dataValue = data[(idx + u32(graphUni.writeHead)) % u32(graphUni.nPoints)][iIdx] / graphUni.maxF;
  let thickness = 0.02;
  let isOdd = (vIdx & 1u) == 1;
  let pos = vec2f(f32(idx) / (graphUni.nPoints - 1.0) * 2.0 - 1.0, select(dataValue, dataValue + thickness, isOdd));
  return VertexOut(
    vec4f(pos, 0.0, 1.0),
    pos,
    iIdx
  );
}

@fragment
fn fs(vtx: VertexOut) -> @location(0) vec4f {
  return lineColors[vtx.iIdx];// * (vtx.fragCoord.y + 1.0) * 0.5;
}
`;