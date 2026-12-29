
let adapter, device;
let gpuInfo = false;
let rafId, perfIntId;

async function main() {

  if (device) device.destroy();

  adapter = await navigator.gpu?.requestAdapter();

  if (!adapter) {
    alert("Browser does not support WebGPU");
    document.body.textContent = "WebGPU is not supported in this browser.";
    return;
  }

  const maxComputeInvocationsPerWorkgroup = adapter.limits.maxComputeInvocationsPerWorkgroup;
  const maxBufferSize = adapter.limits.maxBufferSize;
  const maxStorageBufferBindingSize = adapter.limits.maxStorageBufferBindingSize;

  // compute workgroup size 32^2 = 1024 threads if maxComputeInvocationsPerWorkgroup >= 1024, otherwise 16^2 = 256 threads
  // const largeWg = maxComputeInvocationsPerWorkgroup >= 1024;
  // seems like smaller workgroups are faster
  const [wg_x, wg_y] = [16, 16]; //largeWg ? [32, 32] : [16, 16];

  if (!gpuInfo) {
    gui.addGroup("deviceInfo", "Device info", `
<pre>maxComputeInvocationsPerWorkgroup: ${maxComputeInvocationsPerWorkgroup}
workgroup: [${wg_x}, ${wg_y}]
maxBufferSize: ${maxBufferSize}
maxStorageBufferBindingSize: ${maxStorageBufferBindingSize}
</pre>
    `);
    gpuInfo = true;
  }


  device = await adapter.requestDevice({
    requiredFeatures: [
      ...(adapter.features.has("timestamp-query") ? ["timestamp-query"] : []),
    ],
    requiredLimits: {
      maxComputeInvocationsPerWorkgroup: maxComputeInvocationsPerWorkgroup,
      maxBufferSize: maxBufferSize,
      maxStorageBufferBindingSize: maxStorageBufferBindingSize,
    }
  });
  device.addEventListener('uncapturederror', event => {
    const msg = event.error.message;
    if (msg.includes("max buffer size limit"))
      alert(`Max buffer size exceeded. Reduce the simulation domain size to decrease buffer size`);
    else {
      // alert(msg);
    }
    cancelAnimationFrame(rafId);
    return;
  });

  // restart if device crashes
  device.lost.then((info) => {
    if (info.reason != "destroyed") {
      // hardReset();
      console.warn("WebGPU device lost, reinitializing.");
    }
  });

  const context = canvas.getContext("webgpu");
  const swapChainFormat = navigator.gpu.getPreferredCanvasFormat();
  context.configure({
    device: device,
    format: swapChainFormat,
  });

  const colorbarCtx = colorbar.getContext("2d");

  const new2dTexture = (name, size, format, copy = false, storage = true) => device.createTexture({
    size: size,
    dimension: "2d",
    format: format,
    usage: GPUTextureUsage.TEXTURE_BINDING | (copy ? GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC : 0) | (storage ? GPUTextureUsage.STORAGE_BINDING : 0),
    label: `${name} texture`
  });

  storage.gridPoints0 = new2dTexture("gridPoints0", gridVertexCount, `rg32float`, true);
  storage.gridPoints1 = new2dTexture("gridPoints1", gridVertexCount, `rg32float`, true);
  storage.gridArea = new2dTexture("gridArea", simulationDomain, `rg32float`);
  storage.faceNormals = new2dTexture("faceNormals", gridVertexCount, `rgba32float`);
  storage.vis = new2dTexture("visualization", totalCellCount, `rgba8unorm`);

  const newStorageBuffer = (name, size, usage = 0) => device.createBuffer({
    size: size,
    usage: GPUBufferUsage.STORAGE | usage,
    label: `${name} buffer`
  });

  // vec4f per cell including ghost cells, state is Qn and stateK holds the intermediate RK stages
  const cellBufferSize = totalCellCount[0] * totalCellCount[1] * 16;
  storage.state = newStorageBuffer("state", cellBufferSize, GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
  storage.stateK = newStorageBuffer("stateK", cellBufferSize);
  storage.fluxX = newStorageBuffer("fluxX", cellBufferSize);
  storage.fluxY = newStorageBuffer("fluxY", cellBufferSize);
  storage.ghostCells = newStorageBuffer("ghostCells", ghostCellData.byteLength, GPUBufferUsage.COPY_DST);

  const validationMetricsSize = 9 * 4;
  storage.validationRows = newStorageBuffer("validationRows", simulationDomain[1] * 16);
  storage.validationMetrics = newStorageBuffer("validationMetrics", validationMetricsSize, GPUBufferUsage.COPY_SRC);

  storage.maxWaveSpeed = device.createBuffer({
    size: 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.UNIFORM,
    label: "maxWaveSpeed buffer"
  });

  storage.forceValues = device.createBuffer({
    size: simulationDomain[0] * 4 * 2, // vec2f per boundary segment
    usage: GPUBufferUsage.STORAGE,
    label: "forceValues buffer"
  });
  storage.ringBuffer = device.createBuffer({
    size: graphPoints * 4 * 4, // vec4f
    usage: GPUBufferUsage.STORAGE,
    label: "forceRingBuffer buffer"
  });
  storage.forceVector = device.createBuffer({
    size: 8, // single vec2f
    usage: GPUBufferUsage.STORAGE,
    label: "forceVector buffer"
  });
  const textureViews = Object.fromEntries(
    Object.entries(storage).filter(([key, value]) => value instanceof GPUTexture).map(([key, texture]) => [key, texture.createView()])
  );

  const uniformBuffer = uni.createBuffer(device);
  const graphUniformBuffer = graphUni.createBuffer(device);

  // only pass the constants that the shader declares, others cause an error
  const shaderConstants = Object.entries({ WG_X: wg_x, WG_Y: wg_y, STRIDE: totalCellCount[0] });
  const newComputePipeline = (shaderCode, name, layout = "auto") =>
    device.createComputePipeline({
      layout: layout,
      compute: {
        module: device.createShaderModule({
          code: shaderCode,
          label: `${name} compute module`
        }),
        constants: Object.fromEntries(shaderConstants.filter(([constant]) => shaderCode.includes(`override ${constant}:`))),
        entryPoint: 'main'
      },
      label: `${name} compute pipeline`
    });

  const gridInterpolationComputePipeline = newComputePipeline(gridInterpolationShaderCode, "grid interpolation");
  const gridInterpolationBindGroup = device.createBindGroup({
    layout: gridInterpolationComputePipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: uniformBuffer } },
      { binding: 1, resource: textureViews.gridPoints0 },
      { binding: 2, resource: textureViews.gridPoints1 },
    ],
    label: "grid interpolation compute bind group"
  });

  const gridEllipticPoissonComputePipeline = newComputePipeline(gridEllipticPoissonShaderCode, "grid elliptic poisson");
  const gridEllipticPoissonBindGroup = (texInView, texOutView) => device.createBindGroup({
    layout: gridEllipticPoissonComputePipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: uniformBuffer } },
      { binding: 1, resource: texInView },
      { binding: 2, resource: texOutView },
    ],
    label: "grid elliptic poisson compute bind group"
  });
  const gridEllipticPoissonBindGroups = [
    gridEllipticPoissonBindGroup(textureViews.gridPoints1, textureViews.gridPoints0),
    gridEllipticPoissonBindGroup(textureViews.gridPoints0, textureViews.gridPoints1),
  ];

  const gridFinalizeComputePipeline = newComputePipeline(gridFinalizeShaderCode, "grid finalize");
  const gridFinalizeBindGroup = device.createBindGroup({
    layout: gridFinalizeComputePipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: uniformBuffer } },
      { binding: 1, resource: textureViews.gridPoints0 },
      { binding: 2, resource: textureViews.gridArea },
      { binding: 3, resource: textureViews.faceNormals },
    ],
    label: "grid finalize compute bind group"
  });

  const prepareStateComputePipeline = newComputePipeline(prepareStateShaderCode, "prepare state");
  const prepareStateBindGroup = device.createBindGroup({
    layout: prepareStateComputePipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: uniformBuffer } },
      { binding: 1, resource: { buffer: storage.state } },
    ],
    label: "prepare state compute bind group"
  });

  const ghostCellComputePipeline = newComputePipeline(ghostCellShaderCode, "ghost cell");
  const ghostCellBindGroup = (stateBuffer) => device.createBindGroup({
    layout: ghostCellComputePipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: uniformBuffer } },
      { binding: 1, resource: { buffer: storage.ghostCells } },
      { binding: 2, resource: textureViews.faceNormals },
      { binding: 3, resource: { buffer: stateBuffer } },
    ],
    label: "ghost cell compute bind group"
  });

  // shared by all solvers so that they can use the same bind groups
  const fluxBindGroupLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "unfilterable-float" } }, // face normals
      { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } }, // state
      { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } }, // flux x
      { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } }, // flux y
    ],
  });
  const fluxPipelineLayout = device.createPipelineLayout({
    bindGroupLayouts: [ fluxBindGroupLayout ],
  });
  const fluxPipelines = Object.freeze({
    "SLAU2": newComputePipeline(SLAU2FluxShaderCode, "SLAU2 flux", fluxPipelineLayout),
    "SLAU": newComputePipeline(SLAUFluxShaderCode, "SLAU flux", fluxPipelineLayout),
    "AUSM+-up": newComputePipeline(AUSMupFluxShaderCode, "AUSM+-up flux", fluxPipelineLayout),
  });
  let fluxComputePipeline = fluxPipelines[gui.io.solver.value];
  const fluxBindGroup = (stateBuffer) => device.createBindGroup({
    layout: fluxBindGroupLayout,
    entries: [
      { binding: 0, resource: { buffer: uniformBuffer } },
      { binding: 1, resource: textureViews.faceNormals },
      { binding: 2, resource: { buffer: stateBuffer } },
      { binding: 3, resource: { buffer: storage.fluxX } },
      { binding: 4, resource: { buffer: storage.fluxY } },
    ],
    label: "flux compute bind group"
  });

  // TVD RK3 stages: fill in ghost cells -> compute fluxes -> integrate, all in place
  // Qn -> Q1, Q1 -> Q2, Q2 -> Qn+1
  const rkStages = [storage.state, storage.stateK, storage.stateK].map((stateBuffer, i) => {
    const integrationPipeline = newComputePipeline(integrationShaderCode(rk3Stages[i]), `integration stage ${i + 1}`);
    return {
      ghostCellBindGroup: ghostCellBindGroup(stateBuffer),
      fluxBindGroup: fluxBindGroup(stateBuffer),
      integrationPipeline,
      integrationBindGroup: device.createBindGroup({
        layout: integrationPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uniformBuffer } },
          { binding: 1, resource: { buffer: storage.maxWaveSpeed } },
          { binding: 2, resource: textureViews.gridArea },
          { binding: 3, resource: { buffer: storage.fluxX } },
          { binding: 4, resource: { buffer: storage.fluxY } },
          { binding: 5, resource: { buffer: storage.state } },
          { binding: 6, resource: { buffer: storage.stateK } },
        ],
        label: `integration stage ${i + 1} compute bind group`
      }),
    };
  });

  const visualizationComputePipeline = newComputePipeline(visualizationShaderCode, "visualization");
  const visualizationBindGroup = device.createBindGroup({
    layout: visualizationComputePipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: uniformBuffer } },
      { binding: 1, resource: { buffer: storage.state } },
      { binding: 2, resource: textureViews.gridPoints0 },
      { binding: 3, resource: textureViews.vis },
    ],
    label: "visualization compute bind group"
  });

  const clearMaxWaveSpeedComputePipeline = newComputePipeline(clearMaxWaveSpeedShaderCode, "clear max wave speed");
  const clearMaxWaveSpeedBindGroup = device.createBindGroup({
    layout: clearMaxWaveSpeedComputePipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: storage.maxWaveSpeed } },
    ],
    label: "clear max wave speed compute bind group"
  });
  const cflReductionComputePipeline = newComputePipeline(cflReductionShaderCode, "CFL reduction");
  const cflReductionBindGroup = device.createBindGroup({
    layout: cflReductionComputePipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: uniformBuffer } },
      { binding: 1, resource: { buffer: storage.state } },
      { binding: 2, resource: textureViews.faceNormals },
      { binding: 3, resource: textureViews.gridArea },
      { binding: 4, resource: { buffer: storage.maxWaveSpeed } },
    ],
    label: "CFL reduction compute bind group"
  });

  const gridSampler = device.createSampler({
    magFilter: "linear",//"nearest",
    minFilter: "linear",//"nearest",
    addressModeU: "clamp-to-edge",
    addressModeV: "clamp-to-edge",
  })

  const renderModule = device.createShaderModule({
    code: renderShaderCode,
    label: "render module"
  });

  const renderBindGroupLayout = device.createBindGroupLayout({
    entries: [
      {
        binding: 0,
        visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
        buffer: {
          type: "uniform",
          hasDynamicOffset: false,
          // minBindingSize: 80,
        },
      },
      {
        binding: 1,
        visibility: GPUShaderStage.VERTEX,
        texture: {
          sampleType: "unfilterable-float",
          viewDimension: "2d",
          multisampled: false,
        },
      },
      {
        binding: 2,
        visibility: GPUShaderStage.FRAGMENT,
        texture: {
          sampleType: "float",
          viewDimension: "2d",
          multisampled: false,
        },
      },
      {
        binding: 3,
        visibility: GPUShaderStage.FRAGMENT,
        sampler: {
          type: "filtering",
        }
      },
    ],
    label: "render bind group layout"
  });
  const renderPipelineLayout = device.createPipelineLayout({
    bindGroupLayouts: [ renderBindGroupLayout ],
  });
  
  const newRenderPipeline = (topology, name = "main", module = renderModule, layout = renderPipelineLayout, consts = {}) =>
    device.createRenderPipeline({
      label: `${topology} ${name} rendering pipeline`,
      layout: layout,
      vertex: { module: module },
      fragment: {
        module: module,
        targets: [{ format: swapChainFormat }],
        constants: consts
      },
      primitive: { topology: topology },
    });
  const renderPipelines = [
    newRenderPipeline("triangle-strip"),
    newRenderPipeline("line-strip"),
    newRenderPipeline("point-list"),
  ]

  const renderBindGroup = device.createBindGroup({
    layout: renderBindGroupLayout,
    entries: [
      { binding: 0, resource: { buffer: uniformBuffer } },
      { binding: 1, resource: textureViews.gridPoints0 },
      { binding: 2, resource: textureViews.vis },
      { binding: 3, resource: gridSampler },
    ],
  });

  const renderPassDescriptor = {
    label: 'render pass',
    colorAttachments: [{
      clearValue: [0.1, 0.1, 0.1, 1],
      loadOp: 'clear',
      storeOp: 'store',
    }]
  };

  // force calculation and graphing
  const forceCalcComputePipeline = newComputePipeline(forceCalcShaderCode, "Force calculation");
  const forceCalcBindGroup = device.createBindGroup({
    layout: forceCalcComputePipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: uniformBuffer } },
      { binding: 1, resource: { buffer: storage.state } },
      { binding: 2, resource: textureViews.faceNormals },
      { binding: 3, resource: { buffer: storage.forceValues } },
    ],
    label: "Force calculation compute bind group"
  });
  const forceIntegrationComputePipeline = newComputePipeline(forceIntegrationShaderCode, "Force integration");
  const forceIntegrationBindGroup = device.createBindGroup({
    layout: forceIntegrationComputePipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: uniformBuffer } },
      { binding: 1, resource: { buffer: graphUniformBuffer } },
      { binding: 2, resource: { buffer: storage.forceValues } },
      { binding: 3, resource: { buffer: storage.ringBuffer } },
      { binding: 4, resource: { buffer: storage.forceVector } },
    ],
    label: "Force integration compute bind group"
  });

  // error measurements for validation
  const validationRowComputePipeline = newComputePipeline(validationRowShaderCode, "validation row");
  const validationRowBindGroup = device.createBindGroup({
    layout: validationRowComputePipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: uniformBuffer } },
      { binding: 1, resource: { buffer: storage.state } },
      { binding: 2, resource: { buffer: storage.fluxX } },
      { binding: 3, resource: { buffer: storage.fluxY } },
      { binding: 4, resource: textureViews.gridArea },
      { binding: 5, resource: { buffer: storage.validationRows } },
    ],
    label: "validation row compute bind group"
  });
  const validationSumComputePipeline = newComputePipeline(validationSumShaderCode, "validation sum");
  const validationSumBindGroup = device.createBindGroup({
    layout: validationSumComputePipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: uniformBuffer } },
      { binding: 1, resource: { buffer: storage.state } },
      { binding: 2, resource: { buffer: storage.fluxY } },
      { binding: 3, resource: textureViews.faceNormals },
      { binding: 4, resource: { buffer: storage.validationRows } },
      { binding: 5, resource: { buffer: storage.validationMetrics } },
      { binding: 6, resource: { buffer: storage.fluxX } },
    ],
    label: "validation sum compute bind group"
  });

  // todo: disable graph update when hidden
  lineGraphCtx.configure({
    device: device,
    format: swapChainFormat,
  });
  const lineGraphRenderModule = device.createShaderModule({
    code: lineGraphRenderShaderCode,
    label: "line graph render module"
  });
  const lineGraphRenderPipeline = newRenderPipeline("triangle-strip", "line graph", lineGraphRenderModule, "auto");
  const lineGraphRenderBindGroup = device.createBindGroup({
    layout: lineGraphRenderPipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: graphUniformBuffer } },
      { binding: 1, resource: { buffer: storage.ringBuffer } },
    ],
    label: "line graph render bind group"
  });
  const lineGraphRenderPassDescriptor = {
    label: 'line graph render pass',
    colorAttachments: [{
      clearValue: [0, 0, 0, 0],
      loadOp: 'load', // clear
      storeOp: 'store',
    }]
  };

  const filterStrength = 20;

  const computeTimingHelper = new TimingHelper(device);
  const renderTimingHelper = new TimingHelper(device);
  const postprocessingTimingHelper = new TimingHelper(device);
  const forceCalcTimingHelper = new TimingHelper(device);
  const graphTimingHelper = new TimingHelper(device);

  const wgDispatchSize = (texSize) => [
    Math.ceil(texSize[0] / wg_x),
    Math.ceil(texSize[1] / wg_y)
  ];
  const gridDispatchSize = wgDispatchSize(gridVertexCount);
  const totalDispatchSize = wgDispatchSize(totalCellCount);
  const simulationDomainDispatchSize = wgDispatchSize(simulationDomain);
  const ghostCellDispatchSize = [Math.ceil(ghostCellData.length / 4 / 64)];

  function dispatch(pass, pipeline, bindGroup, dispatchSize = simulationDomainDispatchSize) {
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(...dispatchSize);
  }

  // find the max wave speed of the latest state for the next dt
  const cflDispatchSize = [Math.ceil(simulationDomain[0] * simulationDomain[1] / 256)];
  function dispatchCFL(pass) {
    dispatch(pass, clearMaxWaveSpeedComputePipeline, clearMaxWaveSpeedBindGroup, [1]);
    dispatch(pass, cflReductionComputePipeline, cflReductionBindGroup, cflDispatchSize);
  }
  function dispatchVis(pass) {
    // ghost cells still belong to the previous step
    dispatch(pass, ghostCellComputePipeline, rkStages[0].ghostCellBindGroup, ghostCellDispatchSize);
    dispatch(pass, visualizationComputePipeline, visualizationBindGroup, totalDispatchSize);
  }

  // measure errors of the latest state, its ghost cells have to be up to date
  function dispatchValidation(pass) {
    dispatch(pass, fluxComputePipeline, rkStages[0].fluxBindGroup, gridDispatchSize);
    dispatch(pass, validationRowComputePipeline, validationRowBindGroup, [simulationDomain[1]]);
    dispatch(pass, validationSumComputePipeline, validationSumBindGroup, [1]);
  }

  function setInflow(speed) {
    const inflowV = [speed * xyAoA[0], speed * xyAoA[1]];
    const rhoE = inPressure / (gamma - 1.0) + 0.5 * speed * speed * inRho;
    uni.values.inflowV.set(inflowV);
    uni.values.inState.set([inRho, inflowV[0] * inRho, inflowV[1] * inRho, rhoE]);
    const { pressure, density } = chamberState();
    uni.values.chamber.set([pressure, density]);
    graphUni.values.refForce.set([referenceForce()]);
    graphUni.values.flowDirection.set(xyAoA);
  }

  // get target frame time by measuring the time of two consecutive frames
  targetFrameTime = 0;
  requestAnimationFrame((frameStartTime) => {
    requestAnimationFrame((timestamp) => {
      targetFrameTime = timestamp - frameStartTime - 1; // subtract 1ms for overhead
    });
  });

  updateSolver = (solver) => fluxComputePipeline = fluxPipelines[solver];

  prepareState = (initialVel = 0) => {
    // reset inflow before uploading, otherwise the first frame would run with the old inflow against air at rest
    actualInflowVel = initialVel;
    chamberLevel = 0;
    setInflow(initialVel);
    uni.update(device.queue);
    totalSteps = 0;
    resetErrorHistory();
    const encoder = device.createCommandEncoder();

    const statePrepPass = encoder.beginComputePass();
    dispatch(statePrepPass, prepareStateComputePipeline, prepareStateBindGroup, totalDispatchSize);
    statePrepPass.end();
    // update visualization for initial state
    const postPass = encoder.beginComputePass();
    dispatchVis(postPass);
    postPass.end();
    device.queue.submit([encoder.finish()]);
  }

  // todo: check residuals after every n iterations and stop if converged
  prepareGrid = () => {
    poissonIterations = 0;
    // both textures start from the same guess, choose the first one so that the last iteration writes to gridPoints0
    // rendering reads gridPoints0, so areas and face normals have to come from it as well
    let pingPongIndex = 1 - maxPoissonIterations % 2;

    uni.update(device.queue);
    
    // write boundaries
    device.queue.writeTexture(
      { texture: storage.gridPoints0 },
      gridVtxData,
      { offset: 0, bytesPerRow: gridVertexCount[0] * 8, rowsPerImage: gridVertexCount[1] },
      { width: gridVertexCount[0], height: gridVertexCount[1] },
    );
    device.queue.writeBuffer(storage.ghostCells, 0, ghostCellData);

    const startTime = performance.now();
    let encoder = device.createCommandEncoder();

    // create initial guess using linear interpolation
    const initGuessPass = encoder.beginComputePass();
    dispatch(initGuessPass, gridInterpolationComputePipeline, gridInterpolationBindGroup, gridDispatchSize);
    initGuessPass.end();
    encoder.copyTextureToTexture(
      { texture: storage.gridPoints1 },
      { texture: storage.gridPoints0 },
      gridVertexCount
    );
    // iteratively solve elliptic Poisson equation to smooth the grid
    // submit in small batches, large grids take seconds and would block the browser or get stopped by the GPU driver
    const batchSize = 200;
    for (let i = 0; i < maxPoissonIterations; i += batchSize) {
      const poissonPass = encoder.beginComputePass();
      for (let j = i; j < Math.min(i + batchSize, maxPoissonIterations); j++) {
        dispatch(poissonPass, gridEllipticPoissonComputePipeline, gridEllipticPoissonBindGroups[pingPongIndex], gridDispatchSize);
        pingPongIndex = 1 - pingPongIndex;
      }
      poissonPass.end();
      device.queue.submit([encoder.finish()]);
      encoder = device.createCommandEncoder();
    }
    poissonIterations = maxPoissonIterations;

    // finalize grid by computing cell areas and face normals
    const finalizePass = encoder.beginComputePass();
    dispatch(finalizePass, gridFinalizeComputePipeline, gridFinalizeBindGroup, gridDispatchSize);
    finalizePass.end();

    device.queue.submit([encoder.finish()]);
    device.queue.onSubmittedWorkDone().then(() => gui.io.gridTime(performance.now() - startTime));
    prepareState();
  };

  prepareGrid();

  let [rawComputeTime, rawRenderTime, rawPostprocessingTime, rawForceTime, rawGraphTime] = [0, 0, 0, 0, 0];
  const cflReader = new AsyncBufferReader(device, 4, 5);
  const metricsReader = new AsyncBufferReader(device, validationMetricsSize, 1);

  function render() {
    // update performance info
    const startTime = performance.now();
    deltaTime += Math.min(startTime - lastFrameTime - deltaTime, 1e4) / filterStrength;
    fps += (1e3 / deltaTime - fps) / filterStrength;

    const run = !paused;
    // adaptive time stepping: adjust stepsPerFrame based on how long the last frame took compared to the target frame time
    const totalTime = (rawComputeTime + rawRenderTime + rawPostprocessingTime + rawForceTime + rawGraphTime) / 1e6;
    if (autoStepsPerFrame && totalTime > 0 && run) {
      const timeDifference = (startTime - lastFrameTime) - targetFrameTime;
      if (totalTime < targetFrameTime - 2) stepsPerFrame += 1;
      stepsPerFrame = Math.max(1, Math.round(stepsPerFrame - Math.min(100, timeDifference) * 0.05));
    }
    
    lastFrameTime = startTime;

    uni.update(device.queue);

    graphUni.update(device.queue);

    const encoder = device.createCommandEncoder();

    // simulate
    if (run) {
      const computePass = computeTimingHelper.beginComputePass(encoder);
      for (let i = 0; i < stepsPerFrame; i++) {
        // run CFL every 10 iterations to adjust dt
        if (i % dtUpdateInterval === 0) dispatchCFL(computePass);

        for (const stage of rkStages) {
          dispatch(computePass, ghostCellComputePipeline, stage.ghostCellBindGroup, ghostCellDispatchSize);
          dispatch(computePass, fluxComputePipeline, stage.fluxBindGroup, gridDispatchSize);
          dispatch(computePass, stage.integrationPipeline, stage.integrationBindGroup);
        }
      }
      totalSteps += stepsPerFrame;
      // update inflow velocity, will be 1 frame behind
      // exponential approach, never overshoots regardless of stepsPerFrame
      const targetInflowVel = inflowMach * Math.sqrt(gamma * inPressure / inRho);
      const rampProgress = 1 - Math.exp(-stepsPerFrame / (velRampUpStrength * 50));
      actualInflowVel += (targetInflowVel - actualInflowVel) * rampProgress;
      chamberLevel += (1 - chamberLevel) * rampProgress;
      setInflow(actualInflowVel);

      computePass.end();
      cflReader.recordCopy(encoder, storage.maxWaveSpeed);

      const postPass = postprocessingTimingHelper.beginComputePass(encoder);
      dispatchVis(postPass);
      // only measure errors again after the previous measurement has been read
      const measureErrors = metricsReader.pendingCopies === 0;
      if (measureErrors) dispatchValidation(postPass);
      postPass.end();
      if (measureErrors) metricsReader.recordCopy(encoder, storage.validationMetrics);
    } else {
      const postPass = postprocessingTimingHelper.beginComputePass(encoder);
      dispatchVis(postPass);
      postPass.end();
    }

    renderPassDescriptor.colorAttachments[0].view = context.getCurrentTexture().createView();
    const renderPass = renderTimingHelper.beginRenderPass(encoder, renderPassDescriptor);
    renderPass.setPipeline(renderPipelines[gridDisplayProperties[gridDisplayMode][0]]);
    renderPass.setBindGroup(0, renderBindGroup);
    renderPass.draw(numVertices, isHalfPlane ? 2 : 1); // with mirror image
    renderPass.end();

    // graphing, todo: only update when graph is visible, adjust update rate to dt/frame
    if (run) {
      const forceGraphPass = forceCalcTimingHelper.beginComputePass(encoder);
      dispatch(forceGraphPass, forceCalcComputePipeline, forceCalcBindGroup, [Math.ceil(simulationDomain[0] / 16)]);
      dispatch(forceGraphPass, forceIntegrationComputePipeline, forceIntegrationBindGroup, [1]);
      forceGraphPass.end();

      lineGraphRenderPassDescriptor.colorAttachments[0].view = lineGraphCtx.getCurrentTexture().createView();
      const lineGraphPass = graphTimingHelper.beginRenderPass(encoder, lineGraphRenderPassDescriptor);
      lineGraphPass.setPipeline(lineGraphRenderPipeline);
      lineGraphPass.setBindGroup(0, lineGraphRenderBindGroup);
      lineGraphPass.draw(graphPoints * 2, 4); // graphPoints vertices per line, 4 lines (force, Cl, Cd, Cl/Cd)
      lineGraphPass.end();
      // shift graph data in ring buffer
      graphUni.values.writeHead.set([(graphUni.values.writeHead[0] + 1) % graphPoints]);
    }

    device.queue.submit([encoder.finish()]);

    if (run) {
      computeTimingHelper.getResult().then(gpuTime => rawComputeTime = gpuTime);
      forceCalcTimingHelper.getResult().then(gpuTime => rawForceTime = gpuTime);
      graphTimingHelper.getResult().then(gpuTime => rawGraphTime = gpuTime);
      computeTime += (rawComputeTime - computeTime) / filterStrength;
      forceTime += (rawForceTime - forceTime) / filterStrength;
      graphTime += (rawGraphTime - graphTime) / filterStrength;
      gui.io.mach(actualInflowVel / Math.sqrt(gamma * inPressure / inRho));
    } else {
      computeTime = forceTime = graphTime = 0;
    }
    postprocessingTimingHelper.getResult().then(gpuTime => rawPostprocessingTime = gpuTime);
    postprocessingTime += (rawPostprocessingTime - postprocessingTime) / filterStrength;
    renderTimingHelper.getResult().then(gpuTime => rawRenderTime = gpuTime);
    renderTime += (rawRenderTime - renderTime) / filterStrength;


    jsTime += (performance.now() - startTime - jsTime) / filterStrength;

    rafId = requestAnimationFrame(render);
    // rafId = setTimeout(render, 1000);
  }

  // read a value copied from the GPU, skip if the previous read is still waiting to be mapped
  const newPoll = (reader, onValue) => {
    let reading = false;
    return async () => {
      if (reading) return;
      reading = true;
      const value = await reader.readLatest().finally(() => reading = false);
      if (value !== undefined) onValue(value);
    };
  };
  const pollMaxWaveSpeed = newPoll(cflReader, (value) =>
    gui.io.dt(Math.min(maxdt, cflFactor / new Float32Array(new Uint32Array([value]).buffer)[0]) * 1e6));
  const pollMetrics = newPoll(metricsReader, (values) => updateErrors(new Float32Array(new Uint32Array(values).buffer)));

  perfIntId = setInterval(() => {
    gui.io.fps(fps);
    gui.io.jsTime(jsTime);
    gui.io.frameTime(deltaTime);
    gui.io.computeTime(computeTime / 1e6);
    gui.io.postTime(postprocessingTime / 1e3);
    gui.io.renderTime(renderTime / 1e6);
    gui.io.poissonIterations(poissonIterations);
    gui.io.stepsPerFrame(stepsPerFrame);
    gui.io.forceTime(forceTime / 1e3);
    gui.io.graphTime(graphTime / 1e3);
    pollMaxWaveSpeed();
    pollMetrics();
  }, 100);


  rafId = requestAnimationFrame(render);
}

// stop before recreating everything for a new grid resolution
async function stopSimulation() {
  cancelAnimationFrame(rafId);
  clearInterval(perfIntId);
  await device.queue.onSubmittedWorkDone(); // buffers that are still being read can't be destroyed
}

uni.values.zoom.set([1.0]);
uni.values.pan.set([0.0, 0.0]);
uni.values.maxdt.set([maxdt]);
uni.values.inflowV.set([0, 0]);
uni.values.gamma.set([gamma]);
uni.values.K_p.set([K_p]);
uni.values.K_u.set([K_u]);
uni.values.inPressure.set([inPressure]);
uni.values.inRho.set([inRho]);
uni.values.cflFactor.set([cflFactor]);
uni.values.muscl.set([1.0]);
uni.values.contourCompression.set([1.001]);
uni.values.visMultiplier.set([1.0]);

gui.updateAllVisibility();

gridUpdates = main();
