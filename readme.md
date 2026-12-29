# AUSM-WebGPU
A high-performance 2D inviscid compressible fluid solver accelerated by WebGPU

This project implements AUSM-family finite volume schemes on curvilinear body-fitted grids to simulate transonic and supersonic flows directly in the browser.

### Features
* O-grid and C-grid generation using elliptic PDE
  * The C-grid seam starts at the trailing edge and follows its direction
  * Adjustable resolution and domain size, cells stay clustered around the object in larger domains
* Bodies of revolution (axisymmetric flow), from the same outlines as the 2D objects
* Rocket nozzle with adjustable expansion ratio, chamber pressure, and chamber temperature
* SLAU2, SLAU, AUSM<sup>+</sup>-up implementations
  * Supports all-speed flows, from Mach 0.1 to 10+
* MUSCL reconstructed interface states for sharper shocks
* TVD RK3 explicit time integration
* Automatic CFL-based dt calculation, updated every 10 steps
* Automatic steps/frame adjustment based on frame rate
* NACA 4-digit airfoil generator
* Airfoil .dat loader, supports Selig and Lednicer formats
* Render numerical schlieren, density, temp, pressure, mach, velocity, and more
* Contour rendering in frag shader
* Built-in validation cases with a graph of the error compared to exact solutions

### Real-time interactive performance
* 60 fps @ ~135 steps/frame (~8100 steps/sec) on RTX 4070 mobile with 512\*384 grid size on Chrome
  * Simulation timestep is constrained by CFL condition to maintain numerical stability
* Compute and rendering are done entirely on GPU with minimal CPU-GPU data transfer
* If you are on a laptop you may need to assign your browser to use discrete GPU for good performance

### Grid layout and boundary conditions
The grid is a single block of cells surrounded by 2 layers of ghost cells. `buildGhostCells` in `src/grid.js` makes a list that pairs each ghost cell with the interior cell it gets its state from, and the type of boundary between them (connected, wall, axis, farfield, or reservoir). The flux and integration shaders don't know about the layout, so a new one only needs a different list.

### Bodies of revolution
Turn on "Body of revolution" and press "Update grid" to spin the upper half of the object around the x axis. Only the half above the axis is simulated, and the other half is drawn as a mirror image. Face lengths and cell areas are multiplied by the distance from the axis, and the integration step adds the pressure on the sides of each slice. The flow has to be symmetric around the axis, so the angle of attack is ignored. C<sub>d</sub> is relative to the frontal area instead of the length.

Thin bodies need a fine grid: on a cone with a slope of 0.1, the pressure is 7% too low at 512\*384 and 2% too low at 1024\*768. With a slope of 0.3 the error is less than 1%.

### Rocket nozzle
"Load rocket nozzle preset" sets up a hot, high pressure chamber, a converging-diverging nozzle, and a jet flowing into still air. Without "Body of revolution" it is a flat 2D nozzle.
* **Expansion ratio** is the exit area divided by the throat area, press "Update grid" to apply it
* **Chamber pressure and temperature** are relative to the surrounding air and can be changed while it is running. A low pressure makes the jet overexpanded, a high pressure underexpanded
* **Inflow Mach** is the speed of the air outside of the nozzle, like a rocket in flight
* The thrust coefficient (thrust / chamber pressure / throat area) is shown next to the ideal value for 1D flow, which doesn't include the ~2% lost because the flow leaves the cone at an angle

The gas in the chamber has the same &gamma; as the surrounding air.

### Validation
Choose a test case in the Validation section and press "Run test case". The graph shows
* **Residual**: how quickly density is still changing, decreases as the flow becomes steady
* **vs exact**: error compared to shock-expansion theory (diamond drag), the Rayleigh pitot formula (cylinder and sphere stagnation pressure, supersonic), zero drag (cylinder and sphere, subsonic), or 1D choked flow (nozzle mass flow)
* **Enthalpy**: average error in total enthalpy, which should be the same everywhere in steady flow (not shown for the nozzle, the jet and the surrounding air are different)
* **Wall leak**: mass flux through the object, only rounding error

The errors are also shown for other settings, except for the exact solution if there isn't one. See `validation/` for automated tests.

### Planned features
* Automatically determine when to stop grid PDE solver from residuals
* Hyperbolic PDE-based grid generation
* Boundary pressure based lift and drag calculation

### Potential future features
* Flow field visualization
* Viscosity
* Real units

### Sources

Blazek, J. (2015). Computational Fluid Dynamics: Principles and Applications (3rd ed.). Butterworth-Heinemann.

Kitamura, K., & Shima, E. (2013). Towards shock-stable and accurate hypersonic heating computations: A new pressure flux for AUSM-family schemes. Journal of Computational Physics, 245, 62–83. https://doi.org/10.1016/j.jcp.2013.02.046

Liou, M. (2006). A sequel to AUSM, Part II: AUSM+-up for all speeds. Journal of Computational Physics, 214(1), 137–170. https://doi.org/10.1016/j.jcp.2005.09.020

Shima, E., & Kitamura, K. (2011). Parameter-Free Simple Low-Dissipation AUSM-Family Scheme for all speeds. AIAA Journal, 49(8), 1693–1709. https://doi.org/10.2514/1.j050905

Thomas, P. D., & Middlecoff, J. F. (1980). Direct Control of the Grid Point Distribution in Meshes Generated by Elliptic Equations. AIAA Journal, 18(6), 652–656.

Thompson, J. F., Thames, F. C., & Mastin, C. (1974). Automatic numerical generation of body-fitted curvilinear coordinate system for field containing any number of arbitrary two-dimensional bodies. Journal of Computational Physics, 15(3), 299–319. https://doi.org/10.1016/0021-9991(74)90114-4
