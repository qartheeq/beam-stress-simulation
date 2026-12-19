# Strain Studio

**What happens when you rotate an opening 90° and leave everything else alone?**

![Five plate simulations at 42 kN, ending with a material change](./stress-test.gif)

[Open the single-file simulator on GitHub](./Strain-Studio.html). Select **Download raw file** in the file toolbar, open the downloaded HTML in a recent browser, then select **Play demo**. The simulation runs locally, including from a file URL. Internet access is only needed for the optional reference links.

## Demo script

Start with an 8 mm thick, 160 × 80 mm plate under 42 kN of tension. Ask the audience to predict which orientation reaches yield first. The starting material is 6061-T6 aluminum.

| Experiment | Peak elastic von Mises stress | Fraction of yield |
| --- | ---: | ---: |
| Solid plate | 65.6 MPa | 23.8% |
| 36 mm round opening | 262.8 MPa | 95.2% |
| 36 × 18 mm opening, long axis parallel to pull | 146.2 MPa | 53.0% |
| Same opening rotated 90° | 397.9 MPa | 144.2% |
| Rotated opening in 7075-T6 aluminum | 397.9 MPa | 79.1% |

The ellipses remove exactly the same amount of material. Rotating one narrows the remaining load path and changes curvature at the stress concentration. Going above 100% flags possible local yielding. The 397.9 MPa value for 6061-T6 is a linear extrapolation beyond the model's validity.

The final material change illustrates a useful distinction. Under prescribed forces, these two aluminum presets share a Poisson ratio. They have the same predicted stress in this model, with different displacements and yield thresholds. The color scale adjusts to the selected yield stress. Switch to **Displacement** to see deformation on its own scale.

## Explore another case

- Try pure shear, in-plane bending or equal biaxial tension. Changing modes preserves the nominal stress magnitude within the control limits. For a solid baseline, slide the hole size to zero.
- Drag to orbit, select the mesh to inspect refinement and click the surface to probe the nearest visible node. Arrow keys rotate the plate. Plus and minus zoom. The displayed deformation is magnified by default. Choose true scale to see the physical displacement.
- **Run load sweep** scales the current static solution to its estimated first yield. The animation represents load steps. It has no physical time axis.
- Bookmark up to 24 tests and reopen them under **Saved tests**. Storage is browser-local and can be unavailable for local files. Export the comparison or saved runs to CSV to keep the inputs and results.

## Mechanics and implementation

One portable HTML file contains three readable scripts. The engine generates the mesh and solves the linear system. The renderer projects the extruded plate and rasterizes triangles with interpolated stress and a depth buffer. The controller caches unit solutions, manages the experiment and exports results.

- **Discretization.** The solid plate uses 800 four-node quadrilaterals. A plate with an opening uses 2,400 bilinear quadrilaterals clustered near the rim. The solver integrates each element with 2 × 2 Gauss quadrature under isotropic plane stress.
- **Loading.** Tension uses F/(Wt) on the short ends. Pure shear applies balanced tangential tractions on all four edges. Biaxial tension applies the same normal stress in both axes. Bending uses a linear end traction with a peak magnitude of 6M/(tW²). The UI takes kN or N·m and converts to N and mm internally.
- **Solve.** Three constrained degrees of freedom remove planar rigid modes for self-balanced loads. Interleaving mesh sectors keeps the symmetric band narrow for Cholesky factorization. The display removes arbitrary translation and spin. Displacement is relative to this centered frame.
- **Recovery.** Element corner stresses are averaged at shared nodes before computing von Mises stress. The estimated first yield load is the load at which the highest recovered value reaches the reference yield stress. Peak values are mesh dependent.
- **Trade-off.** Static linearity allows instantaneous load changes without another factorization. Changing the opening, load type or Poisson ratio requires a new unit solution. The visual extrusion illustrates thickness while the calculation remains two-dimensional.

This is an educational model for comparing idealized scenarios. It cannot predict permanent deformation, crack growth, fracture, fatigue life, buckling, three-dimensional effects or safe working loads. Real material properties depend on temper, processing, section and orientation. Use validated tools and appropriate test data for engineering decisions.

## Run checks

Use Node.js 24 from the repository root. There are no npm dependencies.

```sh
node --test material-lab/solver.test.cjs
CHROME=google-chrome node --test material-lab/browser.test.cjs
```

The first suite reads the shipped scripts directly. It checks equilibrium, constant-stress solutions, bending, mesh refinement, the wide-plate circular-hole limit, material scaling, first yield, raster picking and invalid inputs. Set `CHROME` to a local Chrome executable for the second suite. It uses isolated temporary browser profiles and 1,360 px and 390 px viewports.

## References and authorship

- [COMSOL Kirsch plate benchmark](https://doc.comsol.com/6.3/doc/com.comsol.help.models.sme.kirsch_plate/kirsch_plate.html) for the small-hole reference case. Its infinite-plate value provides a limiting check. A large hole in a narrow plate can produce higher stresses.
- Illustrative metal properties from [6061-T6](https://asm.matweb.com/search/SpecificMaterial.asp?bassnum=MA6061T6), [7075-T6](https://asm.matweb.com/search/SpecificMaterial.asp?bassnum=MA7075T6), [304](https://asia.matweb.com/search/SpecificMaterial.asp?bassnum=MQ304A), [Ti-6Al-4V](https://asm.matweb.com/search/SpecificMaterial.asp?bassnum=MTP641) and [United Performance Metals A36](https://www.upmet.com/sites/default/files/products/datasheet/a36-datasheet.pdf).

This AI-assisted extension was implemented specifically for this repository. The preview uses the solver’s results. The original Python cantilever pipeline runs independently.
