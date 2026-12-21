# Beam Stress Simulation

Explore floating dock hydrostatics, plate stress and cantilever beam analysis.

## Tideway · Floating dock digital twin

[![Tideway dock simulation with ballast controls and draft telemetry](tideway/preview.png)](./tideway/)

[Download the offline demo](https://github.com/qartheeq/beam-stress-simulation/raw/refs/heads/main/tideway/Tideway.html) · [Model, FastAPI service and deployment guide](./tideway/)

Open the saved HTML file in a browser. Move a vessel off-centre, redistribute ballast and investigate a drifting draft gauge. Tideway is a separate marine simulation with its own hydrostatics model.

## Strain Studio · Interactive material lab

[![Watch the simulated stress change when a plate opening rotates under the same tensile load](./material-lab/stress-test.gif)](./material-lab/)

[Demo and engineering notes](./material-lab/) · [Single-file simulator](./material-lab/Strain-Studio.html)

Select **Download raw file** on the simulator page, open the HTML in a browser and press **Play demo**. Try five metals under tension, shear, in-plane bending and biaxial loading. The model estimates first yield. Values beyond yield are elastic extrapolations.

## Python cantilever simulation

A small Python CAE-style pipeline for simulating a cantilever beam under a point load.

The Python project walks through the same stages you would expect in an industrial simulation workflow:

1. Parse input parameters from the command line
2. Generate beam geometry
3. Build a finite element mesh
4. Solve the beam response
5. Export stress and deformation plots

It is intended as a learning and prototyping project, with lightweight Python modules standing in for tools such as FreeCAD, GMSH, CalculiX, and ParaView.

## Features

- CLI-driven beam simulation
- Support for rectangular, circular, and I-beam cross-sections
- Material and loading parameters in SI units
- Finite-element-style beam solve using NumPy
- Stress heatmap and deformation plot output as PNG files
- Clear logging for each pipeline stage

## Requirements

- Python 3.10 or newer
- `numpy`
- `matplotlib`

Install dependencies with:

```bash
pip install -r requirements.txt
```

## Quick Start

Run the simulation with default parameters:

```bash
python main.py
```

Run a custom case:

```bash
python main.py --length 2.0 --force 5000 --elements 40
```

Show all available options:

```bash
python main.py --help
```

## Command-Line Options

You can customize the beam with these flags:

- `--length` beam length in meters
- `--width` cross-section width in meters
- `--height` cross-section height in meters
- `--elastic-modulus` Young's modulus in Pascals
- `--density` material density in kg/m^3
- `--poisson` Poisson's ratio
- `--material` material label for display only
- `--force` tip load in Newtons
- `--elements` number of beam elements
- `--section` cross-section shape: `rectangular`, `circular`, or `I-beam`

Example:

```bash
python main.py --length 1.5 --width 0.04 --height 0.08 --force 2500 --elements 30 --section rectangular
```

## Output

Results are written to the `outputs/` directory:

- `outputs/stress_heatmap.png`
- `outputs/deformation_plot.png`

The console log also reports:

- geometry properties
- mesh statistics
- solver convergence
- maximum deflection
- maximum bending stress
- maximum von Mises stress
- reaction force and moment

## Project Structure

```text
main.py                 Pipeline orchestrator
input/                  CLI parsing and simulation parameters
geometry/               Beam geometry generation
mesh/                   Mesh generation
simulation/             FEA solver and result data
visualization/          Plot generation
outputs/                Generated PNG figures
```

## Notes

- All calculations use SI units.
- The pipeline is designed as a clean educational approximation of an industrial CAE workflow.
- Generated files in `outputs/` are ignored by git.

## License

Add a license here if you want to publish the project publicly.
