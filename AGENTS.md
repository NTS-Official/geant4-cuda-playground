# Repository Guidelines

## Project Structure

`大纲.md` outlines a Chinese course paper on GPU Monte Carlo transport of 511 keV photons. Keep the main text to 4,000 Chinese characters, excluding the abstract, references, and figure and table text. Treat proposed accuracy and speedup figures as research targets until measured.

`Geant4/` contains upstream source and examples. Keep project code separate. Do not commit `.venv/`, `.graphflow/`, downloaded physics datasets, or raw simulation output. For new work, use `src/` for transport code, `experiments/` for simulation scripts, `tests/` for checks, and `figures/` for publication plots.

## Local Development

Run these PowerShell commands from the project root:

```powershell
# Check the installed OpenGATE version without downloading physics data.
.\.venv\Scripts\python.exe -c "from importlib.metadata import version; print(version('opengate'))"
# Check the CUDA compiler and available GPU.
nvcc --version
nvidia-smi --query-gpu=name,memory.total --format=csv
```

The first OpenGATE import may download Geant4 datasets. There is no project build target or simulation entry point yet. Document the exact build and run commands alongside each new experiment.

## Style and Naming

Save Markdown as UTF-8. Write manuscript prose in Chinese and define symbols and units on first use. Use four spaces for Python indentation and `snake_case` for modules and functions. Include units in quantities such as `energy_keV` and `depth_mm`. No project formatter or linter is configured.

## Testing and Reproducibility

No project test suite or coverage threshold exists yet. Name new Python checks `tests/test_*.py` and run them with `.\.venv\Scripts\python.exe -m unittest discover -s tests` once added.

Check unscattered transmission in uniform water against exponential attenuation before comparing heterogeneous phantoms with OpenGATE. Record the seed, photon count, geometry, physics settings, hardware, and timing boundaries. Report statistical uncertainty alongside differences.

## Commits and Pull Requests

No Git history is available here. Use short, imperative subjects such as `Validate water attenuation at 511 keV`. In pull requests, describe the change, link any related issue, list commands run, and attach updated plots when results change.
