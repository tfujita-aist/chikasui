# Chikasui

**Open Groundwater Modeling Environment**

Chikasui is a cross-platform groundwater modeling environment. Version 0.1.0 is the first pilot release and prioritizes visualization of existing MODFLOW, MT3D-USGS, and MODPATH results. The same private repository is intended to grow into the integrated application, including model setup, input editing, simulation execution, 3D visualization, GIS integration, and calibration workflows.

## Chikasui 0.1.0 pilot capabilities

- Opens MT3D-USGS binary `UCN` concentration files.
- Opens MODFLOW binary head files and labelled formatted head files, regardless of extension (`.hds`, `.fhd`, `.hff`, etc.).
- Reads MODPATH 7 pathline (`.pth`) and endpoint (`.ept`) files and reports their contents.
- Displays time/layer-selectable 2D arrays with optional contours and logarithmic colour scaling.
- Exports the current layer to CSV.
- Launches a user-selected USGS executable in a selected model workspace and streams stdout/stderr into the GUI.
- Runs on macOS Apple Silicon, Windows, and Linux through Python/PySide6.

## Pilot limitations

- The first release uses row/column coordinates. Georeferenced mapping requires loading the corresponding MODFLOW grid/name file and is the next milestone.
- MODPATH files are parsed, but map overlay and particle filtering are not yet implemented.
- 3D PyVista display, budget files, time-series plots, project files, automatic executable profiles, and input editing are not yet implemented.
- Some old Fortran unformatted files may be compiler-dependent. Keep the original executable version and model inputs with archived simulations.

## macOS quick start

Install Python 3.12 using Homebrew, uv, or Miniforge. Then:

```bash
git clone https://github.com/YOUR-ACCOUNT/chikasui.git
cd chikasui
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
chikasui
```

On Windows PowerShell, activation is:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
chikasui
```

## Running USGS executables

Use **Run external model**, select the executable, then select the model workspace. The pilot starts the executable with no command-line argument. Programs that prompt for a name file through stdin are not yet automated. A runner profile system will add executable-specific arguments/stdin in the next milestone.

Use official macOS/Windows executables when suitable, or register locally compiled versions. Do not commit proprietary or large model datasets to a public repository.

## Development

```bash
pip install -e ".[dev]"
ruff check src tests
pytest
```

## Build a local application bundle

```bash
pip install -e ".[build]"
pyinstaller --noconfirm --clean --windowed --name Chikasui src/chikasui/app.py
```

The application is written to `dist/`. GitHub Actions also builds macOS arm64 and Windows x64 artifacts when a `v*` tag is pushed or the workflow is started manually.

## Recommended repository setup

1. Create an empty GitHub repository named `chikasui` without generated README/license files.
2. Copy this project into it.
3. Run:

```bash
git init
git add .
git commit -m "Initial pilot viewer"
git branch -M main
git remote add origin https://github.com/YOUR-ACCOUNT/chikasui.git
git push -u origin main
```

4. Add a private test-data repository or local `tests/data-private/` directory for real UCN/HFF/EPT/PTH files. Do not publish site/model data unless disclosure is permitted.

## Data needed for compatibility validation

For each real test case, retain:

- result file (`UCN`, head, `EPT`, `PTH`);
- corresponding name, `DIS`, `BTN`, and output-control files;
- model/executable version;
- single/double precision;
- originating OS/compiler if known;
- a reference screenshot or exported values from the current trusted viewer.


## Manual external-process test

On macOS or Linux:

```bash
chmod +x tests/manual/fake_runner.sh
chikasui
```
In Chikasui:

1. Select Run external model.
2. Select tests/manual/fake_runner.sh.
3. Select the repository root as the workspace.
4. Confirm that stdout and stderr appear in the Run log.
5. Confirm that the GUI remains responsive while the process runs.

Use tests/manual/fake_long_runner.sh to test the Stop action.

On Windows, select:
```bash
tests\manual\fake_runner.bat
```

## License

MIT. Dependencies retain their own licenses.
