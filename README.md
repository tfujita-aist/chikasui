# Chikasui

**Open Groundwater Modeling Environment**

Chikasui is a cross-platform groundwater modeling environment for MODFLOW, MT3D-USGS, and MODPATH.

Version 0.1.0 is a pilot release that prioritizes visualization and inspection of existing simulation results. The same application and repository will be expanded to support model setup, input editing, simulation execution, 3D visualization, GIS integration, particle tracking, and calibration workflows.

The project is currently intended for use in a private GitHub repository.

## Chikasui 0.1.0 pilot capabilities

### Result-file support

- Opens MT3D-USGS binary `UCN` concentration files.
- Opens MODFLOW binary head files.
- Opens labelled MODFLOW formatted-head files.
- Attempts to identify binary and formatted head files independently of extensions such as `.hds`, `.hed`, `.bhd`, `.fhd`, and `.hff`.
- Reads MODPATH pathline files such as `.pth`.
- Reads MODPATH endpoint files such as `.ept`.
- Distinguishes MODPATH pathline and endpoint results internally.

### Two-dimensional visualization

- Displays two-dimensional result arrays by layer and simulation time.
- Supports linear and logarithmic colour scales.
- Provides selectable Matplotlib colour maps, including:
  - `viridis`
  - `plasma`
  - `inferno`
  - `magma`
  - `cividis`
  - `turbo`
  - `terrain`
  - `rainbow`
  - `jet`
  - `Blues`
  - `YlGnBu`
  - `Spectral`
  - `coolwarm`
- Supports reversed colour maps.
- Supports automatic and manual colour-scale ranges.
- Supports manually specified minimum and maximum values.
- Supports a configurable colourbar tick interval for linear scales.
- Supports filled-layer opacity.
- Supports contour-line opacity.
- Supports optional contour lines.
- Generates contour levels using the selected colour-scale range.
- Supports masking a user-specified no-data value.
- Masks non-finite and conventional very-large sentinel values.
- Keeps accepted Properties values synchronized with the rendered colour scale.
- Restores the previous accepted values when an invalid manual range is entered.
- Prevents logarithmic scaling when the selected range is not valid for logarithmic display.
- Displays constant-value arrays by expanding the rendering range around the constant value.
- Keeps the map and its colourbar left-aligned in the central workspace.
- Replaces the colourbar safely during repeated rendering without accumulating Matplotlib axes.

### User interface

- Uses a central Map and Run log workspace.
- Provides a dockable Properties panel.
- Allows the Properties panel to be moved between the left and right sides of the window.
- Saves and restores the main-window geometry and dock layout.
- Displays file, time, layer, colour map, scale, contour, opacity, no-data, and export controls in the Properties panel.
- Exports the currently displayed layer to CSV.

### External model execution

- Launches a user-selected external executable in a selected model workspace.
- Uses external executables as the numerical engines rather than Python implementations of MODFLOW, MT3D-USGS, or MODPATH.
- Streams standard output and standard error into the Run log.
- Starts external processes asynchronously with `QProcess`.
- Keeps the GUI responsive while an external process is running.
- Reports process startup, errors, exit code, and exit status.
- Prevents a second model process from being started while another process is running.
- Provides a Stop action for a running process.
- Supports executable arguments internally, in preparation for executable-specific runner profiles.

### Supported development platforms

- macOS on Apple Silicon
- Windows
- Linux

The primary development platform is a MacBook Pro with Apple Silicon. GitHub Actions is used to test the project on macOS, Windows, and Linux.

## Pilot limitations

- The current map uses row and column coordinates rather than georeferenced coordinates.
- A MODFLOW grid, model origin, rotation angle, and coordinate reference system are not yet loaded automatically.
- Geographic background maps and web tiles are not yet supported.
- Custom user-defined colour maps are not yet supported.
- MODPATH files are parsed and summarized, but pathline and endpoint overlays are not yet displayed on the map.
- MODFLOW cell-by-cell budget files are not yet displayed.
- Three-dimensional PyVista visualization is not yet implemented.
- Cross-section visualization is not yet implemented.
- Time-series plotting for selected cells is not yet implemented.
- Chikasui project files are not yet implemented.
- Input-file editing is not yet implemented.
- Executable-specific arguments, standard-input prompts, and run chains are not yet configured automatically.
- Some old Fortran unformatted files may be dependent on the operating system, compiler, endianness, or numeric precision used to create them.

Keep the following information with archived simulations whenever possible:

- model input files;
- model and executable version;
- executable SHA-256;
- compiler and operating system;
- single- or double-precision configuration;
- reference screenshots or exported values from a trusted viewer.

## Project structure

```text
chikasui/
├── src/
│   └── chikasui/
│       ├── app.py
│       ├── core/
│       │   └── models.py
│       ├── gui/
│       │   ├── main_window.py
│       │   └── map_canvas.py
│       ├── readers/
│       │   ├── arrays.py
│       │   ├── detect.py
│       │   └── modpath.py
│       └── visualization/
│           └── settings.py
├── tests/
│   ├── manual/
│   │   ├── fake_runner.sh
│   │   ├── fake_long_runner.sh
│   │   ├── fake_runner.bat
│   │   └── fake_long_runner.bat
│   ├── test_detect.py
│   ├── test_main_window.py
│   ├── test_map_canvas.py
│   ├── test_models.py
│   ├── test_modpath.py
│   └── test_visualization_settings.py
├── pyproject.toml
├── ARCHITECTURE.md
├── ROADMAP.md
└── README.md
```

The exact file list may change as functionality is separated into dedicated modules.

## macOS quick start

Python 3.12 is the recommended development version.

Install Python 3.12 using Homebrew, uv, or Miniforge, then run:

```bash
git clone https://github.com/YOUR-ACCOUNT/chikasui.git
cd chikasui

python3.12 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -e ".[dev]"

chikasui
```

If `python3.12` is not available through the current shell, install it with Homebrew:

```bash
brew install python@3.12
```

The project may run with newer Python versions, but Python 3.12 is the reference version for development and compatibility testing.

## Windows quick start

In PowerShell:

```powershell
git clone https://github.com/YOUR-ACCOUNT/chikasui.git
cd chikasui

py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -e ".[dev]"

chikasui
```

## Opening existing result files

Select **Open result**, then select one of the currently supported result files:

```text
MT3D-USGS concentration:
*.UCN

MODFLOW head:
*.hds
*.hed
*.bhd
*.fhd
*.hff

MODPATH pathline*
*.pth
*.mppth
*.pathline

MODPATH*endpoint:
*.ept
*.mpend
*.endpoint*```

File extensions are treated a* format hints. Binary and formatte* MODFLOW head readers validate whe*her a file can be read in the sele*ted format and precision.

After o*ening an array result:

1. Select *he simulation time.
2. Select the *odel layer.
3. Select a colour map*
4. Select linear or logarithmic s*aling.
5. Use automatic or manual *olour limits.
6. Configure the col*urbar tick interval when using a l*near scale.
7. Configure filled-la*er and contour-line opacity.
8. Co*figure the no-data value when nece*sary.
9. Export the current layer *o CSV if required.

## Running USG* executables

Select **Run externa* model**, select the executable, a*d then select the model workspace.*
The current pilot:

- starts the *xecutable without model-specific a*guments;
- runs the executable in *he selected workspace;
- displays *tdout and stderr in the Run log;
-*leaves the GUI responsive while th* process runs;
- allows terminatio* through the Stop action;
- report* the exit code and exit status.

P*ograms that require a name file th*ough command-line arguments or sta*dard input are not yet automated. * runner-profile system will add ex*cutable-specific configuration for*MODFLOW, MT3D-USGS, and MODPATH.

*se official macOS or Windows execu*ables when suitable, or register l*cally compiled executables. Do not*commit proprietary, confidential, *r large model datasets to the repo*itory.

## Development

Install th* development dependencies:

```bas*
pip install -e ".[dev]"
```

Form*t the source and tests:

```bash
r*ff format src tests
```

Run stati* analysis:

```bash
ruff check src*tests
```

Run the test suite:

``*bash
QT_QPA_PLATFORM=offscreen pyt*st
```

On Windows PowerShell, the*environment variable can be specif*ed as:

```powershell
$env:QT_QPA_*LATFORM = "offscreen"
pytest
```

*o run only the GUI tests:

```bash*QT_QPA_PLATFORM=offscreen pytest t*sts/test_main_window.py -v
```

To*run only the Matplotlib canvas tes*s:

```bash
QT_QPA_PLATFORM=offscr*en pytest tests/test_map_canvas.py*-v
```

Before committing code, ru*:

```bash
ruff format src tests
r*ff check src tests
QT_QPA_PLATFORM*offscreen pytest
```

## Manual ex*ernal-process test

The repository includes small scripts for manually testing asynchronous process execution without using an actual USGS executable.

These files are intended for manual testing and are committed to the repository:

```text
tests/manual/fake_runner.sh
tests/manual/fake_long_runner.sh
tests/manual/fake_runner.bat
tests/manual/fake_long_runner.bat
```

### macOS and Linux

Ensure the shell scripts have executable permissions:

```bash
chmod +x tests/manual/fake_runner.sh
chmod +x tests/manual/fake_long_runner.sh
```

Start Chikasui:

```bash
chikasui
```

To test successful process execution:

1. Select **Run external model**.
2. Select `tests/manual/fake_runner.sh`.
3. Select the repository root as the workspace.
4. Confirm that stdout appears in the Run log.
5. Confirm that stderr appears in the Run log.
6. Confirm that the GUI remains responsive while the process runs.
7. Confirm that the process finishes with exit code `0`.
8. Confirm that **Run external model** becomes available again.
9. Confirm that **Stop** becomes unavailable after completion.

To test process termination:

1. Select **Run external model**.
2. Select `tests/manual/fake_long_runner.sh`.
3. Select the repository root as the workspace.
4. Wait for the process to start.
5. Select **Stop**.
6. Confirm that the process terminates.
7. Confirm that the Run and Stop actions return to their idle states.

### Windows

Use the corresponding batch files:

```text
tests\manual\fake_runner.bat
tests\manual\fake_long_runner.bat
```

Select the batch file through **Run external model**, then select the repository root as the workspace.

## Build a local application bundle

Install the build dependencies:

```bash
pip install -e ".[build]"
```

Build the application:

```bash
pyinstaller \
  --noconfirm \
  --clean \
  --windowed \
  --name Chikasui \
  src/chikasui/app.py
```

The application is written to:

```text
dist/
```

GitHub Actions also builds macOS arm64 and Windows x64 artifacts when a `v*` tag is pushed or the build workflow is started manually.

## Recommended private repository setup

1. Create an empty private GitHub repository named `chikasui`.
2. Do not ask GitHub to generate a README, license, or `.gitignore`.
3. Copy the Chikasui project into the repository directory.
4. Run:

```bash
git init
git add .
git commit -m "Initial Chikasui pilot release"
git branch -M main
git remote add origin https://github.com/YOUR-ACCOUNT/chikasui.git
git push -u origin main
```

For real simulation files, use one of the following:

- a separate private test-data repository;
- a local `tests/data-private/` directory excluded through `.gitignore`;
- an access-controlled institutional storage location.

Do not commit model data unless publication and disclosure are permitted.

## Data needed for compatibility validation

For each real test case, retain:

- the result files, such as `UCN`, head, `EPT`, and `PTH`;
- the corresponding name file;
- the corresponding `DIS` file;
- the corresponding `BTN` file;
- the corresponding output-control file;
- the model version;
- the executable version;
- the executable SHA-256;
- the numeric precision;
- the originating operating system;
- the originating compiler, if known;
- a reference screenshot from the current trusted viewer;
- selected reference values exported from the current trusted viewer.

## Planned development sequence

The current development sequence is:

1. stabilize existing result visualization;
2. support scientific-notation input for very small concentrations;
3. keep contour levels synchronized with manual colour limits;
4. support constant-value result arrays;
5. add custom colour-map definitions and editing;
6. persist custom colour maps;
7. load structured model grids and spatial reference information;
8. add georeferenced background maps;
9. display MODPATH pathlines and endpoints over result layers;
10. add cross-section and 3D visualization;
11. add executable profiles and reproducible run records;
12. add model-input editors.

See `ROADMAP.md` for the broader implementation plan and `ARCHITECTURE.md` for the intended application structure.

## License

MIT. Dependencies retain their own licenses.
