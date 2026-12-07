# Chikasui Architecture

```text
Chikasui GUI
  |-- model explorer, editors, visualization, run monitor
Application services and commands
Domain model: Project, Simulation, Model, Grid, Package, Dataset, Run
  |-- file adapters (FloPy-backed where suitable)
  |-- visualization adapters (Matplotlib/PyVista)
  `-- engine adapters (QProcess and executable profiles)
MODFLOW / MT3D-USGS / MODPATH files and executables
```

1. FloPy is an I/O adapter, not the numerical engine.
2. Numerical simulation uses external USGS executables selected by the user.
3. Extensions are hints only; readers validate content and headers.
4. Large binary results are loaded lazily and cached with bounded memory.
5. Runs record executable path, version, SHA-256, arguments, workspace, timestamps, and exit status.
6. Existing model files are not overwritten by default.
7. Platform-specific behavior is isolated and tested on macOS and Windows.
