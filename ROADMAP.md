# Chikasui Roadmap

Chikasui is one integrated application, not a standalone result viewer. The current viewer is its first working module.

## 0.1: Existing-result visualization
- UCN and MODFLOW head loading
- Layer/time navigation, contours, log scaling, CSV export
- MODPATH pathline and endpoint parsing
- External USGS executable launch and captured logs
- macOS Apple Silicon and Windows CI/builds

## 0.2: Model-aware visualization
- Open a workspace and discover name, DIS, BTN, OC, UCN, head, budget, PTH, and EPT files
- Real coordinates, rotation, CRS metadata, and active-cell masks
- MODPATH map overlays and filtering
- Cell picking and time-series plots
- Persistent `.chikasui` project files

## 0.3: Advanced post-processing
- Cross sections and PyVista/PyVistaQt 3D views
- Budgets, vectors, mass balance, and observations
- GeoPackage, GeoTIFF, VTK, PNG, and CSV export
- Multi-case comparisons

## 0.4: Execution environment
- Versioned MODFLOW, MT3D-USGS, and MODPATH engine profiles
- Name-file arguments and stdin handling
- Run chains, cancellation, provenance, SHA-256, and archived runs

## 0.5: Input editing
- Structured-grid and stress-period editors
- Principal MODFLOW, MT3D-USGS, and MODPATH packages
- Validation, undo/redo, and write-to-new-workspace safeguards

## 1.0 target
A stable cross-platform environment for groundwater model construction, execution, visualization, analysis, and reproducible project management.
