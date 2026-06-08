# Data Release and FAIR Checklist

M-SWIR should be released as a citable dataset package through Figshare or Zenodo. GitHub should contain code, manuscript sources, documentation, and lightweight metadata only.

## Repository Roles

GitHub:

- source code
- LaTeX manuscript
- README and protocol documents
- metadata schema and small CSV templates
- example commands

Figshare or Zenodo:

- raw RGB and SWIR scene images
- processed patch data
- SWIR-to-RGB task folders
- release manifest
- checksums
- data README
- license file

## Release Package

The public data package should contain:

- `raw/`: original scene-level RGB and five SWIR-band files
- `tasks/swir2rgb_*`: benchmark task folders
- `tasks/rgb2swir_*`: auxiliary reverse-task folders if retained
- `metadata/metadata.csv`
- `metadata/metadata_schema.csv`
- `metadata/scene_conditions_template.csv`
- `metadata/scene_stats.csv`
- `release_manifest.json`
- `README.md`
- `LICENSE`
- `checksums.sha256`

## Data Availability Statement Draft

The M-SWIR dataset will be deposited in Figshare or Zenodo with a DOI before manuscript submission. The GitHub repository at `https://github.com/Du-x25/M-SWIR-Dataset-Paper` provides preprocessing scripts, benchmark protocols, metadata templates, and manuscript source files. The raw and processed images are not stored in GitHub because of file-size constraints. The DOI, license, and final checksum file must be inserted before submission.

## Code Availability Statement Draft

The code used to generate task folders, metadata tables, baseline outputs, benchmark metrics, and manuscript figures is available at `https://github.com/Du-x25/M-SWIR-Dataset-Paper`. External pix2pix dependencies are documented but not vendored into the repository.

## FAIR Audit

- Findable: DOI required before submission.
- Accessible: repository landing page must include data README and license.
- Interoperable: metadata CSV fields are documented in `metadata_schema.csv`.
- Reusable: acquisition protocol, processing commands, split policy, and benchmark metrics are documented.

## Blocking Items Before Submission

- Replace DOI placeholder.
- Decide Figshare versus Zenodo.
- Add final license text.
- Add checksums for released data files.
- Fill physical metadata for existing scenes where lab records are available.
- Fill registration control-point and checkpoint statistics.
