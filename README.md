# korea-university-attrition-urban-rural-inla

Analysis code: Urban-rural stratified and Bayesian spatiotemporal analysis of university student attrition in South Korea (2015-2025)

## Overview
This repository provides the **analysis and visualization code only** for reproducing the statistical models, sensitivity analyses, and figures.

- **Author**: Seongdae Kim (Assistant Research Professor, SNU College, Seoul National University)
- **Contact**: kimsd@snu.ac.kr
- **License**: MIT
- **Zenodo Archive DOI**: Zenodo software archive (MIT license; DOI linked upon Zenodo publication)

## Data Policy (Code Only)
In accordance with reproducibility and data-redistribution best practices, **no raw data, merged panels, result tables, or manuscript text** are included in this repository. All underlying administrative statistics are publicly obtainable from official South Korean government portals:
- Higher Education in Korea (AcademyInfo, `academyinfo.go.kr`)
- School Information Disclosure (SchoolInfo, `schoolinfo.go.kr`)
- Korean Statistical Information Service (KOSIS, `kosis.kr`)
- NEIS Open Education Data Portal (`open.neis.go.kr`)
- National Tax Service Statistical Yearbook (`tasis.nts.go.kr`)

## Environment Setup
Set the following environment variables before running the scripts:
```bash
export SNU_CTL_BASE="/path/to/local/project_root"
export KOREA_SIGUNGU_GPKG="/path/to/korea_sigungu_229.gpkg"
export OPEN_API_KEY="your_official_open_api_key"
```

## Scripts Included
- `scripts/04_paper2_attrition_urbanrural_and_panel.py`
- `scripts/05_run_inla_playbook_full_suite_P1_P2_P3.R`
- `scripts/06_make_publication_figures_P1_P2_P3.py`
- `scripts/23_run_inla_benchmark_upgrade_P1_P4.R`
- `scripts/24_audit_data_quality_all4.py`
- `scripts/32_make_p1_p2_national_gis_maps.py`
- `scripts/33_run_playbook17_33_highway_sens_P1_P4.R`
