# Optional Zemax/OpticStudio Integration

This is an optional integration pipeline.

Requirements:
- Windows
- licensed Ansys Zemax OpticStudio
- ZOS-API access

This integration is **not required** for the core Raman pipeline.

## Purpose
Provide a clean path to export real optical metrics from OpticStudio and connect them to Raman robustness analysis.

## What is included
- Python ZOS-API export template (`zos_api_python/`).
- C++ ZOS-API template (`zos_api_cpp/`).
- Example metrics CSV schema (`example_outputs/`).
- Ingestion compatibility with project robustness analysis scripts.

## Honesty policy
- No fake real Zemax metrics are generated in this pipeline.
- If real exports are missing, ingestion scripts exit with clear guidance.
- The base project results do not claim Zemax execution.

## Workflow
Zemax model  
→ ZOS-API export  
→ `zemax_optical_metrics.csv`  
→ Raman robustness ingestion  
→ optical engineering summary
