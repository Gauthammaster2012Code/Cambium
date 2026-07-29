<#
Build, validate, and upload the ONNX Runtime model to Hugging Face.

Usage:
  .\scripts\upload_onnx_to_huggingface.ps1
  .\scripts\upload_onnx_to_huggingface.ps1 -RepoId "GRK2012/cambium"
#>
[CmdletBinding()]
param(
    [string]$RepoId = "GRK2012/cambium",
    [string]$Python = "python",
    [string]$Output = "hf_onnx_model",
    [int]$Seed = 42
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

Write-Host "Preparing validated ONNX Runtime CPU model..." -ForegroundColor Cyan
$arguments = @("scripts/prepare_onnx_huggingface.py", "--repo-id", $RepoId, "--output", $Output, "--seed", $Seed)
& $Python @arguments
if ($LASTEXITCODE -ne 0) {
    throw "ONNX preparation or Hugging Face upload failed with exit code $LASTEXITCODE."
}
Write-Host "Model uploaded successfully to Hugging Face repo: $RepoId" -ForegroundColor Green
