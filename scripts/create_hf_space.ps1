[CmdletBinding()]
param(
    [string]$RepoId = "GRK2012/cambium-space",
    [string]$HfCommand = "hf"
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
& $HfCommand repos create $RepoId --repo-type space --space-sdk gradio --exist-ok
if ($LASTEXITCODE -ne 0) { throw "Could not create Space repository." }
& $HfCommand upload $RepoId .\hf_space . --repo-type space --commit-message "Create CPU ONNX Runtime inference Space"
if ($LASTEXITCODE -ne 0) { throw "Could not upload Space files." }
Write-Host "Space ready: https://huggingface.co/spaces/$RepoId" -ForegroundColor Green
