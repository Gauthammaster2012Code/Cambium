<#
Download public plant-disease datasets for field adaptation.

Examples:
  .\scripts\download_training_datasets.ps1
  .\scripts\download_training_datasets.ps1 -PlantPathologyKaggleSlug owner/dataset
  .\scripts\download_training_datasets.ps1 -RoseArchiveUrl https://.../rose.zip

The script does not silently guess protected download URLs. Kaggle datasets
require an authenticated Kaggle CLI; Mendeley archives require their exact
download URL from the dataset page.
#>
[CmdletBinding()]
param(
    [string]$OutputRoot = "data\external",
    [switch]$SkipPlantDoc,
    [switch]$SkipPlantVillage,
    [string]$PlantPathologyKaggleSlug,
    [string]$RoseArchiveUrl
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$OutputRoot = Join-Path $Root $OutputRoot
New-Item -ItemType Directory -Force -Path $OutputRoot | Out-Null

function Invoke-GitDataset([string]$Url, [string]$Destination) {
    if (Test-Path (Join-Path $Destination ".git")) {
        Write-Host "Already present: $Destination" -ForegroundColor DarkGray
        return
    }
    if (Test-Path $Destination) {
        throw "Destination exists but is not a Git repository: $Destination"
    }
    Write-Host "Cloning $Url ..." -ForegroundColor Cyan
    git clone --depth 1 $Url $Destination
    if ($LASTEXITCODE -ne 0) { throw "git clone failed for $Url" }
}

if (-not $SkipPlantDoc) {
    Invoke-GitDataset `
        "https://github.com/pratikkayal/PlantDoc-Dataset.git" `
        (Join-Path $OutputRoot "PlantDoc")
}

if (-not $SkipPlantVillage) {
    Invoke-GitDataset `
        "https://github.com/spMohanty/PlantVillage-Dataset.git" `
        (Join-Path $OutputRoot "PlantVillage")
}

if ($PlantPathologyKaggleSlug) {
    if (-not (Get-Command kaggle -ErrorAction SilentlyContinue)) {
        throw "Kaggle CLI is not installed. Install it with: pip install kaggle"
    }
    $destination = Join-Path $OutputRoot "PlantPathology2020"
    New-Item -ItemType Directory -Force -Path $destination | Out-Null
    Write-Host "Downloading Kaggle dataset $PlantPathologyKaggleSlug ..." -ForegroundColor Cyan
    kaggle datasets download -d $PlantPathologyKaggleSlug -p $destination --unzip
    if ($LASTEXITCODE -ne 0) { throw "Kaggle download failed. Run 'kaggle auth login' first." }
}

if ($RoseArchiveUrl) {
    $destination = Join-Path $OutputRoot "RoseLeafInsight.zip"
    Write-Host "Downloading RoseLeafInsight archive ..." -ForegroundColor Cyan
    Invoke-WebRequest -Uri $RoseArchiveUrl -OutFile $destination
    if (-not (Get-Command tar -ErrorAction SilentlyContinue)) {
        throw "tar is required to extract the rose archive."
    }
    tar -xf $destination -C $OutputRoot
    if ($LASTEXITCODE -ne 0) { throw "Rose archive extraction failed." }
}

@"
Downloaded dataset sources into: $OutputRoot

Next step: inspect labels and copy only verified images into a curated folder:
  data/field_adaptation/<existing_class_name>/image.jpg

Do not train directly on the raw downloads. PlantVillage is mostly controlled
background imagery, and Kaggle/Mendeley label names need mapping first.
"@ | Write-Host
