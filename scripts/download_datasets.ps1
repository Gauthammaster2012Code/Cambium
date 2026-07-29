#Requires -Version 5.1
<#
.SYNOPSIS
    Downloads / clones every dataset referenced by the AI Plant Disease
    Detector project (data/pipeline.py, edm/test_suite/runner.py, and the
    Section 12.3 pest-detection stretch goal).

.DESCRIPTION
    For each dataset in the catalog below:
      - GitHub source   -> git clone (or git pull if already cloned) into data/raw/<Dest>
      - Kaggle source   -> kaggle datasets download -d <slug> --unzip, IF the
                           Kaggle CLI is installed and authenticated.
      - Kaggle CLI missing -> that dataset is SKIPPED (not treated as a fatal
                           error), and reported in the final summary so you
                           can `pip install kaggle` and re-run.
      - No scriptable download path exists (e.g. a dataset's images are only
        reachable via a manual Google Drive confirmation link) -> reported
        in a "Manual download required" section at the end. Nothing is
        silently dropped.

    Verified against live sources 2026-07-19. One correction versus the
    project's own spec doc (Section 14, References): the PlantDoc link
    there (github.com/pratikkayal/PlantDoc-Dataset) is the CROPPED,
    CLASSIFICATION-ONLY release. edm/test_suite/runner.py needs
    train_labels.csv / test_labels.csv with real bounding boxes for the
    Attention Auditor -- that lives in a different repo,
    pratikkayal/PlantDoc-Object-Detection-Dataset, which is what this
    script actually downloads.

.PARAMETER DestRoot
    Root folder to download into. Defaults to <project root>\data\raw,
    matching config/config.yaml's expected raw-data location and
    .gitignore's `data/raw/` entry.

.PARAMETER IncludePest
    Also download the Section 12.3 pest-detection stretch-goal datasets
    (Crop Pest and Disease Dataset, Agricultural Pests Image Dataset, IP102).
    Skipped by default since they are out of the core M1-M7 scope.

.PARAMETER Only
    Restrict the run to one or more dataset Ids. Use -List to see Ids.

.PARAMETER Force
    Re-download / re-clone even if the destination folder already has content.

.PARAMETER List
    Print the dataset catalog (Id, Name, Type, Source, in-scope) and exit
    without downloading anything.

.EXAMPLE
    .\download_datasets.ps1
    Downloads the core M1-M7 datasets only.

.EXAMPLE
    .\download_datasets.ps1 -IncludePest
    Downloads core datasets plus the Section 12.3 pest stretch-goal sources.

.EXAMPLE
    .\download_datasets.ps1 -Only plantdoc,newplantdiseases
    Downloads just those two.

.EXAMPLE
    .\download_datasets.ps1 -List
#>

[CmdletBinding()]
param(
    [string]$DestRoot = (Join-Path (Split-Path -Parent $PSScriptRoot) "data\raw"),
    [switch]$IncludePest,
    [string[]]$Only,
    [switch]$Force,
    [switch]$List
)

# ---------------------------------------------------------------------------
# Dataset catalog
# ---------------------------------------------------------------------------

$Datasets = @(
    [PSCustomObject]@{
        Id         = "plantvillage"
        Name       = "PlantVillage (original)"
        Type       = "kaggle"
        Source     = "emmarex/plantdisease"
        Dest       = "PlantVillage"
        Pest       = $false
        ManualNote = $null
        Notes      = "Optional base corpus. 'newplantdiseases' below is the pre-augmented superset that data/pipeline.py is actually built around -- you likely don't need both."
    },
    [PSCustomObject]@{
        Id         = "newplantdiseases"
        Name       = "New Plant Diseases Dataset (augmented PlantVillage)"
        Type       = "kaggle"
        Source     = "vipoooool/new-plant-diseases-dataset"
        Dest       = "NewPlantDiseasesDataset"
        Pest       = $false
        ManualNote = $null
        Notes      = "Core training corpus (~87k images), already split into train/ and valid/ subfolders."
    },
    [PSCustomObject]@{
        Id         = "multipleplantdiseases"
        Name       = "MultiplePlantDiseases"
        Type       = "kaggle"
        Source     = "samareshkumar/multipleplantdiseases"
        Dest       = "MultiplePlantDiseases"
        Pest       = $false
        ManualNote = $null
        Notes      = "Core training corpus, multi-crop (13 crops incl. bottle gourd, cabbage, etc.). Verify its class-folder names against data/class_map.json before merging -- some will need new entries added to build_class_map()."
    },
    [PSCustomObject]@{
        Id         = "plantdoc"
        Name       = "PlantDoc (Object Detection release, bbox-annotated)"
        Type       = "github"
        Source     = "https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset.git"
        Dest       = "PlantDoc"
        Pest       = $false
        ManualNote = $null
        Notes      = "Held-out field-condition test set for the Attention Auditor. Ships train_labels.csv / test_labels.csv in the exact TF-OD CSV schema edm/test_suite/runner.py expects. Images (~2.5k) are versioned in the repo itself, so a plain git clone is sufficient -- no separate image download needed."
    },
    [PSCustomObject]@{
        Id         = "croppestdisease"
        Name       = "Crop Pest and Disease Dataset"
        Type       = "kaggle"
        Source     = "irakozekelly/crop-pest-and-disease-dataset"
        Dest       = "CropPestAndDisease"
        Pest       = $true
        ManualNote = $null
        Notes      = "Stretch goal (spec Section 12.3). Primary pest source -- Cashew/Cassava/Maize/Tomato, expert-validated, pre-augmented to ~103k images."
    },
    [PSCustomObject]@{
        Id         = "agriculturalpests"
        Name       = "Agricultural Pests Image Dataset"
        Type       = "kaggle"
        Source     = "vencerlanz09/agricultural-pests-image-dataset"
        Dest       = "AgriculturalPests"
        Pest       = $true
        ManualNote = $null
        Notes      = "Stretch goal (spec Section 12.3). Supplementary insect-species coverage beyond the 4 crops above."
    },
    [PSCustomObject]@{
        Id         = "ip102"
        Name       = "IP102 Insect Pest Recognition Benchmark"
        Type       = "github"
        Source     = "https://github.com/xpwu95/IP102.git"
        Dest       = "IP102"
        Pest       = $true
        ManualNote = "The GitHub repo only contains code, the class taxonomy (classes.txt), and bounding-box annotation files -- NOT the ~75,000 actual images. Those are distributed separately via Google Drive / AliyunDrive links in the repo's own README, which require manual confirmation-page clicks and cannot be fetched by any script. After this script clones the repo, open data\raw\IP102\README.md yourself and follow the Drive link."
        Notes      = "Academic reference set (spec Section 12.3). Framed around identifying the insect itself rather than leaf damage -- treat as supplementary, not primary, per the spec's own recommendation."
    }
)

# ---------------------------------------------------------------------------
# -List mode
# ---------------------------------------------------------------------------

if ($List) {
    Write-Host ""
    Write-Host "Dataset catalog:" -ForegroundColor Cyan
    $Datasets |
        Select-Object Id, Name, Type, Source, @{N = "InScopeByDefault"; E = { -not $_.Pest } } |
        Format-Table -AutoSize
    Write-Host "Pest-detection stretch-goal datasets (Pest=$true) are skipped unless -IncludePest is passed." -ForegroundColor DarkGray
    return
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

function Test-CommandExists {
    param([Parameter(Mandatory)][string]$Name)
    return [bool](Get-Command -Name $Name -ErrorAction SilentlyContinue)
}

function New-DirIfMissing {
    param([Parameter(Mandatory)][string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) {
        New-Item -ItemType Directory -Path $Path -Force | Out-Null
    }
}

function Test-DestHasContent {
    param([Parameter(Mandatory)][string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) { return $false }
    $items = Get-ChildItem -LiteralPath $Path -Force -ErrorAction SilentlyContinue
    return [bool]($items -and $items.Count -gt 0)
}

function Invoke-GitHubDataset {
    param(
        [Parameter(Mandatory)][PSCustomObject]$Dataset,
        [Parameter(Mandatory)][string]$DestPath
    )

    if ((Test-DestHasContent -Path $DestPath) -and -not $Force) {
        Write-Host "  [skip-existing] $DestPath already has content (use -Force to re-sync)" -ForegroundColor DarkGray
        if (Test-Path (Join-Path $DestPath ".git")) {
            Write-Host "  Pulling latest changes..." -ForegroundColor DarkGray
            git -C $DestPath pull --ff-only 2>&1 | ForEach-Object { Write-Host "    $_" -ForegroundColor DarkGray }
        }
        return @{ Status = "Succeeded"; Detail = "Already present at $DestPath" }
    }

    New-DirIfMissing -Path (Split-Path -Parent $DestPath)
    if (Test-Path -LiteralPath $DestPath) {
        Remove-Item -LiteralPath $DestPath -Recurse -Force
    }

    Write-Host "  Cloning $($Dataset.Source) ..." -ForegroundColor DarkGray
    git clone --depth 1 $Dataset.Source $DestPath 2>&1 | ForEach-Object { Write-Host "    $_" -ForegroundColor DarkGray }

    if ($LASTEXITCODE -ne 0) {
        throw "git clone exited with code $LASTEXITCODE"
    }

    return @{ Status = "Succeeded"; Detail = "Cloned to $DestPath" }
}

function Invoke-KaggleDataset {
    param(
        [Parameter(Mandatory)][PSCustomObject]$Dataset,
        [Parameter(Mandatory)][string]$DestPath
    )

    if (-not (Test-CommandExists -Name "kaggle")) {
        return @{ Status = "Skipped"; Detail = "Kaggle CLI not found on PATH. Install with: pip install kaggle" }
    }

    if ((Test-DestHasContent -Path $DestPath) -and -not $Force) {
        Write-Host "  [skip-existing] $DestPath already has content (use -Force to re-download)" -ForegroundColor DarkGray
        return @{ Status = "Succeeded"; Detail = "Already present at $DestPath" }
    }

    $kaggleCredPath = Join-Path $env:USERPROFILE ".kaggle\kaggle.json"
    if (-not (Test-Path -LiteralPath $kaggleCredPath)) {
        Write-Host "  [warn] $kaggleCredPath not found -- Kaggle CLI may not be authenticated. Attempting anyway." -ForegroundColor Yellow
    }

    New-DirIfMissing -Path $DestPath

    Write-Host "  Downloading $($Dataset.Source) via Kaggle CLI ..." -ForegroundColor DarkGray
    kaggle datasets download -d $Dataset.Source -p $DestPath --unzip 2>&1 |
        ForEach-Object { Write-Host "    $_" -ForegroundColor DarkGray }

    if ($LASTEXITCODE -ne 0) {
        throw "kaggle datasets download exited with code $LASTEXITCODE (check that $kaggleCredPath exists and is valid -- run 'kaggle datasets list' to test authentication)"
    }

    return @{ Status = "Succeeded"; Detail = "Downloaded + unzipped to $DestPath" }
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

New-DirIfMissing -Path $DestRoot
Write-Host "Dataset root: $DestRoot" -ForegroundColor Cyan

$toRun = $Datasets
if ($Only) {
    $toRun = $Datasets | Where-Object { $Only -contains $_.Id }
    $unknownIds = $Only | Where-Object { $_ -notin $Datasets.Id }
    foreach ($u in $unknownIds) {
        Write-Host "Unknown dataset id '$u' (ignored). Run with -List to see valid ids." -ForegroundColor Yellow
    }
} elseif (-not $IncludePest) {
    $toRun = $Datasets | Where-Object { -not $_.Pest }
}

if (-not $toRun -or $toRun.Count -eq 0) {
    Write-Host "Nothing to do -- no datasets matched the given filters." -ForegroundColor Yellow
    return
}

$Succeeded = New-Object System.Collections.Generic.List[object]
$Skipped   = New-Object System.Collections.Generic.List[object]
$Failed    = New-Object System.Collections.Generic.List[object]
$Manual    = New-Object System.Collections.Generic.List[object]

foreach ($ds in $toRun) {
    $destPath = Join-Path $DestRoot $ds.Dest
    Write-Host ""
    Write-Host "=== $($ds.Name) [$($ds.Id)] ===" -ForegroundColor Green
    Write-Host "  Type: $($ds.Type)  Source: $($ds.Source)"
    if ($ds.Notes) { Write-Host "  Note: $($ds.Notes)" -ForegroundColor DarkGray }

    try {
        switch ($ds.Type) {
            "github" { $result = Invoke-GitHubDataset -Dataset $ds -DestPath $destPath }
            "kaggle" { $result = Invoke-KaggleDataset -Dataset $ds -DestPath $destPath }
            default  { throw "Unknown dataset type '$($ds.Type)'" }
        }

        switch ($result.Status) {
            "Succeeded" {
                Write-Host "  OK: $($result.Detail)" -ForegroundColor Green
                $Succeeded.Add([PSCustomObject]@{ Id = $ds.Id; Name = $ds.Name; Detail = $result.Detail })
            }
            "Skipped" {
                Write-Host "  SKIPPED: $($result.Detail)" -ForegroundColor Yellow
                $Skipped.Add([PSCustomObject]@{ Id = $ds.Id; Name = $ds.Name; Reason = $result.Detail })
            }
        }
    }
    catch {
        Write-Host "  FAILED: $($_.Exception.Message)" -ForegroundColor Red
        $Failed.Add([PSCustomObject]@{ Id = $ds.Id; Name = $ds.Name; Error = $_.Exception.Message })
    }

    if ($ds.ManualNote) {
        $Manual.Add([PSCustomObject]@{ Id = $ds.Id; Name = $ds.Name; Instructions = $ds.ManualNote })
    }
}

# ---------------------------------------------------------------------------
# Summary report
# ---------------------------------------------------------------------------

Write-Host ""
Write-Host "==================== SUMMARY ====================" -ForegroundColor Cyan

if ($Succeeded.Count -gt 0) {
    Write-Host ""
    Write-Host "Succeeded ($($Succeeded.Count)):" -ForegroundColor Green
    $Succeeded | ForEach-Object { Write-Host "  - $($_.Name) [$($_.Id)] -> $($_.Detail)" }
}

if ($Skipped.Count -gt 0) {
    Write-Host ""
    Write-Host "Skipped ($($Skipped.Count)):" -ForegroundColor Yellow
    $Skipped | ForEach-Object { Write-Host "  - $($_.Name) [$($_.Id)]: $($_.Reason)" }
}

if ($Failed.Count -gt 0) {
    Write-Host ""
    Write-Host "Failed ($($Failed.Count)):" -ForegroundColor Red
    $Failed | ForEach-Object { Write-Host "  - $($_.Name) [$($_.Id)]: $($_.Error)" }
}

if ($Manual.Count -gt 0) {
    Write-Host ""
    Write-Host "Manual download required ($($Manual.Count)):" -ForegroundColor Magenta
    $Manual | ForEach-Object {
        Write-Host "  - $($_.Name) [$($_.Id)]:"
        Write-Host "      $($_.Instructions)" -ForegroundColor DarkGray
    }
}

Write-Host ""
Write-Host "===================================================" -ForegroundColor Cyan

if ($Skipped.Count -gt 0 -and ($Skipped | Where-Object { $_.Reason -like "*Kaggle CLI not found*" })) {
    Write-Host ""
    Write-Host "Tip: install the Kaggle CLI and authenticate to unlock the skipped datasets:" -ForegroundColor Cyan
    Write-Host "  pip install kaggle"
    Write-Host "  Then place your API token at `$env:USERPROFILE\.kaggle\kaggle.json"
    Write-Host "  (Kaggle account -> Settings -> API -> Create New Token)"
    Write-Host "  Re-run this script afterwards; already-downloaded datasets are skipped automatically."
}
