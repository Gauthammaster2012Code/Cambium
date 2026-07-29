#Requires -Version 5.1
<#
.SYNOPSIS
    Downloads the wild/field-condition datasets used to close the PlantDoc
    domain gap (PlantWild, PlantSeg, FieldPlant), then -- IF at least one
    download succeeds -- runs scripts/augment_merged_dataset.py to expand
    data/merged via same-class mixup/cutmix/color-jitter augmentation.

.DESCRIPTION
    Companion to scripts/download_datasets.ps1 (which handles the core
    Kaggle/GitHub corpora). This script is separate on purpose so it never
    touches your existing catalog or PlantDoc handling.

    Sources:
      - PlantWild  -> HuggingFace dataset (uqtwei2/PlantWild), ~18.5k in-the-
                      wild images, 89 classes. Downloaded via huggingface_hub
                      (pip-installed on the fly if missing) rather than git+lfs,
                      since snapshot_download resolves LFS content over plain
                      HTTPS -- no git-lfs dependency to get wrong.
      - PlantSeg   -> Zenodo record 13762907, ~11.4k in-the-wild images with
                      segmentation masks + 8k healthy images, 115 classes.
                      Downloaded via Zenodo's public REST API (no auth needed).
      - FieldPlant -> Roboflow Universe (plant-disease-detection/fieldplant),
                      5,170 images shot directly in plantations. Roboflow
                      requires a free API key. If -RoboflowApiKey isn't
                      supplied, this dataset is reported as "Manual download
                      required" with the exact browser URL instead of failing
                      the whole run.

    IMPORTANT: none of these three arrive in your data/merged/<disease_id>
    class-folder taxonomy. They land in data/raw/<Dest> as-is. You still need
    to review their label structure and run data/pipeline.py's merge step
    (adding entries to data/class_map.json as needed, same as the existing
    script's note about MultiplePlantDiseases) before they become part of
    training. This script does NOT attempt that merge automatically --
    guessing label mappings without you verifying them risks silently
    mislabeling classes.

    The augmentation step at the end therefore runs against data/merged AS IT
    CURRENTLY STANDS. Re-run scripts/augment_merged_dataset.py again later,
    after you've merged in the new raw sources, to also augment those.

.PARAMETER DestRoot
    Root folder to download into. Defaults to <project root>\data\raw.

.PARAMETER RoboflowApiKey
    Free API key from https://app.roboflow.com -> Settings -> API. Required
    only for the FieldPlant download. Without it, FieldPlant is skipped with
    manual-download instructions.

.PARAMETER Only
    Restrict the run to one or more dataset Ids (plantwild, plantseg,
    fieldplant). Use -List to see Ids.

.PARAMETER Force
    Re-download even if the destination folder already has content.

.PARAMETER SkipAugmentation
    Download only; don't run augment_merged_dataset.py afterwards.

.PARAMETER AugmentMultiplier
    Passed through to augment_merged_dataset.py --multiplier (how many
    augmented variants to generate per original image). Default 3.

.PARAMETER List
    Print the dataset catalog and exit without downloading anything.

.EXAMPLE
    .\download_wild_datasets.ps1
    Downloads PlantWild + PlantSeg (FieldPlant skipped, no API key given),
    then runs augmentation if either succeeded.

.EXAMPLE
    .\download_wild_datasets.ps1 -RoboflowApiKey "abc123" -AugmentMultiplier 4

.EXAMPLE
    .\download_wild_datasets.ps1 -Only plantwild -SkipAugmentation
#>

[CmdletBinding()]
param(
    [string]$DestRoot = (Join-Path (Split-Path -Parent $PSScriptRoot) "data\raw"),
    [string]$RoboflowApiKey,
    [string[]]$Only,
    [switch]$Force,
    [switch]$SkipAugmentation,
    [int]$AugmentMultiplier = 3,
    [switch]$List
)

# ---------------------------------------------------------------------------
# Dataset catalog
# ---------------------------------------------------------------------------

$Datasets = @(
    [PSCustomObject]@{
        Id     = "plantwild"
        Name   = "PlantWild (in-the-wild, 89 classes)"
        Type   = "huggingface"
        Source = "uqtwei2/PlantWild"
        Dest   = "PlantWild"
        Notes  = "~18,542 field-condition images. Largest single wild-image source currently public. Class folders are the raw disease names used by the PlantWild authors -- will need mapping entries in data/class_map.json."
    },
    [PSCustomObject]@{
        Id     = "plantseg"
        Name   = "PlantSeg (in-the-wild, segmentation masks, 115 classes)"
        Type   = "zenodo"
        Source = "13762907"
        Dest   = "PlantSeg"
        Notes  = "~11.4k disease images + 8k healthy images, each with a pixel-level mask. You can use the masks directly for the EDM's Grad-CAM++/Attention Auditor validation, or just the images for plain classification training."
    },
    [PSCustomObject]@{
        Id     = "fieldplant"
        Name   = "FieldPlant (shot in plantations, bbox-annotated)"
        Type   = "roboflow"
        Source = "plant-disease-detection/fieldplant/11"
        Dest   = "FieldPlant"
        Notes  = "5,170 images, YOLOv8 TXT format by default. Requires -RoboflowApiKey; falls back to a manual-download link if not supplied."
    }
)

# ---------------------------------------------------------------------------
# -List mode
# ---------------------------------------------------------------------------

if ($List) {
    Write-Host ""
    Write-Host "Wild-dataset catalog:" -ForegroundColor Cyan
    $Datasets | Select-Object Id, Name, Type, Source | Format-Table -AutoSize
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

function Ensure-PythonPackage {
    param([Parameter(Mandatory)][string]$PackageName, [string]$ImportName = $PackageName)
    $checkCode = "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('$ImportName') else 1)"
    python -c $checkCode 2>$null
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  Installing missing Python package '$PackageName' ..." -ForegroundColor DarkGray
        python -m pip install --quiet $PackageName
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to pip install $PackageName"
        }
    }
}

function Invoke-HuggingFaceDataset {
    param(
        [Parameter(Mandatory)][PSCustomObject]$Dataset,
        [Parameter(Mandatory)][string]$DestPath
    )

    if (-not (Test-CommandExists -Name "python")) {
        return @{ Status = "Skipped"; Detail = "python not found on PATH." }
    }

    if ((Test-DestHasContent -Path $DestPath) -and -not $Force) {
        Write-Host "  [skip-existing] $DestPath already has content (use -Force to re-download)" -ForegroundColor DarkGray
        return @{ Status = "Succeeded"; Detail = "Already present at $DestPath" }
    }

    Ensure-PythonPackage -PackageName "huggingface_hub"
    New-DirIfMissing -Path $DestPath

    Write-Host "  Downloading $($Dataset.Source) via huggingface_hub ..." -ForegroundColor DarkGray
    $pyCode = @"
from huggingface_hub import snapshot_download
path = snapshot_download(repo_id='$($Dataset.Source)', repo_type='dataset', local_dir=r'$DestPath')
print('Downloaded to', path)
"@
    python -c $pyCode 2>&1 | ForEach-Object { Write-Host "    $_" -ForegroundColor DarkGray }

    if ($LASTEXITCODE -ne 0) {
        throw "huggingface_hub snapshot_download failed (exit $LASTEXITCODE). If this is a rate-limit or auth error, try 'huggingface-cli login' first -- PlantWild is a public dataset so this is usually not required."
    }

    if (-not (Test-DestHasContent -Path $DestPath)) {
        throw "Download reported success but $DestPath is empty -- check the HuggingFace repo id is still valid."
    }

    return @{ Status = "Succeeded"; Detail = "Downloaded to $DestPath" }
}

function Invoke-ZenodoDataset {
    param(
        [Parameter(Mandatory)][PSCustomObject]$Dataset,
        [Parameter(Mandatory)][string]$DestPath
    )

    if ((Test-DestHasContent -Path $DestPath) -and -not $Force) {
        Write-Host "  [skip-existing] $DestPath already has content (use -Force to re-download)" -ForegroundColor DarkGray
        return @{ Status = "Succeeded"; Detail = "Already present at $DestPath" }
    }

    New-DirIfMissing -Path $DestPath

    Write-Host "  Querying Zenodo record $($Dataset.Source) ..." -ForegroundColor DarkGray
    $recordUrl = "https://zenodo.org/api/records/$($Dataset.Source)"
    try {
        $record = Invoke-RestMethod -Uri $recordUrl -Method Get
    } catch {
        throw "Failed to query Zenodo API at $recordUrl -- $($_.Exception.Message)"
    }

    if (-not $record.files -or $record.files.Count -eq 0) {
        throw "Zenodo record $($Dataset.Source) returned no files. Check https://zenodo.org/records/$($Dataset.Source) manually."
    }

    foreach ($file in $record.files) {
        $fileName = $file.key
        $fileUrl  = $file.links.self
        $outPath  = Join-Path $DestPath $fileName
        Write-Host "  Downloading $fileName ($([math]::Round($file.size / 1MB, 1)) MB) ..." -ForegroundColor DarkGray
        try {
            Invoke-WebRequest -Uri $fileUrl -OutFile $outPath
        } catch {
            throw "Failed downloading $fileName from $fileUrl -- $($_.Exception.Message)"
        }

        if ($outPath -like "*.zip") {
            Write-Host "  Extracting $fileName ..." -ForegroundColor DarkGray
            Expand-Archive -LiteralPath $outPath -DestinationPath $DestPath -Force
            Remove-Item -LiteralPath $outPath -Force
        }
    }

    return @{ Status = "Succeeded"; Detail = "Downloaded + extracted to $DestPath" }
}

function Invoke-RoboflowDataset {
    param(
        [Parameter(Mandatory)][PSCustomObject]$Dataset,
        [Parameter(Mandatory)][string]$DestPath,
        [string]$ApiKey
    )

    $manualUrl = "https://universe.roboflow.com/plant-disease-detection/fieldplant/dataset/11/download"

    if (-not $ApiKey) {
        return @{
            Status = "Manual"
            Detail = "No -RoboflowApiKey supplied. Get a free key at https://app.roboflow.com (Settings -> API), then re-run with -RoboflowApiKey, OR download directly in your browser: $manualUrl (pick a format like 'yolov8', unzip into $DestPath)"
        }
    }

    if ((Test-DestHasContent -Path $DestPath) -and -not $Force) {
        Write-Host "  [skip-existing] $DestPath already has content (use -Force to re-download)" -ForegroundColor DarkGray
        return @{ Status = "Succeeded"; Detail = "Already present at $DestPath" }
    }

    New-DirIfMissing -Path $DestPath

    # $($Dataset.Source) is "workspace/project/version"
    $parts = $Dataset.Source -split "/"
    $workspace, $project, $version = $parts[0], $parts[1], $parts[2]
    $exportUrl = "https://api.roboflow.com/$workspace/$project/$version/yolov8?api_key=$ApiKey"

    Write-Host "  Requesting export link from Roboflow API ..." -ForegroundColor DarkGray
    try {
        $resp = Invoke-RestMethod -Uri $exportUrl -Method Get
    } catch {
        return @{
            Status = "Manual"
            Detail = "Roboflow API call failed ($($_.Exception.Message)). Download manually instead: $manualUrl"
        }
    }

    $downloadLink = $null
    if ($resp.export -and $resp.export.link) { $downloadLink = $resp.export.link }
    elseif ($resp.link) { $downloadLink = $resp.link }

    if (-not $downloadLink) {
        return @{
            Status = "Manual"
            Detail = "Roboflow API responded but no download link was found in the response (API shape may have changed). Download manually instead: $manualUrl"
        }
    }

    $zipPath = Join-Path $DestPath "fieldplant.zip"
    Write-Host "  Downloading FieldPlant export ..." -ForegroundColor DarkGray
    Invoke-WebRequest -Uri $downloadLink -OutFile $zipPath
    Write-Host "  Extracting ..." -ForegroundColor DarkGray
    Expand-Archive -LiteralPath $zipPath -DestinationPath $DestPath -Force
    Remove-Item -LiteralPath $zipPath -Force

    return @{ Status = "Succeeded"; Detail = "Downloaded + extracted to $DestPath" }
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
}

if (-not $toRun -or $toRun.Count -eq 0) {
    Write-Host "Nothing to do -- no datasets matched the given filters." -ForegroundColor Yellow
    return
}

$Succeeded = New-Object System.Collections.Generic.List[object]
$Manual    = New-Object System.Collections.Generic.List[object]
$Failed    = New-Object System.Collections.Generic.List[object]

foreach ($ds in $toRun) {
    $destPath = Join-Path $DestRoot $ds.Dest
    Write-Host ""
    Write-Host "=== $($ds.Name) [$($ds.Id)] ===" -ForegroundColor Green
    Write-Host "  Type: $($ds.Type)  Source: $($ds.Source)"
    if ($ds.Notes) { Write-Host "  Note: $($ds.Notes)" -ForegroundColor DarkGray }

    try {
        switch ($ds.Type) {
            "huggingface" { $result = Invoke-HuggingFaceDataset -Dataset $ds -DestPath $destPath }
            "zenodo"      { $result = Invoke-ZenodoDataset -Dataset $ds -DestPath $destPath }
            "roboflow"    { $result = Invoke-RoboflowDataset -Dataset $ds -DestPath $destPath -ApiKey $RoboflowApiKey }
            default       { throw "Unknown dataset type '$($ds.Type)'" }
        }

        switch ($result.Status) {
            "Succeeded" {
                Write-Host "  OK: $($result.Detail)" -ForegroundColor Green
                $Succeeded.Add([PSCustomObject]@{ Id = $ds.Id; Name = $ds.Name; Detail = $result.Detail })
            }
            "Manual" {
                Write-Host "  MANUAL STEP NEEDED: $($result.Detail)" -ForegroundColor Magenta
                $Manual.Add([PSCustomObject]@{ Id = $ds.Id; Name = $ds.Name; Instructions = $result.Detail })
            }
        }
    }
    catch {
        Write-Host "  FAILED: $($_.Exception.Message)" -ForegroundColor Red
        $Failed.Add([PSCustomObject]@{ Id = $ds.Id; Name = $ds.Name; Error = $_.Exception.Message })
    }
}

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

Write-Host ""
Write-Host "==================== SUMMARY ====================" -ForegroundColor Cyan

if ($Succeeded.Count -gt 0) {
    Write-Host ""
    Write-Host "Succeeded ($($Succeeded.Count)):" -ForegroundColor Green
    $Succeeded | ForEach-Object { Write-Host "  - $($_.Name) [$($_.Id)] -> $($_.Detail)" }
}
if ($Manual.Count -gt 0) {
    Write-Host ""
    Write-Host "Manual download required ($($Manual.Count)):" -ForegroundColor Magenta
    $Manual | ForEach-Object {
        Write-Host "  - $($_.Name) [$($_.Id)]:"
        Write-Host "      $($_.Instructions)" -ForegroundColor DarkGray
    }
}
if ($Failed.Count -gt 0) {
    Write-Host ""
    Write-Host "Failed ($($Failed.Count)):" -ForegroundColor Red
    $Failed | ForEach-Object { Write-Host "  - $($_.Name) [$($_.Id)]: $($_.Error)" }
}
Write-Host ""
Write-Host "Reminder: newly downloaded sources land in data\raw\<Dest> and are NOT yet part of" -ForegroundColor Yellow
Write-Host "data\merged. Review their label folders, add mappings to data\class_map.json, then" -ForegroundColor Yellow
Write-Host "run data\pipeline.py's merge step before they count toward training." -ForegroundColor Yellow
Write-Host "===================================================" -ForegroundColor Cyan

# ---------------------------------------------------------------------------
# Chain into augmentation, ONLY if at least one download actually succeeded
# ---------------------------------------------------------------------------

if ($SkipAugmentation) {
    Write-Host ""
    Write-Host "-SkipAugmentation set -- not running augment_merged_dataset.py." -ForegroundColor DarkGray
    return
}

if ($Succeeded.Count -eq 0) {
    Write-Host ""
    Write-Host "No downloads succeeded -- skipping augmentation step." -ForegroundColor Yellow
    return
}

if (-not (Test-CommandExists -Name "python")) {
    Write-Host ""
    Write-Host "python not found on PATH -- skipping augmentation step. Run it manually later:" -ForegroundColor Yellow
    Write-Host "  python scripts\augment_merged_dataset.py --multiplier $AugmentMultiplier"
    return
}

Write-Host ""
Write-Host "At least one download succeeded -- running augment_merged_dataset.py ..." -ForegroundColor Cyan
$augScript = Join-Path $PSScriptRoot "augment_merged_dataset.py"
python $augScript --multiplier $AugmentMultiplier

if ($LASTEXITCODE -ne 0) {
    Write-Host "augment_merged_dataset.py exited with code $LASTEXITCODE -- see output above." -ForegroundColor Red
} else {
    Write-Host "Augmentation complete." -ForegroundColor Green
}
