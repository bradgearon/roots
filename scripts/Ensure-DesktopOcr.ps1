[CmdletBinding()]
param()
$ErrorActionPreference='Stop'

function Test-OcrDirectory([string]$directory) {
    if ([string]::IsNullOrWhiteSpace($directory) -or -not [IO.Path]::IsPathRooted($directory)) { return $false }
    if (-not (Test-Path -LiteralPath $directory -PathType Container)) { return $false }
    $dll=Get-ChildItem -LiteralPath $directory -File -Filter '*tesseract*.dll' -ErrorAction SilentlyContinue | Select-Object -First 1
    return ($null -ne $dll -and (Test-Path -LiteralPath (Join-Path $directory 'tessdata\eng.traineddata') -PathType Leaf))
}

function Get-GitBlobHash([string]$file) {
    $bytes=[IO.File]::ReadAllBytes($file)
    $header=[Text.Encoding]::ASCII.GetBytes("blob $($bytes.Length)" + [char]0)
    $sha=[Security.Cryptography.SHA1]::Create()
    try {
        [void]$sha.TransformBlock($header,0,$header.Length,$header,0)
        [void]$sha.TransformFinalBlock($bytes,0,$bytes.Length)
        return ([BitConverter]::ToString($sha.Hash)).Replace('-','').ToLowerInvariant()
    } finally { $sha.Dispose() }
}

function Ensure-LanguageData([string]$directory) {
    $languages=$env:ROOTS_OCR_LANG
    if([string]::IsNullOrWhiteSpace($languages)) { return }
    if($languages -eq 'ja' -or $languages -eq 'jpn') { $languages='jpn+eng' }
    if($languages -eq 'en') { $languages='eng' }
    if($languages.Length -gt 96 -or $languages -notmatch '^[a-zA-Z0-9_]+(\+[a-zA-Z0-9_]+)*$') {
        throw 'Invalid ROOTS_OCR_LANG.'
    }
    $requested=@($languages -split '\+')
    $installed=Join-Path $directory 'tessdata'
    if($env:ROOTS_TESSDATA_DIR) {
        if(-not [IO.Path]::IsPathRooted($env:ROOTS_TESSDATA_DIR)){throw 'ROOTS_TESSDATA_DIR must be absolute.'}
        foreach($lang in $requested) {
            if(-not (Test-Path -LiteralPath (Join-Path $env:ROOTS_TESSDATA_DIR "$lang.traineddata") -PathType Leaf)) {
                throw "Configured ROOTS_TESSDATA_DIR lacks $lang.traineddata; custom data not modified."
            }
        }
        Write-Host "Roots OCR: configured language data $languages."
        return
    }
    $allInstalled=$true
    foreach($lang in $requested) {
        if(-not (Test-Path -LiteralPath (Join-Path $installed "$lang.traineddata") -PathType Leaf)) { $allInstalled=$false }
    }
    if($allInstalled){Write-Host "Roots OCR: installed language data $languages.";return}

    # Only an explicitly requested missing Japanese pack is provisioned.
    # Tesseract binary, PLaMo, llama.cpp and all existing model files stay unchanged.
    $cache=Join-Path $env:LOCALAPPDATA 'Roots\models\tessdata'
    [void](New-Item -ItemType Directory -Force -Path $cache)
    $pins=@{jpn='c4178f89991bde90b7fdc647e3e1901868423bd0';jpn_vert='43f38defe4b83588876d0d7a6dee928be1b73af0'}
    $revision='65727574dfcd264acbb0c3e07860e4e9e9b22185'
    foreach($lang in $requested) {
        $name="$lang.traineddata"
        $destination=Join-Path $cache $name
        $source=Join-Path $installed $name
        if(Test-Path -LiteralPath $destination -PathType Leaf) {
            if($pins.ContainsKey($lang) -and -not (Test-Path -LiteralPath $source -PathType Leaf) -and
                (Get-GitBlobHash $destination) -ne $pins[$lang]) {
                throw "Existing cached $name does not match the pinned model; not overwriting it."
            }
            continue
        }
        if(Test-Path -LiteralPath $source -PathType Leaf) {
            Copy-Item -LiteralPath $source -Destination $destination
            continue
        }
        if(-not $pins.ContainsKey($lang)){throw "Install $name or set ROOTS_TESSDATA_DIR; this pack is not provisioned automatically."}
        $temporary="$destination.$([Guid]::NewGuid().ToString('N')).tmp"
        try {
            Write-Host "Roots OCR: downloading requested $name from pinned tessdata_fast 4.1.0."
            Invoke-WebRequest -UseBasicParsing -Uri "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/$revision/$name" -OutFile $temporary -TimeoutSec 90
            if((Get-GitBlobHash $temporary) -ne $pins[$lang]){throw "Pinned Git blob integrity check failed for $name."}
            Move-Item -LiteralPath $temporary -Destination $destination
        } finally {
            if(Test-Path -LiteralPath $temporary){Remove-Item -LiteralPath $temporary -Force}
        }
    }
    Write-Host "Roots OCR: local requested language data $languages ready."
}
try {
    if ($env:ROOTS_TESSERACT_DIR) {
        if (-not (Test-OcrDirectory $env:ROOTS_TESSERACT_DIR)) {
            throw 'ROOTS_TESSERACT_DIR is not a complete installation. Correct it or unset it; not overriding a custom installation.'
        }
        $directory=$env:ROOTS_TESSERACT_DIR
        Write-Host 'Roots OCR: using configured local Tesseract.'
    } else {
        $directory=Join-Path $env:ProgramFiles 'Tesseract-OCR'
        if (-not (Test-OcrDirectory $directory)) {
            $winget=(Get-Command winget.exe -ErrorAction SilentlyContinue | Select-Object -First 1).Source
            if (-not $winget) { throw 'Windows Package Manager (winget) is unavailable.' }
            Write-Host 'Roots OCR: installing Tesseract 5 through Windows Package Manager. Windows may request installation approval.'
            & $winget install --id UB-Mannheim.TesseractOCR --exact --source winget --version 5.4.0.20240606 --silent --accept-package-agreements --accept-source-agreements --disable-interactivity
            $result=$LASTEXITCODE
            if (-not (Test-OcrDirectory $directory)) { throw "Tesseract installation is not complete (winget exit $result)." }
        }
        Write-Host 'Roots OCR: using installed Tesseract.'
    }
    Ensure-LanguageData $directory
    exit 0
} catch {
    Write-Warning ("Roots OCR: "+$_.Exception.Message)
    exit 1
}
