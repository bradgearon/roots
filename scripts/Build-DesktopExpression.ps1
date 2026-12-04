[CmdletBinding()]
param([switch]$Force)
$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
$source=Join-Path $root 'native\expression'
$build=Join-Path $root 'build\desktop-expression'
$dll=Join-Path $build 'Release\roots_expression_runtime.dll'
$stamp=Join-Path $build 'source.sha256'
$hostDir=Join-Path $root 'src\Wds.Roots.Host\bin\Release\net9.0'
try {
    $files=@(Get-Item (Join-Path $source 'CMakeLists.txt'))+
        @(Get-ChildItem (Join-Path $source 'include') -File -Recurse)+
        @(Get-ChildItem (Join-Path $source 'src') -File -Recurse)
    $inputs=($files | Sort-Object FullName | ForEach-Object {
        (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash
    }) -join ':'
    if ($Force -or -not (Test-Path $dll) -or -not (Test-Path $stamp) -or (Get-Content $stamp -Raw).Trim() -ne $inputs) {
        $cmake=(Get-Command cmake.exe -ErrorAction SilentlyContinue | Select-Object -First 1).Source
        if (-not $cmake) {
            $vswhere=Join-Path ([Environment]::GetEnvironmentVariable('ProgramFiles(x86)')) 'Microsoft Visual Studio\Installer\vswhere.exe'
            if (Test-Path $vswhere) {
                $vs=& $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.CMake.Project -property installationPath
                if($vs){$cmake=Join-Path ($vs | Select-Object -First 1) 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'}
            }
        }
        if (-not $cmake -or -not (Test-Path $cmake)) {throw 'CMake unavailable.'}
        & $cmake -S $source -B $build -G 'Visual Studio 17 2022' -A x64 -DROOTS_EXPRESSION_TESTS=OFF
        if($LASTEXITCODE -ne 0){throw 'Expression configure failed.'}
        & $cmake --build $build --config Release --target roots_expression_runtime --parallel
        if($LASTEXITCODE -ne 0 -or -not (Test-Path $dll)){throw 'Expression build failed.'}
        Set-Content -LiteralPath $stamp -Value $inputs -Encoding ASCII
    }
    New-Item -ItemType Directory -Force -Path $hostDir | Out-Null
    Copy-Item -LiteralPath $dll -Destination $hostDir -Force
    # Build and stage the same verified dictionary bundled in the Android APK.
    $resourceScript=Join-Path $PSScriptRoot 'Prepare-ExpressionResources.py'
    $resourceDir=Join-Path $build 'resources'
    $cacheDir=Join-Path $root 'build\expression-resources-cache'
    $python=$env:ROOTS_PYTHON
    $pythonArgs=@()
    if(-not $python){
        $found=Get-Command python.exe -ErrorAction SilentlyContinue | Select-Object -First 1
        if($found){$python=$found.Source}
        else{
            $found=Get-Command py.exe -ErrorAction SilentlyContinue | Select-Object -First 1
            if($found){$python=$found.Source;$pythonArgs=@('-3')}
        }
    }
    if(-not $python){throw 'Python 3 is required to provision the English expression resources (or set ROOTS_PYTHON).'}
    & $python @pythonArgs $resourceScript --output $resourceDir --cache $cacheDir
    if($LASTEXITCODE -ne 0){throw 'English expression resource provisioning failed.'}
    $dest=Join-Path $hostDir 'expression-resources'
    New-Item -ItemType Directory -Force -Path $dest | Out-Null
    foreach($name in @('lexicon.tsv','cmudict.dict','WordNet-LICENSE.txt','CMUdict-LICENSE.txt','manifest.json')){
        Copy-Item -LiteralPath (Join-Path $resourceDir $name) -Destination $dest -Force
    }
    Write-Host 'Roots Expression: native provider and English dictionary ready.'
    exit 0
}catch{
    Write-Warning ('Roots desktop Expression: '+$_.Exception.Message)
    # Prevent an incompatible stale provider from being loaded.
    Remove-Item -LiteralPath (Join-Path $hostDir 'roots_expression_runtime.dll') -Force -ErrorAction SilentlyContinue
    exit 1
}
