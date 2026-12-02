# Copyright (c) 2026 We Develop Software LLC. All rights reserved.
# Local NuGet SDK/WDK; official Visual Studio driver integration is separate.
[CmdletBinding()]
param(
    [switch]$Build,
    [switch]$InstallVsComponent,
    [string]$VsInstallPath,
    [switch]$InstalledWdk
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$module = Join-Path $repo 'native\windows-bluetooth-telephone'
$driver = Join-Path $module 'driver'
$out = Join-Path $repo 'build\windows-bluetooth-telephone'
$packages = Join-Path $out 'packages'
$version = '10.0.26100.6584' # VS2022 kit; update packages.config and project together.
$sdkVersion = '10.0.26100.0'
$nugetVersion = '6.14.0'
$installer = Join-Path ([Environment]::GetEnvironmentVariable('ProgramFiles(x86)')) 'Microsoft Visual Studio\Installer'
$vswhere = Join-Path $installer 'vswhere.exe'

function Run-Native {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Exe failed (exit $LASTEXITCODE)." }
}

function Get-VsInstallation {
    if (-not (Test-Path -LiteralPath $vswhere -PathType Leaf)) {
        throw 'Visual Studio 2022 with Desktop development with C++ is required (vswhere.exe missing).'
    }
    $json = & $vswhere -products '*' -version '[17.0,18.0)' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -format json
    if ($LASTEXITCODE -ne 0) { throw 'vswhere failed.' }
    $instances = @($json | Out-String | ConvertFrom-Json)
    $instances = @($instances | Where-Object { $_ -and $_.installationPath })
    if ($VsInstallPath) {
        $wanted = [IO.Path]::GetFullPath($VsInstallPath).TrimEnd('\')
        $instances = @($instances | Where-Object { $_.installationPath.TrimEnd('\') -ieq $wanted })
    } elseif ($env:VSINSTALLDIR) {
        $wanted = $env:VSINSTALLDIR.TrimEnd('\')
        $instances = @($instances | Where-Object { $_.installationPath.TrimEnd('\') -ieq $wanted })
    }
    if (-not $instances.Count) {
        throw 'No matching VS 2022 x64 C++ installation. Run from a regular shell or specify -VsInstallPath.'
    }
    return ($instances | Sort-Object { [version]$_.installationVersion } -Descending | Select-Object -First 1)
}
function Test-WdkIntegration {
    param([string]$Path)
    $toolset = Join-Path $Path 'MSBuild\Microsoft\VC\v170\Platforms\x64\PlatformToolsets\WindowsKernelModeDriver10.0'
    return ((Test-Path -LiteralPath (Join-Path $toolset 'Toolset.props') -PathType Leaf) -and
            (Test-Path -LiteralPath (Join-Path $toolset 'Toolset.targets') -PathType Leaf))
}
function Assert-MicrosoftExecutable {
    param([string]$Path)
    $signature = Get-AuthenticodeSignature -LiteralPath $Path
    if ($signature.Status -ne 'Valid' -or $signature.SignerCertificate.Subject -notmatch 'CN=Microsoft Corporation(?:,|$)') {
        throw "NuGet executable did not have a valid Microsoft Authenticode signature: $($signature.Status)"
    }
}
function Restore-Wdk {
    $config = Join-Path $driver 'packages.config'
    $ids = @('Microsoft.Windows.SDK.CPP','Microsoft.Windows.SDK.CPP.x64','Microsoft.Windows.WDK.x64')
    [xml]$manifest = Get-Content -LiteralPath $config -Raw
    foreach ($id in $ids) {
        $entry = @($manifest.packages.package | Where-Object { $_.id -eq $id })
        if ($entry.Count -ne 1 -or $entry[0].version -ne $version) { throw "Package lock mismatch for $id." }
    }
    $required = @(
        "Microsoft.Windows.WDK.x64.$version\build\native\Microsoft.Windows.WDK.x64.props",
        "Microsoft.Windows.SDK.CPP.x64.$version\build\native\Microsoft.Windows.SDK.cpp.x64.props",
        "Microsoft.Windows.SDK.CPP.$version\build\native\Microsoft.Windows.SDK.cpp.props",
        "Microsoft.Windows.SDK.CPP.$version\build\native\Microsoft.Windows.SDK.cpp.targets"
    )
    $missing = @($required | Where-Object { -not (Test-Path -LiteralPath (Join-Path $packages $_) -PathType Leaf) })
    if ($missing.Count) {
        $tools = Join-Path $out 'tools'
        New-Item -ItemType Directory -Force -Path $tools,$packages | Out-Null
        $nuget = Join-Path $tools "nuget-$nugetVersion.exe"
        if (-not (Test-Path -LiteralPath $nuget -PathType Leaf)) {
            $temporary = "$nuget.partial.exe"
            try {
                Write-Host "Downloading NuGet $nugetVersion from Microsoft..."
                [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
                Invoke-WebRequest -UseBasicParsing -Uri "https://dist.nuget.org/win-x86-commandline/v$nugetVersion/nuget.exe" -OutFile $temporary
                Assert-MicrosoftExecutable $temporary
                Move-Item -LiteralPath $temporary -Destination $nuget
            } finally {
                if (Test-Path -LiteralPath $temporary) { Remove-Item -LiteralPath $temporary -Force }
            }
        }
        Assert-MicrosoftExecutable $nuget
        Write-Host "Restoring signed WDK and SDK packages $version..."
        # An empty trustedSigners list makes require-mode reject downloaded
        # packages, often reported by packages.config as "Unable to find version".
        # Keep signature enforcement and the pinned source. Detailed output
        # distinguishes certificate, download, and extraction errors.
        $restoreConfig = Join-Path $driver 'NuGet.Config'
        [xml]$trust = Get-Content -LiteralPath $restoreConfig -Raw
        if (-not $trust.SelectSingleNode('/configuration/trustedSigners/author/certificate') -or
            -not $trust.SelectSingleNode('/configuration/trustedSigners/repository/certificate')) {
            throw 'Missing pinned Microsoft/NuGet.org package signing certificates.'
        }
        Run-Native $nuget @('restore',$config,'-PackagesDirectory',$packages,'-ConfigFile',$restoreConfig,'-Source','https://api.nuget.org/v3/index.json','-NonInteractive','-Verbosity','detailed','-DisableParallelProcessing')
        foreach ($relative in $required) {
            if (-not (Test-Path -LiteralPath (Join-Path $packages $relative) -PathType Leaf)) {
                throw "NuGet restore incomplete: $relative. Inspect or remove only the affected package directory in $packages and rerun."
            }
        }
    }
    Write-Host "WDK/SDK $version ready: $packages"
}

function Initialize-SdkEnvironment {
    # Use the same pinned NuGet SDK for the user-mode C++ worker as for the driver.
    $sdk = Join-Path $packages "Microsoft.Windows.SDK.CPP.$version"
    $sdkX64 = Join-Path $packages "Microsoft.Windows.SDK.CPP.x64.$version"
    $windows = @(Get-ChildItem -LiteralPath $sdk -Filter 'Windows.h' -File -Recurse |
        Where-Object { $_.FullName -match '\\Include\\10\.0\.26100\.0\\um\\Windows\.h$' })
    if ($windows.Count -ne 1) { throw 'Cannot uniquely locate pinned SDK Windows.h.' }
    $includeRoot = Split-Path -Parent $windows[0].DirectoryName
    $include = @('ucrt','shared','um','winrt','cppwinrt' | ForEach-Object {
        $path = Join-Path $includeRoot $_
        if (Test-Path -LiteralPath $path -PathType Container) { $path }
    })
    foreach ($name in @('ucrt','shared','um')) {
        if (-not (Test-Path -LiteralPath (Join-Path $includeRoot $name) -PathType Container)) {
            throw "Pinned SDK include directory missing: $name"
        }
    }
    $kernel = @(Get-ChildItem -LiteralPath $sdkX64 -Filter 'kernel32.lib' -File -Recurse |
        Where-Object { $_.FullName -match '\\um\\x64\\kernel32\.lib$' })
    $ucrt = @(Get-ChildItem -LiteralPath $sdkX64 -Filter 'ucrt.lib' -File -Recurse |
        Where-Object { $_.FullName -match '\\ucrt\\x64\\ucrt\.lib$' })
    if ($kernel.Count -ne 1 -or $ucrt.Count -ne 1) { throw 'Cannot uniquely locate pinned x64 SDK libraries.' }
    $vcInclude = Join-Path $env:VCToolsInstallDir 'include'
    $vcLib = Join-Path $env:VCToolsInstallDir 'lib\x64'
    if (-not (Test-Path -LiteralPath (Join-Path $vcInclude 'vector')) -or
        -not (Test-Path -LiteralPath (Join-Path $vcLib 'libcmt.lib'))) {
        throw 'Missing x64 MSVC C++ toolchain headers or libraries.'
    }
    $env:INCLUDE = (@($vcInclude) + $include) -join ';'
    $env:LIB = (@($vcLib,$kernel[0].DirectoryName,$ucrt[0].DirectoryName)) -join ';'
    $env:LIBPATH = $env:LIB
}

try {
    New-Item -ItemType Directory -Force -Path $out | Out-Null
    if (-not $InstalledWdk) { Restore-Wdk }
    $vs = Get-VsInstallation
    $vsPath = $vs.installationPath
    Write-Host "Visual Studio: $vsPath ($($vs.installationVersion))"
    if (-not (Test-WdkIntegration $vsPath)) {
        if ($InstallVsComponent) {
            $setup = Join-Path $installer 'setup.exe'
            if (-not (Test-Path -LiteralPath $setup -PathType Leaf)) { throw 'Visual Studio Installer setup.exe missing.' }
            $component = if ($vs.productId -eq 'Microsoft.VisualStudio.Product.BuildTools') {
                'Component.Microsoft.Windows.DriverKit.BuildTools'
            } else { 'Component.Microsoft.Windows.DriverKit' }
            Write-Host "Adding Visual Studio WDK integration component $component. Close Visual Studio if requested."
            # Explicit opt-in; no forced application close or restart.
            $arguments = 'modify --installPath "' + $vsPath + '" --add ' + $component + ' --passive --norestart'
            $process = Start-Process -FilePath $setup -ArgumentList $arguments -Verb RunAs -Wait -PassThru
            if ($process.ExitCode -eq 3010 -or $process.ExitCode -eq 1641) {
                throw 'Visual Studio Installer requires a restart. Restart and rerun the build.'
            }
            if ($process.ExitCode -ne 0) { throw "Visual Studio Installer failed (exit $($process.ExitCode))." }
            # setup.exe can return 0 even when a requested component ID is absent.
            # Check the actual toolset before treating installation as successful.
            if (-not (Test-WdkIntegration $vsPath)) {
                throw "Visual Studio Installer returned 0, but $component did not produce the x64 WindowsKernelModeDriver10.0 toolset under $vsPath. Check Windows Driver Kit under Individual components for this VS instance."
            }
        }
        if (-not (Test-WdkIntegration $vsPath)) {
            $message = 'WDK VS integration missing. Run setup-bluetooth-wdk.cmd -InstallVsComponent, or add Windows Driver Kit in Visual Studio Installer. NuGet packages alone do not register WindowsKernelModeDriver10.0.'
            if ($Build) { throw $message }
            Write-Warning $message
            exit 0
        }
    }
    if (-not $Build) { Write-Host 'WDK bootstrap ready. Run build-bluetooth-telephone.cmd.'; exit 0 }

    if ($env:VSINSTALLDIR -and $env:VSINSTALLDIR.TrimEnd('\') -ine $vsPath.TrimEnd('\')) {
        throw 'Open a regular command prompt before switching Visual Studio instances.'
    }
    if (-not ($env:VSINSTALLDIR -and $env:VSCMD_ARG_TGT_ARCH -eq 'x64')) {
        $devshell = Join-Path $vsPath 'Common7\Tools\Microsoft.VisualStudio.DevShell.dll'
        if (-not (Test-Path -LiteralPath $devshell -PathType Leaf)) { throw 'Visual Studio Developer Shell not found.' }
        Import-Module $devshell
        Enter-VsDevShell -VsInstallPath $vsPath -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64'
    }
    Set-Location -LiteralPath $repo
    $msbuild = (Get-Command msbuild.exe -CommandType Application | Select-Object -First 1).Source
    $cl = (Get-Command cl.exe -CommandType Application | Select-Object -First 1).Source
    if ($env:VSCMD_ARG_TGT_ARCH -ne 'x64') { throw 'Expected x64 Visual Studio developer environment.' }

    # Keep official WDK driver properties and validation, not an ad hoc kernel link.
    $useNuGet = if ($InstalledWdk) { 'false' } else { 'true' }
    $msargs = @((Join-Path $driver 'RootsBluetooth.vcxproj'),'/m','/p:Configuration=Release','/p:Platform=x64',"/p:RootsUseNuGetWdk=$useNuGet",'/nologo',"/bl:$out\driver-build.binlog")
    if (-not $InstalledWdk) { $msargs += "/p:WindowsTargetPlatformVersion=$sdkVersion" }
    Run-Native $msbuild $msargs

    if (-not $InstalledWdk) { Initialize-SdkEnvironment }
    $flags = @('/nologo','/EHsc','/std:c++20','/W4','/DUNICODE','/D_UNICODE')
    Run-Native $cl ($flags + @("/Fo$out\probe.obj","/Fe$out\roots-bt-probe.exe",(Join-Path $module 'probe.cpp'),'/link','Bthprops.lib','Setupapi.lib','Advapi32.lib'))
    Run-Native $cl ($flags + @("/Fo$out\bridge.obj","/Fe$out\roots-bt-telephone.exe",(Join-Path $module 'bridge.cpp'),'/link','Bthprops.lib','Setupapi.lib','Ws2_32.lib','Ole32.lib','Propsys.lib','Uuid.lib'))
    Run-Native $cl ($flags + @("/Fo$out\pcm_queue_test.obj","/Fe$out\pcm_queue_test.exe",(Join-Path $module 'tests\pcm_queue_test.cpp')))
    Run-Native (Join-Path $out 'pcm_queue_test.exe') @()
    Write-Host 'Built experimental driver and telephone worker. No driver installation or signing-policy change.'
    exit 0
} catch {
    Write-Host "Bluetooth telephone build: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
