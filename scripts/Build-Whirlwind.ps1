param([ValidateSet('desktop','android','all')][string]$Target='all')
$ErrorActionPreference='Stop'
$root=(Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$crate=Join-Path $root 'native\whirlwind'
# Cargo-installed tools (including cargo-ndk) may not be on PATH when
# Cargo itself comes from Chocolatey or a standalone installer. Keep existing
# PATH precedence, and expose the tool directory only to this build process.
$cargoHomes=@()
if($env:CARGO_HOME){$cargoHomes+= $env:CARGO_HOME}
if($env:USERPROFILE){$cargoHomes+= (Join-Path $env:USERPROFILE '.cargo')}
foreach($homeDir in $cargoHomes){
    $bin=Join-Path $homeDir 'bin'
    if((Test-Path -LiteralPath $bin -PathType Container) -and -not (($env:Path -split ';') -contains $bin)){
        $env:Path="$env:Path;$bin"
    }
}
# Prefer the pinned rustup toolchain when available; otherwise support an
# already-installed modern standalone MSVC Rust (e.g. Chocolatey).
$toolchain='1.100.1-x86_64-pc-windows-msvc'
$rustup=Get-Command rustup -CommandType Application -ErrorAction SilentlyContinue|Select-Object -First 1
$cargoArgs=@()
if($rustup){
    $rustupExe=$rustup.Source
    $installed=@(& $rustupExe toolchain list)
    if($LASTEXITCODE -ne 0){throw 'Could not enumerate installed Rust toolchains.'}
    if(-not ($installed | Where-Object { ($_ -split '\s+')[0] -eq $toolchain })){
        Write-Host "Installing pinned Whirlwind Rust toolchain: $toolchain"
        & $rustupExe toolchain install $toolchain --profile minimal
        if($LASTEXITCODE -ne 0){throw "Could not install Whirlwind Rust toolchain $toolchain."}
    }
    $cargoExe=$rustupExe
    $cargoArgs=@('run',$toolchain,'cargo')
    Write-Host "Whirlwind Rust toolchain: $toolchain"
}else{
    $cargo=Get-Command cargo -CommandType Application -ErrorAction SilentlyContinue|Select-Object -First 1
    $rustc=Get-Command rustc -CommandType Application -ErrorAction SilentlyContinue|Select-Object -First 1
    if(-not $cargo -or -not $rustc){throw 'Install a recent Windows MSVC Rust distribution or rustup from https://rustup.rs/.'}
    $cargoExe=$cargo.Source
    $rustcExe=$rustc.Source
    $compilerInfo=@(& $rustcExe -vV)
    if($LASTEXITCODE -ne 0){throw 'Could not run the standalone Rust compiler.'}
    if($compilerInfo -notcontains 'host: x86_64-pc-windows-msvc'){throw 'Whirlwind desktop builds require x86_64-pc-windows-msvc Rust.'}
    Write-Host "Whirlwind standalone Rust: $rustcExe"
}
$cargoVersion=& $cargoExe @cargoArgs --version
if($LASTEXITCODE -ne 0){throw 'Could not run Whirlwind Cargo.'}
if($cargoVersion -notmatch '^cargo (\d+\.\d+\.\d+)' -or [version]$Matches[1] -lt [version]'1.85.0'){
    throw "Whirlwind requires at least Edition 2024 support (Cargo 1.85 or newer); update Rust or install rustup. Found: $cargoVersion"
}
Write-Host $cargoVersion
Push-Location $crate
try{
    if($Target -in @('desktop','all')){
        & $cargoExe @cargoArgs build --release --bin roots-whirlwind
        if($LASTEXITCODE -ne 0){throw 'Whirlwind desktop build failed'}
    }
    if($Target -in @('android','all')){
        if(-not (Get-Command cargo-ndk -CommandType Application -ErrorAction SilentlyContinue)){
            throw 'Install cargo-ndk with cargo install --locked --version 4.1.2 cargo-ndk, then rerun. The script automatically discovers CARGO_HOME\bin and USERPROFILE\.cargo\bin.'
        }
        $ndk=$env:ANDROID_NDK_HOME
        if(-not $ndk){
            $sdk=$env:ANDROID_HOME
            if(-not $sdk){$sdk=$env:ANDROID_SDK_ROOT}
            if(-not $sdk){
                $local=Join-Path $root 'android\local.properties'
                if(Test-Path $local){
                    $line=Get-Content $local|Where-Object{$_ -match '^\s*sdk\.dir\s*='}|Select-Object -First 1
                    if($line){$sdk=($line -replace '^\s*sdk\.dir\s*=','').Trim().Replace('\:',':').Replace('\\','\')}
                }
            }
            if(-not $sdk){$sdk='G:\sdk'}
            $ndkRoot=Join-Path $sdk 'ndk'
            if(Test-Path $ndkRoot){$ndk=(Get-ChildItem $ndkRoot -Directory|Sort-Object Name -Descending|Select-Object -First 1).FullName}
        }
        if(-not $ndk -or -not(Test-Path (Join-Path $ndk 'source.properties'))){throw 'Set ANDROID_NDK_HOME to an installed Android NDK.'}
        $env:ANDROID_NDK_HOME=$ndk
        $out=Join-Path $root 'android\.roots-whirlwind\jniLibs'
        if($rustup){
            & $rustupExe target add --toolchain $toolchain aarch64-linux-android
            if($LASTEXITCODE -ne 0){throw 'Could not install the Whirlwind Android Rust target.'}
        }else{
            $targetLibDir=& $rustcExe --print target-libdir --target aarch64-linux-android
            if($LASTEXITCODE -ne 0 -or -not $targetLibDir -or -not (Test-Path -LiteralPath $targetLibDir -PathType Container) -or
                -not (Get-ChildItem -LiteralPath $targetLibDir -Filter 'libstd-*.rlib' -ErrorAction SilentlyContinue|Select-Object -First 1)){
                throw 'The standalone Rust installation lacks the aarch64-linux-android standard library. Install rustup for Android builds (desktop-only builds do not require it), then rerun.'
            }
        }
        & $cargoExe @cargoArgs ndk -t arm64-v8a --platform 26 -o $out build --release --lib
        if($LASTEXITCODE -ne 0){throw 'Whirlwind Android build failed'}
        Write-Host "Android native library: $out"
    }
}finally{Pop-Location}
