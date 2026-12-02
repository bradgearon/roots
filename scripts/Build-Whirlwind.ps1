param([ValidateSet('desktop','android','all')][string]$Target='all')
$ErrorActionPreference='Stop'
$root=(Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$crate=Join-Path $root 'native\whirlwind'
# Iroh and its dependencies require newer Rust than the legacy 1.82 toolchain.
# Pin the compiler for this build only; do not change rustup defaults or update other projects.
$toolchain='1.100.1-x86_64-pc-windows-msvc'
if(-not (Get-Command rustup -ErrorAction SilentlyContinue)){throw 'Install rustup from https://rustup.rs/ before building Whirlwind (Windows MSVC).'}
$installed=@(& rustup toolchain list)
if($LASTEXITCODE -ne 0){throw 'Could not enumerate installed Rust toolchains.'}
if(-not ($installed | Where-Object { ($_ -split '\s+')[0] -eq $toolchain })){
    Write-Host "Installing pinned Whirlwind Rust toolchain: $toolchain"
    & rustup toolchain install $toolchain --profile minimal
    if($LASTEXITCODE -ne 0){throw "Could not install Whirlwind Rust toolchain $toolchain."}
}
Write-Host "Whirlwind Rust toolchain: $toolchain"
& rustup run $toolchain cargo --version
if($LASTEXITCODE -ne 0){throw "Could not run Cargo from $toolchain."}
Push-Location $crate
try{
    if($Target -in @('desktop','all')){
        & rustup run $toolchain cargo build --release --bin roots-whirlwind
        if($LASTEXITCODE -ne 0){throw 'Whirlwind desktop build failed'}
    }
    if($Target -in @('android','all')){
        if(-not (Get-Command cargo-ndk -ErrorAction SilentlyContinue)){throw "Install cargo-ndk explicitly with rustup run $toolchain cargo install cargo-ndk, then rerun."}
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
        & rustup target add --toolchain $toolchain aarch64-linux-android
        if($LASTEXITCODE -ne 0){throw 'Could not install the Whirlwind Android Rust target.'}
        & rustup run $toolchain cargo ndk -t arm64-v8a -p 26 -o $out build --release --lib
        if($LASTEXITCODE -ne 0){throw 'Whirlwind Android build failed'}
        Write-Host "Android native library: $out"
    }
}finally{Pop-Location}
