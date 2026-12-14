param(
    [string]$Sdk = "G:\sdk",
    [string]$Ndk,
    [string]$OrtRoot,
    [switch]$NoOnnx,
    [switch]$Vulkan,
    [switch]$Push
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Sdk = (Resolve-Path $Sdk).Path
if (-not $Ndk) {
    $Ndk = Get-ChildItem (Join-Path $Sdk 'ndk') -Directory |
        Where-Object { Test-Path (Join-Path $_.FullName 'build/cmake/android.toolchain.cmake') } |
        Sort-Object { try { [version]($_.Name.Split('-')[0]) } catch { [version]'0.0' } } -Descending |
        Select-Object -First 1 -ExpandProperty FullName
}
if (-not $Ndk) { throw 'Install an Android NDK or supply -Ndk.' }
$Ndk = (Resolve-Path $Ndk).Path
$cmakePack = Get-ChildItem (Join-Path $Sdk 'cmake') -Directory -ErrorAction SilentlyContinue |
    Where-Object { Test-Path (Join-Path $_.FullName 'bin/cmake.exe') } |
    Sort-Object { try { [version]($_.Name.Split('-')[0]) } catch { [version]'0.0' } } -Descending |
    Select-Object -First 1
$cmake = if ($cmakePack) { Join-Path $cmakePack.FullName 'bin/cmake.exe' } else { (Get-Command cmake).Source }
$ninja = if ($cmakePack -and (Test-Path (Join-Path $cmakePack.FullName 'bin/ninja.exe'))) {
    Join-Path $cmakePack.FullName 'bin/ninja.exe'
} else { (Get-Command ninja).Source }
if ($NoOnnx -and $OrtRoot) { throw '-NoOnnx and -OrtRoot are mutually exclusive.' }
if (-not $NoOnnx) {
    if (-not $OrtRoot) {
        $OrtRoot = Join-Path $root 'build/ort-android-1.23.2'
        if (-not (Test-Path (Join-Path $OrtRoot 'headers/onnxruntime_cxx_api.h'))) {
            $zip = Join-Path $root 'build/onnxruntime-android-1.23.2.zip'
            New-Item -ItemType Directory -Force (Split-Path $zip) | Out-Null
            $rel = 'com/microsoft/onnxruntime/onnxruntime-android/1.23.2/onnxruntime-android-1.23.2.aar'
            $downloaded = $false
            foreach ($mirror in @('https://repo.maven.apache.org/maven2','https://repo1.maven.org/maven2','https://maven-central.storage-download.googleapis.com/maven2')) {
                try {
                    Invoke-WebRequest -Uri "$mirror/$rel" -OutFile "$zip.tmp" -UseBasicParsing -TimeoutSec 180
                    Move-Item -Force "$zip.tmp" $zip
                    $downloaded = $true; break
                } catch { Write-Warning "ORT mirror failed: $mirror" }
            }
            if (-not $downloaded) { throw 'ONNX AAR unavailable; retry, provide -OrtRoot, or explicitly use -NoOnnx.' }
            Expand-Archive -LiteralPath $zip -DestinationPath $OrtRoot -Force
        }
    }
    $OrtRoot = (Resolve-Path $OrtRoot).Path
    if (-not (Test-Path (Join-Path $OrtRoot 'jni/arm64-v8a/libonnxruntime.so'))) { throw 'ORT ARM64 library missing.' }
}
$profile = if ($Vulkan) {'vulkan'} else {'cpu'}
$build = Join-Path $root "build/mobile-api-$profile"
$source = Join-Path $root 'native/android-model-api'
$native = $build
$extra = @()
if ($Vulkan) {
    if (-not $env:VULKAN_SDK) { throw 'Set VULKAN_SDK to the host Vulkan SDK.' }
    $source = Join-Path $root 'android/contextual-overlay/src/main/cpp'
    $native = Join-Path $build 'roots-mobile-model-api'
    $extra += @('-DROOTS_ENABLE_VULKAN=ON','-DROOTS_MOBILE_BUILD_NATIVE_API=ON','-DROOTS_ENABLE_TREE=OFF',"-DROOTS_VULKAN_SDK=$env:VULKAN_SDK")
}
$ortArg = if ($NoOnnx) { '-DROOTS_MOBILE_ORT_ROOT=' } else { "-DROOTS_MOBILE_ORT_ROOT=$OrtRoot" }
& $cmake -S $source -B $build -G Ninja "-DCMAKE_MAKE_PROGRAM=$ninja" `
    "-DCMAKE_TOOLCHAIN_FILE=$Ndk/build/cmake/android.toolchain.cmake" `
    -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 -DANDROID_STL=c++_shared `
    -DCMAKE_BUILD_TYPE=Release -DROOTS_MOBILE_HTTP=ON -DROOTS_MOBILE_RCT_FULL=ON `
    -DROOTS_MOBILE_SHARED_RUNTIME=ON $ortArg @extra
if ($LASTEXITCODE -ne 0) { throw 'Android native configure failed.' }
& $cmake --build $build --target roots-mobile-api roots-mobile-packed-check roots-runtime-cli --parallel 4
if ($LASTEXITCODE -ne 0) { throw 'Android native build failed.' }
$dist = Join-Path $build 'dist'
New-Item -ItemType Directory -Force $dist | Out-Null
Copy-Item (Join-Path $native 'roots-mobile-api') $dist -Force
Copy-Item (Join-Path $native 'roots-mobile-packed-check') $dist -Force
Copy-Item (Join-Path $native 'roots-runtime/roots-runtime-cli') $dist -Force
$std = Join-Path $Ndk 'toolchains/llvm/prebuilt/windows-x86_64/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so'
Copy-Item $std $dist -Force
if (-not $NoOnnx) { Copy-Item (Join-Path $OrtRoot 'jni/arm64-v8a/libonnxruntime.so') $dist -Force }
elseif (Test-Path (Join-Path $dist 'libonnxruntime.so')) { Remove-Item (Join-Path $dist 'libonnxruntime.so') }
Write-Host "Roots mobile native binaries: $dist"
if ($Push) {
    $adb = Join-Path $Sdk 'platform-tools/adb.exe'
    $remote = '/data/local/tmp/roots-model-api'
    & $adb shell mkdir -p $remote
    if ($LASTEXITCODE -ne 0) { throw 'ADB directory creation failed.' }
    foreach ($file in Get-ChildItem $dist -File) {
        & $adb push $file.FullName "$remote/"
        if ($LASTEXITCODE -ne 0) { throw "ADB push failed: $($file.Name)" }
    }
    & $adb shell "chmod 755 $remote/roots-mobile-api $remote/roots-mobile-packed-check $remote/roots-runtime-cli"
    if ($LASTEXITCODE -ne 0) { throw 'ADB chmod failed.' }
    & $adb shell "cd $remote && LD_LIBRARY_PATH=. ./roots-mobile-packed-check"
    if ($LASTEXITCODE -ne 0) { throw 'Android packed arithmetic qualification failed.' }
    & $adb shell "cd $remote && LD_LIBRARY_PATH=. ./roots-runtime-cli runtime mixed"
    if ($LASTEXITCODE -ne 0) { throw 'Android Roots mixed-runtime qualification failed.' }
}
