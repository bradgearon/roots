param(
    [string]$Sdk = "G:\sdk",
    [string]$Ndk,
    [string]$OrtRoot,
    [string]$GgmlDir,
    [switch]$NoGguf,
    [switch]$NoOnnx,
    [switch]$Vulkan,
    [switch]$Push,
    [Alias('d')][switch]$Usb,
    [string]$DeviceSerial,
    [string]$Glslc,
    [string]$Model,
    [Alias('Selection')][ValidatePattern('^(cpu|auto|vulkan|gpu|(?:cpu|auto|vulkan|gpu)@(?:auto|[0-9]{1,5})\+(?:elastic\+workers|workers\+elastic|workers|elastic))
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Sdk = (Resolve-Path $Sdk).Path
# Select and pin one device before compilation; never switch targets mid-push.
if ($Usb -and $DeviceSerial) { throw '-Usb and -DeviceSerial are mutually exclusive.' }
if (($Usb -or $DeviceSerial) -and -not $Push) { throw '-Usb and -DeviceSerial require -Push.' }
if ($Push) {
    $adb = Join-Path $Sdk 'platform-tools/adb.exe'
    # Pass native flags literally; PowerShell can collapse a one-element
    # array returned by an if expression into a scalar before splatting.
    if ($Usb) {
        $serial = & $adb -d get-serialno
    } elseif ($DeviceSerial) {
        $serial = & $adb -s $DeviceSerial get-serialno
    } else {
        $serial = & $adb get-serialno
    }
    if ($LASTEXITCODE -ne 0 -or -not $serial -or $serial -is [array] -or $serial -eq 'unknown') {
        throw 'No unique ADB device selected. Connect and authorize the USB phone, or specify -DeviceSerial.'
    }
    $serial = $serial.Trim()
    $state = & $adb -s $serial get-state
    if ($LASTEXITCODE -ne 0 -or $state -ne 'device') { throw "ADB device $serial is not online and authorized." }
    Write-Host "Roots Android deployment target: $serial"
}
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
# Separate directory from the earlier llama-based experimental build.
$build = Join-Path $root "build/mobile-native-$profile"
$source = Join-Path $root 'native/android-model-api'
$native = $build
if ($NoGguf -and $GgmlDir) { throw '-NoGguf and -GgmlDir are mutually exclusive.' }
if (-not $NoGguf -and -not $GgmlDir) {
    # Reuse a pinned GGML source already fetched by the previous build.
    foreach ($candidate in @('build/mobile-api-cpu/_deps/llama-src/ggml','build/mobile-api-vulkan/_deps/llama-src/ggml')) {
        $dir = Join-Path $root $candidate
        if (Test-Path (Join-Path $dir 'src/gguf.cpp')) { $GgmlDir = $dir; break }
    }
}
$gguf = if ($NoGguf) {'OFF'} else {'ON'}
$vk = if ($Vulkan) {'ON'} else {'OFF'}
$extra = @("-DROOTS_MOBILE_GGUF=$gguf","-DROOTS_MOBILE_VULKAN=$vk","-DROOTS_MOBILE_GGML_DIR=$GgmlDir")
if ($Glslc) { $extra += "-DROOTS_GLSLC=$Glslc" }
$targets = @('roots-mobile-api','roots-mobile-packed-check','roots-mobile-dma-check','roots-runtime-cli')
if (-not $NoGguf) { $targets += @('roots-mobile-gguf-check','roots-mobile-plamo-check') }
if ($Model -and ($NoGguf -or -not $Push)) { throw '-Model requires -Push and GGUF enabled.' }
$ortArg = if ($NoOnnx) { '-DROOTS_MOBILE_ORT_ROOT=' } else { "-DROOTS_MOBILE_ORT_ROOT=$OrtRoot" }
& $cmake -S $source -B $build -G Ninja "-DCMAKE_MAKE_PROGRAM=$ninja" `
    "-DCMAKE_TOOLCHAIN_FILE=$Ndk/build/cmake/android.toolchain.cmake" `
    -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 -DANDROID_STL=c++_shared `
    -DCMAKE_BUILD_TYPE=Release -DROOTS_MOBILE_HTTP=ON `
    $ortArg @extra
if ($LASTEXITCODE -ne 0) { throw 'Android native configure failed.' }
& $cmake --build $build --target @targets --parallel 4
if ($LASTEXITCODE -ne 0) { throw 'Android native build failed.' }
$dist = Join-Path $build 'dist'
New-Item -ItemType Directory -Force $dist | Out-Null
Copy-Item (Join-Path $native 'roots-mobile-api') $dist -Force
Copy-Item (Join-Path $native 'roots-mobile-packed-check') $dist -Force
Copy-Item (Join-Path $native 'roots-mobile-dma-check') $dist -Force
if (-not $NoGguf) {
    Copy-Item (Join-Path $native 'roots-mobile-gguf-check') $dist -Force
    Copy-Item (Join-Path $native 'roots-mobile-plamo-check') $dist -Force
}
elseif (Test-Path (Join-Path $dist 'roots-mobile-gguf-check')) { Remove-Item (Join-Path $dist 'roots-mobile-gguf-check') }
Copy-Item (Join-Path $native 'roots-runtime/roots-runtime-cli') $dist -Force
$std = Join-Path $Ndk 'toolchains/llvm/prebuilt/windows-x86_64/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so'
Copy-Item $std $dist -Force
if (-not $NoOnnx) { Copy-Item (Join-Path $OrtRoot 'jni/arm64-v8a/libonnxruntime.so') $dist -Force }
elseif (Test-Path (Join-Path $dist 'libonnxruntime.so')) { Remove-Item (Join-Path $dist 'libonnxruntime.so') }
Write-Host "Roots mobile native binaries: $dist"
if ($Push) {
    $remote = '/data/local/tmp/roots-model-api'
    & $adb -s $serial shell mkdir -p $remote
    if ($LASTEXITCODE -ne 0) { throw 'ADB directory creation failed.' }
    foreach ($file in Get-ChildItem $dist -File) {
        & $adb -s $serial push $file.FullName "$remote/"
        if ($LASTEXITCODE -ne 0) { throw "ADB push failed: $($file.Name)" }
    }
    & $adb -s $serial shell "chmod 755 $remote/roots-mobile-api $remote/roots-mobile-packed-check $remote/roots-mobile-dma-check $remote/roots-runtime-cli"
    if ($LASTEXITCODE -ne 0) { throw 'ADB chmod failed.' }
    & $adb -s $serial shell "cd $remote && LD_LIBRARY_PATH=. ./roots-mobile-packed-check"
    if ($LASTEXITCODE -ne 0) { throw 'Android packed arithmetic qualification failed.' }
    & $adb -s $serial shell "cd $remote && LD_LIBRARY_PATH=. ./roots-mobile-dma-check"
    if ($LASTEXITCODE -ne 0) { throw 'Android DMA/assembly qualification failed.' }
    if ($Vulkan) {
        & $adb -s $serial shell "cd $remote && LD_LIBRARY_PATH=. ./roots-mobile-dma-check vulkan"
        if ($LASTEXITCODE -eq 77) { Write-Warning 'No coherent device-local Vulkan mapping was available.' }
        elseif ($LASTEXITCODE -ne 0) { throw 'Android Vulkan mapping qualification failed.' }
    }
    if (-not $NoGguf) {
        & $adb -s $serial shell "cd $remote && chmod 755 roots-mobile-gguf-check && LD_LIBRARY_PATH=. ./roots-mobile-gguf-check roots-test.gguf"
        if ($LASTEXITCODE -ne 0) { throw 'Android native GGUF qualification failed.' }
        & $adb -s $serial shell "cd $remote && chmod 755 roots-mobile-plamo-check && LD_LIBRARY_PATH=. ./roots-mobile-plamo-check fixture roots-plamo-fixture.gguf"
        if ($LASTEXITCODE -ne 0) { throw 'Android native PLaMo graph qualification failed.' }
        if ($Vulkan) {
            & $adb -s $serial shell "cd $remote && LD_LIBRARY_PATH=. ./roots-mobile-plamo-check fixture roots-plamo-vulkan-fixture.gguf vulkan"
            if ($LASTEXITCODE -eq 77) { Write-Warning 'No Vulkan device available for graph qualification.' }
            elseif ($LASTEXITCODE -ne 0) { throw 'Android PLaMo Vulkan logit qualification failed.' }
        }
        if ($Model) {
            $modelPath = (Resolve-Path $Model).Path
            & $adb -s $serial push $modelPath "$remote/plamo-model.gguf"
            if ($LASTEXITCODE -ne 0) { throw 'PLaMo model push failed.' }
            & $adb -s $serial shell "cd $remote && LD_LIBRARY_PATH=. ./roots-mobile-plamo-check model plamo-model.gguf $ModelDevice --ctx $ModelContext --threads $ModelThreads --budget-mib $ModelBudgetMiB"
            if ($LASTEXITCODE -ne 0) { throw 'Real PLaMo translation test failed.' }
        }
    }
    & $adb -s $serial shell "cd $remote && LD_LIBRARY_PATH=. ./roots-runtime-cli runtime mixed"
    if ($LASTEXITCODE -ne 0) { throw 'Android Roots mixed-runtime qualification failed.' }
}
)][string]$ModelDevice = 'gpu@auto+elastic+workers',
    [ValidateRange(0,65536)][int]$ModelBudgetMiB = 0,
    [ValidateRange(8,8192)][int]$ModelContext = 512,
    [ValidateRange(0,16)][int]$ModelThreads = 0
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Sdk = (Resolve-Path $Sdk).Path
# Select and pin one device before compilation; never switch targets mid-push.
if ($Usb -and $DeviceSerial) { throw '-Usb and -DeviceSerial are mutually exclusive.' }
if (($Usb -or $DeviceSerial) -and -not $Push) { throw '-Usb and -DeviceSerial require -Push.' }
if ($Push) {
    $adb = Join-Path $Sdk 'platform-tools/adb.exe'
    # Pass native flags literally; PowerShell can collapse a one-element
    # array returned by an if expression into a scalar before splatting.
    if ($Usb) {
        $serial = & $adb -d get-serialno
    } elseif ($DeviceSerial) {
        $serial = & $adb -s $DeviceSerial get-serialno
    } else {
        $serial = & $adb get-serialno
    }
    if ($LASTEXITCODE -ne 0 -or -not $serial -or $serial -is [array] -or $serial -eq 'unknown') {
        throw 'No unique ADB device selected. Connect and authorize the USB phone, or specify -DeviceSerial.'
    }
    $serial = $serial.Trim()
    $state = & $adb -s $serial get-state
    if ($LASTEXITCODE -ne 0 -or $state -ne 'device') { throw "ADB device $serial is not online and authorized." }
    Write-Host "Roots Android deployment target: $serial"
}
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
# Separate directory from the earlier llama-based experimental build.
$build = Join-Path $root "build/mobile-native-$profile"
$source = Join-Path $root 'native/android-model-api'
$native = $build
if ($NoGguf -and $GgmlDir) { throw '-NoGguf and -GgmlDir are mutually exclusive.' }
if (-not $NoGguf -and -not $GgmlDir) {
    # Reuse a pinned GGML source already fetched by the previous build.
    foreach ($candidate in @('build/mobile-api-cpu/_deps/llama-src/ggml','build/mobile-api-vulkan/_deps/llama-src/ggml')) {
        $dir = Join-Path $root $candidate
        if (Test-Path (Join-Path $dir 'src/gguf.cpp')) { $GgmlDir = $dir; break }
    }
}
$gguf = if ($NoGguf) {'OFF'} else {'ON'}
$vk = if ($Vulkan) {'ON'} else {'OFF'}
$extra = @("-DROOTS_MOBILE_GGUF=$gguf","-DROOTS_MOBILE_VULKAN=$vk","-DROOTS_MOBILE_GGML_DIR=$GgmlDir")
if ($Glslc) { $extra += "-DROOTS_GLSLC=$Glslc" }
$targets = @('roots-mobile-api','roots-mobile-packed-check','roots-mobile-dma-check','roots-runtime-cli')
if (-not $NoGguf) { $targets += @('roots-mobile-gguf-check','roots-mobile-plamo-check') }
if ($Model -and ($NoGguf -or -not $Push)) { throw '-Model requires -Push and GGUF enabled.' }
$ortArg = if ($NoOnnx) { '-DROOTS_MOBILE_ORT_ROOT=' } else { "-DROOTS_MOBILE_ORT_ROOT=$OrtRoot" }
& $cmake -S $source -B $build -G Ninja "-DCMAKE_MAKE_PROGRAM=$ninja" `
    "-DCMAKE_TOOLCHAIN_FILE=$Ndk/build/cmake/android.toolchain.cmake" `
    -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 -DANDROID_STL=c++_shared `
    -DCMAKE_BUILD_TYPE=Release -DROOTS_MOBILE_HTTP=ON `
    $ortArg @extra
if ($LASTEXITCODE -ne 0) { throw 'Android native configure failed.' }
& $cmake --build $build --target @targets --parallel 4
if ($LASTEXITCODE -ne 0) { throw 'Android native build failed.' }
$dist = Join-Path $build 'dist'
New-Item -ItemType Directory -Force $dist | Out-Null
Copy-Item (Join-Path $native 'roots-mobile-api') $dist -Force
Copy-Item (Join-Path $native 'roots-mobile-packed-check') $dist -Force
Copy-Item (Join-Path $native 'roots-mobile-dma-check') $dist -Force
if (-not $NoGguf) {
    Copy-Item (Join-Path $native 'roots-mobile-gguf-check') $dist -Force
    Copy-Item (Join-Path $native 'roots-mobile-plamo-check') $dist -Force
}
elseif (Test-Path (Join-Path $dist 'roots-mobile-gguf-check')) { Remove-Item (Join-Path $dist 'roots-mobile-gguf-check') }
Copy-Item (Join-Path $native 'roots-runtime/roots-runtime-cli') $dist -Force
$std = Join-Path $Ndk 'toolchains/llvm/prebuilt/windows-x86_64/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so'
Copy-Item $std $dist -Force
if (-not $NoOnnx) { Copy-Item (Join-Path $OrtRoot 'jni/arm64-v8a/libonnxruntime.so') $dist -Force }
elseif (Test-Path (Join-Path $dist 'libonnxruntime.so')) { Remove-Item (Join-Path $dist 'libonnxruntime.so') }
Write-Host "Roots mobile native binaries: $dist"
if ($Push) {
    $remote = '/data/local/tmp/roots-model-api'
    & $adb -s $serial shell mkdir -p $remote
    if ($LASTEXITCODE -ne 0) { throw 'ADB directory creation failed.' }
    foreach ($file in Get-ChildItem $dist -File) {
        & $adb -s $serial push $file.FullName "$remote/"
        if ($LASTEXITCODE -ne 0) { throw "ADB push failed: $($file.Name)" }
    }
    & $adb -s $serial shell "chmod 755 $remote/roots-mobile-api $remote/roots-mobile-packed-check $remote/roots-mobile-dma-check $remote/roots-runtime-cli"
    if ($LASTEXITCODE -ne 0) { throw 'ADB chmod failed.' }
    & $adb -s $serial shell "cd $remote && LD_LIBRARY_PATH=. ./roots-mobile-packed-check"
    if ($LASTEXITCODE -ne 0) { throw 'Android packed arithmetic qualification failed.' }
    & $adb -s $serial shell "cd $remote && LD_LIBRARY_PATH=. ./roots-mobile-dma-check"
    if ($LASTEXITCODE -ne 0) { throw 'Android DMA/assembly qualification failed.' }
    if ($Vulkan) {
        & $adb -s $serial shell "cd $remote && LD_LIBRARY_PATH=. ./roots-mobile-dma-check vulkan"
        if ($LASTEXITCODE -eq 77) { Write-Warning 'No coherent device-local Vulkan mapping was available.' }
        elseif ($LASTEXITCODE -ne 0) { throw 'Android Vulkan mapping qualification failed.' }
    }
    if (-not $NoGguf) {
        & $adb -s $serial shell "cd $remote && chmod 755 roots-mobile-gguf-check && LD_LIBRARY_PATH=. ./roots-mobile-gguf-check roots-test.gguf"
        if ($LASTEXITCODE -ne 0) { throw 'Android native GGUF qualification failed.' }
        & $adb -s $serial shell "cd $remote && chmod 755 roots-mobile-plamo-check && LD_LIBRARY_PATH=. ./roots-mobile-plamo-check fixture roots-plamo-fixture.gguf"
        if ($LASTEXITCODE -ne 0) { throw 'Android native PLaMo graph qualification failed.' }
        if ($Vulkan) {
            & $adb -s $serial shell "cd $remote && LD_LIBRARY_PATH=. ./roots-mobile-plamo-check fixture roots-plamo-vulkan-fixture.gguf vulkan"
            if ($LASTEXITCODE -eq 77) { Write-Warning 'No Vulkan device available for graph qualification.' }
            elseif ($LASTEXITCODE -ne 0) { throw 'Android PLaMo Vulkan logit qualification failed.' }
        }
        if ($Model) {
            $modelPath = (Resolve-Path $Model).Path
            & $adb -s $serial push $modelPath "$remote/plamo-model.gguf"
            if ($LASTEXITCODE -ne 0) { throw 'PLaMo model push failed.' }
            & $adb -s $serial shell "cd $remote && LD_LIBRARY_PATH=. ./roots-mobile-plamo-check model plamo-model.gguf $ModelDevice"
            if ($LASTEXITCODE -ne 0) { throw 'Real PLaMo translation test failed.' }
        }
    }
    & $adb -s $serial shell "cd $remote && LD_LIBRARY_PATH=. ./roots-runtime-cli runtime mixed"
    if ($LASTEXITCODE -ne 0) { throw 'Android Roots mixed-runtime qualification failed.' }
}
