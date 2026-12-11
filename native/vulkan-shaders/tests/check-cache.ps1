param([string]$Work=(Join-Path ([IO.Path]::GetTempPath()) ('roots-shader-check-'+[guid]::NewGuid())))
$ErrorActionPreference='Stop'
$root=Split-Path $PSScriptRoot -Parent
$fixture=Join-Path $PSScriptRoot 'fixture'
function Run-Cmake {
    param([Parameter(ValueFromRemainingArguments=$true)][string[]]$Arguments)
    & cmake @Arguments
    if($LASTEXITCODE -ne 0){throw "CMake failed: $Arguments"}
}
New-Item -ItemType Directory -Force $Work|Out-Null
$fakeBuild=Join-Path $Work 'fake-compiler'
Run-Cmake -S "$fixture/compiler" -B $fakeBuild
Run-Cmake --build $fakeBuild --config Release
$compiler=Get-ChildItem "$fakeBuild/bin" -Recurse -File | Where-Object Name -in @('fake-glslc.exe','fake-glslc') | Select-Object -First 1
if(!$compiler){throw 'Fake compiler was not built'}
$source=Join-Path $Work 'llama'
$vk=Join-Path $source 'ggml/src/ggml-vulkan'
$shader=Join-Path $vk 'vulkan-shaders'
New-Item -ItemType Directory -Force "$shader/feature-tests"|Out-Null
Copy-Item "$fixture/compiler/fake-generator.cpp" "$shader/vulkan-shaders-gen.cpp"
Set-Content "$shader/fixture.comp" '// fixture shader'
Set-Content "$shader/common.glsl" '// fixture include'
foreach($name in @('coopmat','coopmat2','coopmat2_decode_vector','integer_dot','bfloat16','float_e2m1','float_e4m3')){
    Set-Content "$shader/feature-tests/$name.comp" '// feature probe'
}
$build=Join-Path $Work 'shader-build'
$cache=Join-Path $Work 'cache'
$configure=@('-S',$root,'-B',$build,"-DLLAMA_SOURCE=$source","-DWDS_SHADER_CACHE_ROOT=$cache","-DVulkan_GLSLC_EXECUTABLE=$($compiler.FullName)")
Run-Cmake @configure
Run-Cmake --build $build --config Release --target roots-vulkan-shaders
$first=(Get-Content "$build/selected-cache.txt" -Raw).Trim()
$archive=Get-ChildItem $first -File -Filter 'shader-archive*'|Select-Object -First 1
if(!$archive -or !(Test-Path "$first/complete.txt")){throw 'Shader archive not published'}
$timestamp=$archive.LastWriteTimeUtc
$hash=(Get-FileHash $archive.FullName).Hash
# Normal loader edit must not invalidate the archive.
Set-Content "$source/unrelated-loader.cpp" '// changed NVMe loader'
Run-Cmake @configure
Run-Cmake --build $build --config Release --target roots-vulkan-shaders
$second=(Get-Content "$build/selected-cache.txt" -Raw).Trim()
if($first -ne $second -or (Get-Item $archive.FullName).LastWriteTimeUtc -ne $timestamp -or (Get-FileHash $archive.FullName).Hash -ne $hash){throw 'Unrelated loader edit invalidated shader cache'}
# Test the actual consumer and feature definitions.
Copy-Item "$fixture/consumer/CMakeLists.txt" "$vk/CMakeLists.txt"
Copy-Item "$fixture/consumer/main.cpp" "$vk/main.cpp"
Copy-Item "$root/ShaderInputs.cmake" "$vk/wds-vulkan-shader-inputs.cmake"
Copy-Item "$root/Consume.cmake" "$vk/wds-vulkan-shader-consume.cmake"
Copy-Item "$root/ReleaseOnly.cmake" "$vk/wds-vulkan-shader-release.cmake"
$consumer=Join-Path $Work 'consumer-build'
Run-Cmake -S $vk -B $consumer "-DWDS_VULKAN_SHADER_CACHE_DIR=$first" "-DVulkan_GLSLC_EXECUTABLE=$($compiler.FullName)"
Run-Cmake --build $consumer --config Release
$exe=Get-ChildItem $consumer -Recurse -File | Where-Object Name -in @('ggml-vulkan.exe','ggml-vulkan') | Select-Object -First 1
if(!$exe){throw 'Consumer did not link'}
& $exe.FullName
if($LASTEXITCODE -ne 0){throw 'Consumer shader bytes mismatch'}
# Editing an include must invalidate the shader cache, and the old
# archive must be rejected by the engine rather than silently reused.
Add-Content "$shader/common.glsl" '// updated include'
& cmake -S $vk -B $consumer "-DWDS_VULKAN_SHADER_CACHE_DIR=$first" "-DVulkan_GLSLC_EXECUTABLE=$($compiler.FullName)"
if($LASTEXITCODE -eq 0){throw 'Consumer accepted stale shader archive'}
Run-Cmake @configure
Run-Cmake --build $build --config Release --target roots-vulkan-shaders
$third=(Get-Content "$build/selected-cache.txt" -Raw).Trim()
if($first -eq $third -or !(Test-Path "$third/complete.txt")){throw 'Shader include failed to invalidate cache'}
Run-Cmake -S $vk -B $consumer "-DWDS_VULKAN_SHADER_CACHE_DIR=$third" "-DVulkan_GLSLC_EXECUTABLE=$($compiler.FullName)"
Run-Cmake --build $consumer --config Release
Write-Host "Independent shader generation, cache hit, consumer linkage and include invalidation passed."
