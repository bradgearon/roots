param([Parameter(Mandatory=$true)][string]$SourceDir)
$ErrorActionPreference='Stop'
$source=(Resolve-Path $SourceDir).Path
$root=Join-Path (Split-Path $PSScriptRoot -Parent) 'native/vulkan-shaders'
$vk=Join-Path $source 'ggml/src/ggml-vulkan'
$path=Join-Path $vk 'CMakeLists.txt'
$utf8=[Text.UTF8Encoding]::new($false)
function Replace-One([string]$s,[string]$a,[string]$b){
    if([regex]::Matches($s,[regex]::Escape($a)).Count -ne 1){throw "Shader cache anchor mismatch: $a"}
    $s.Replace($a,$b)
}
function Copy-Changed([string]$from,[string]$to){
    if(!(Test-Path -LiteralPath $to) -or (Get-FileHash -LiteralPath $from).Hash -ne (Get-FileHash -LiteralPath $to).Hash){
        Copy-Item -LiteralPath $from -Destination $to -Force
    }
}
$s=[IO.File]::ReadAllText($path).Replace([string][char]13,'')
if(!$s.Contains('# WDS_SHADER_ARCHIVE_V1')){
    # Keep the upstream shader route as a fallback for other toolchains.
    # On the normal Roots Windows build, skip BOTH feature probes and
    # every original generator/custom shader compilation target.
    $s=Replace-One $s '    set(VULKAN_SHADER_GEN_CMAKE_ARGS "")' @'
    # WDS_SHADER_ARCHIVE_V1
    set(WDS_VULKAN_SHADER_CACHE_DIR "" CACHE PATH "Separate Roots shader archive")
    if(NOT WDS_VULKAN_SHADER_CACHE_DIR)
    set(VULKAN_SHADER_GEN_CMAKE_ARGS "")
'@
    $s=Replace-One $s '    target_link_libraries(ggml-vulkan PRIVATE Vulkan::Vulkan)' @'
    endif()
    target_link_libraries(ggml-vulkan PRIVATE Vulkan::Vulkan)
'@
    $s=Replace-One $s '    # Set up toolchain for host compilation whether cross-compiling or not' @'
    if(WDS_VULKAN_SHADER_CACHE_DIR)
        include("${CMAKE_CURRENT_SOURCE_DIR}/wds-vulkan-shader-consume.cmake")
    else()
    # Set up toolchain for host compilation whether cross-compiling or not
'@
    $s=Replace-One $s '    source_group("Generated Vulkan shaders" FILES ${_ggml_vk_generated_shader_files})' @'
    source_group("Generated Vulkan shaders" FILES ${_ggml_vk_generated_shader_files})
    endif()
'@
    [IO.File]::WriteAllText($path,$s,$utf8)
}
Copy-Changed (Join-Path $root 'ShaderInputs.cmake') (Join-Path $vk 'wds-vulkan-shader-inputs.cmake')
Copy-Changed (Join-Path $root 'Consume.cmake') (Join-Path $vk 'wds-vulkan-shader-consume.cmake')
Copy-Changed (Join-Path $root 'ReleaseOnly.cmake') (Join-Path $vk 'wds-vulkan-shader-release.cmake')
Write-Host 'Applied optional independent Vulkan shader archive integration.'
