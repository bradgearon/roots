$ErrorActionPreference='Stop'
# HOME is a read-only automatic variable in PowerShell. Exercise the
# resolver with a conflicting cache without changing that variable.
$originalHome=$HOME
. (Join-Path $PSScriptRoot '../../../scripts/Resolve-VulkanShaderBuild.ps1')
$work=Join-Path ([IO.Path]::GetTempPath()) ('roots-shader-paths-'+[guid]::NewGuid())
try {
    $engine=Join-Path $work 'engine'
    $base=$engine+'-shaders'
    $a=Join-Path $work 'worktree-a/native/vulkan-shaders'
    $b=Join-Path $work 'worktree-b/native/vulkan-shaders'
    New-Item -ItemType Directory -Path $base,$a,$b -Force|Out-Null
    $file=Join-Path $base 'CMakeCache.txt'
    Set-Content -LiteralPath $file -Value ('CMAKE_HOME_DIRECTORY:INTERNAL='+$a.Replace([char]92,[char]47))
    $original=Get-Content -LiteralPath $file -Raw
    $first=Resolve-VulkanShaderBuild -Project $a -EngineBuild $engine
    if($first.Build -ne $base){throw 'Original worktree did not reuse configure directory'}
    $second=Resolve-VulkanShaderBuild -Project $b -EngineBuild $engine
    $again=Resolve-VulkanShaderBuild -Project $b -EngineBuild $engine
    if($second.Build -eq $base -or $again.Build -ne $second.Build -or $second.Cache -ne $first.Cache){throw 'Worktree isolation/shared cache contract'}
    if((Get-Content -LiteralPath $file -Raw) -ne $original){throw 'Original CMake cache was altered'}
    $rejected=$false
    try{Resolve-VulkanShaderBuild -Project $b -EngineBuild $engine -ShaderBuild $base|Out-Null}catch{$rejected=$true}
    if(!$rejected){throw 'Explicit incompatible directory should be rejected'}
    $custom=Join-Path $work 'custom'
    $selected=Resolve-VulkanShaderBuild -Project $b -EngineBuild $engine -ShaderBuild $custom -ShaderCacheRoot $first.Cache
    if($selected.Build -ne $custom -or $selected.Cache -ne $first.Cache){throw 'Explicit overrides not preserved'}
    if($HOME -ne $originalHome){throw 'Resolver modified automatic HOME variable'}
    Write-Host 'Shader worktree isolation contract passed.'
}finally{Remove-Item -LiteralPath $work -Recurse -Force}
