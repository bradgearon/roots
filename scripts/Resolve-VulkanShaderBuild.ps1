# Resolve CMake's worktree-specific binary directory independently of
# the content-addressed compiled archive cache. Never delete or edit an
# existing CMake cache, even if it belongs to another checkout.
function Resolve-VulkanShaderBuild {
    param(
        [Parameter(Mandatory=$true)][string]$Project,
        [Parameter(Mandatory=$true)][string]$EngineBuild,
        [string]$ShaderBuild,
        [string]$ShaderCacheRoot
    )
    function Normalize-ShaderPath([string]$p) {
        $v=[IO.Path]::GetFullPath($p).Replace([char]92,[char]47).TrimEnd('/')
        if($env:OS -eq 'Windows_NT'){$v=$v.ToUpperInvariant()}
        return $v
    }
    function Read-ShaderHome([string]$dir) {
        $file=Join-Path $dir 'CMakeCache.txt'
        if(!(Test-Path -LiteralPath $file)){return $null}
        $m=[regex]::Match((Get-Content -LiteralPath $file -Raw),'(?m)^CMAKE_HOME_DIRECTORY:INTERNAL=(.+)\r?$')
        if(!$m.Success){throw "Cannot identify CMake source for $dir; choose a fresh -ShaderBuild directory."}
        return (Normalize-ShaderPath $m.Groups[1].Value.Trim())
    }
    $explicit=[bool]$ShaderBuild
    if(!$ShaderBuild){$ShaderBuild=$EngineBuild+'-shaders'}
    # Capture the original cache root BEFORE redirecting the configure dir.
    if(!$ShaderCacheRoot){$ShaderCacheRoot=Join-Path $ShaderBuild 'cache'}
    $projectKey=Normalize-ShaderPath $Project
    $cachedSourcePath=Read-ShaderHome $ShaderBuild
    if($cachedSourcePath -and $cachedSourcePath -cne $projectKey){
        if($explicit){throw "Shader build '$ShaderBuild' belongs to '$cachedSourcePath'. Choose another -ShaderBuild; reuse -ShaderCacheRoot to preserve the archive."}
        $sha=[Security.Cryptography.SHA256]::Create()
        try{$digest=[BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($projectKey))).Replace('-','').ToLowerInvariant()}
        finally{$sha.Dispose()}
        $ShaderBuild=$ShaderBuild+'-worktree-'+$digest.Substring(0,16)
        $other=Read-ShaderHome $ShaderBuild
        if($other -and $other -cne $projectKey){throw "Shader build '$ShaderBuild' belongs to '$other'. Choose an unused -ShaderBuild."}
    }
    [pscustomobject]@{Build=$ShaderBuild;Cache=$ShaderCacheRoot}
}
