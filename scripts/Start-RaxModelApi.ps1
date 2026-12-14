param(
    [string]$Model=$env:ROOTS_RAX_MODEL,
    [string]$Selection='26-29@auto+workers',
    [ValidateRange(1,256)][int]$GpuLayers=20,
    [ValidateRange(128,131072)][int]$ContextSize=512,
    [ValidateRange(1,128)][int]$Threads=20,
    [ValidateRange(1,128)][int]$ThreadsBatch=24,
    [ValidateRange(1024,65535)][int]$Port=18083,
    [string]$HostExe=(Join-Path $PSScriptRoot '..\build\rax-live\Release\roots-rax-host.exe'),
    [string]$Python='python',
    [switch]$EnvironmentKey,
    [switch]$RotateKey
)
$ErrorActionPreference='Stop'
if([string]::IsNullOrWhiteSpace($Model)){
    throw 'Specify -Model with the GGUF path, or configure ROOTS_RAX_MODEL. PowerShell variables are session-local.'
}
if($EnvironmentKey -and $RotateKey){throw '-RotateKey applies only to local DPAPI credentials.'}
$exe=(Resolve-Path -LiteralPath $HostExe).Path
$gguf=(Resolve-Path -LiteralPath $Model).Path
$adapter=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\native\memory-fabric\serve-gemma-native.py')).Path
# Serialize standalone launches of this user/port, including credential
# creation. Also check the port before allocating model memory.
$sid=[System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value
$mutex=[System.Threading.Mutex]::new($false,("Global\RootsRaxApi-$sid-$Port"))
$owned=$false
$oldKey=$env:ROOTS_RESIDENT_API_KEY
try{
    try{$owned=$mutex.WaitOne(0)}catch [System.Threading.AbandonedMutexException]{$owned=$true}
    if(!$owned){throw "A standalone RAX API launcher already owns port $Port."}
    $listener=[System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback,$Port)
    try{
        $listener.Server.ExclusiveAddressUse=$true
        $listener.Start()
    }catch{
        throw "Port $Port is already in use. Inspect Get-NetTCPConnection -LocalPort $Port -State Listen; stop only the intended old service or select another port."
    }finally{$listener.Stop()}
    if($EnvironmentKey){
        if([string]::IsNullOrWhiteSpace($env:ROOTS_RESIDENT_API_KEY)){
            throw 'Set ROOTS_RESIDENT_API_KEY before using -EnvironmentKey.'
        }
    }else{
        $env:ROOTS_RESIDENT_API_KEY=& (Join-Path $PSScriptRoot 'Get-RaxModelApiKey.ps1') -Port $Port -Initialize -Rotate:$RotateKey
    }
    $env:ROOTS_RAX_MODEL=$gguf
    Write-Host "RAX API port $Port; credential mode: $(if($EnvironmentKey){'environment'}else{'local Windows user'})."
    & $Python $adapter --backend rax --exe $exe --gguf $gguf --selection $Selection --gpu-layers $GpuLayers --context $ContextSize --threads $Threads --threads-batch $ThreadsBatch --port $Port
    if($LASTEXITCODE -ne 0){throw "RAX model API exited with code $LASTEXITCODE"}
}finally{
    $env:ROOTS_RESIDENT_API_KEY=$oldKey
    if($owned){$mutex.ReleaseMutex()}
    $mutex.Dispose()
}
