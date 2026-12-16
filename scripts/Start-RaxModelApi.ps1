param(
    [string]$Model=$env:ROOTS_RAX_MODEL,
    [string]$Plan,
    [string]$Map,
    [ValidateSet('all','off','q6','plan')][string]$Rax='all',
    [string]$Selection,
    [ValidateRange(1,256)][int]$GpuLayers=20,
    [ValidateRange(128,131072)][int]$ContextSize=4096,
    [ValidateRange(1,128)][int]$Threads=20,
    [ValidateRange(1,128)][int]$ThreadsBatch=24,
    [ValidateRange(1024,65535)][int]$Port=18083,
    [string]$HostExe,
    [string]$Python='python',
    [switch]$LogContent,
    [switch]$EnvironmentKey,
    [switch]$RotateKey
)
$ErrorActionPreference='Stop'
$rct=-not [string]::IsNullOrWhiteSpace($Plan)
if($rct -and -not $PSBoundParameters.ContainsKey('ContextSize')){$ContextSize=512}
if($rct -and $PSBoundParameters.ContainsKey('Model')){throw 'Choose -Plan for RCT or -Model for raw GGUF, not both.'}
if(-not $rct -and [string]::IsNullOrWhiteSpace($Model)){throw 'Specify -Plan or -Model (or ROOTS_RAX_MODEL).'}
if($rct -and $PSBoundParameters.ContainsKey('GpuLayers')){throw 'RCT worker mode owns logical GPU placement; omit -GpuLayers.'}
if(-not $rct -and $Map){throw '-Map applies to RCT package ingress.'}
if(-not $Selection){$Selection='gpu@auto+elastic+workers'}
if(-not $HostExe){$HostExe=if($rct){Join-Path $PSScriptRoot '..\build\rct\Release\roots-rct.exe'}else{Join-Path $PSScriptRoot '..\build\rax-live\Release\roots-rax-host.exe'}}
if($EnvironmentKey -and $RotateKey){throw '-RotateKey applies only to local DPAPI credentials.'}
$exe=if($rct){(Resolve-Path -LiteralPath $HostExe).Path}else{$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($HostExe)}
$gguf=$null
if($rct){$Plan=(Resolve-Path -LiteralPath $Plan).Path;if($Map){$Map=(Resolve-Path -LiteralPath $Map).Path}}
else{$gguf=(Resolve-Path -LiteralPath $Model).Path}
$adapter=$null
if(-not $rct){$adapter=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\native\memory-fabric\serve-gemma-native.py')).Path}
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
    }elseif($RotateKey){
        $env:ROOTS_RESIDENT_API_KEY=& (Join-Path $PSScriptRoot 'Get-RaxModelApiKey.ps1') -Port $Port -Initialize -Rotate
    }else{
        Remove-Item Env:ROOTS_RESIDENT_API_KEY -ErrorAction SilentlyContinue
    }
    $common=@('--exe',$exe,'--selection',$Selection,'--context',$ContextSize,'--threads',$Threads,'--threads-batch',$ThreadsBatch,'--port',$Port)
    if($rct){
        $launch=@('--plan',$Plan,'--serve','--selection',$Selection,'--ctx',$ContextSize,'--threads',$Threads,'--threads-batch',$ThreadsBatch,'--port',$Port)
        if($Rax -eq 'off'){$launch+=@('--rax-live','0','--rax-backend-filter','all')}
        elseif($Rax -eq 'all'){$launch+=@('--rax-live','4','--rax-backend-filter','all')}
        elseif($Rax -eq 'q6'){$launch+=@('--rax-live','4','--rax-backend-filter','q6')}
        if($Map){$launch+=@('--map',$Map)}
        if($LogContent){$launch+='--log-content'}
    }else{
        $env:ROOTS_RAX_MODEL=$gguf
        $launch=@('--backend','rax','--gguf',$gguf,'--gpu-layers',$GpuLayers)+$common
    }
    Write-Host "Roots API port $Port; RCT package mode: $rct; credential mode: $(if($EnvironmentKey){'environment'}elseif($RotateKey){'local Windows user'}else{'none (loopback only)'})."
    if($rct){& $exe @launch}else{& $Python $adapter @launch}
    if($LASTEXITCODE -ne 0){throw "RAX model API exited with code $LASTEXITCODE"}
}finally{
    $env:ROOTS_RESIDENT_API_KEY=$oldKey
    if($owned){$mutex.ReleaseMutex()}
    $mutex.Dispose()
}
