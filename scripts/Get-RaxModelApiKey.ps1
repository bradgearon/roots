# Windows current-user DPAPI credential shared by the standalone
# launcher and its client. Invoke the headers helper for HTTP clients.
param(
    [ValidateRange(1024,65535)][int]$Port=18083,
    [switch]$Initialize,
    [switch]$Rotate
)
$ErrorActionPreference='Stop'
if($env:OS -ne 'Windows_NT'){throw 'Local RAX credentials require Windows DPAPI; use explicit environment-key mode.'}
if($Rotate -and !$Initialize){throw 'Rotate requires Initialize.'}
if([string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)){throw 'LOCALAPPDATA is not configured.'}
$directory=Join-Path $env:LOCALAPPDATA 'Roots\RaxApi'
$file=Join-Path $directory "port-$Port.key"
if($Initialize -and ($Rotate -or !(Test-Path -LiteralPath $file -PathType Leaf))){
    New-Item -ItemType Directory -Path $directory -Force | Out-Null
    $bytes=New-Object byte[] 32
    $rng=[System.Security.Cryptography.RandomNumberGenerator]::Create()
    try{$rng.GetBytes($bytes)}finally{$rng.Dispose()}
    $secret=[Convert]::ToBase64String($bytes)
    [Array]::Clear($bytes,0,$bytes.Length)
    $secure=ConvertTo-SecureString -String $secret -AsPlainText -Force
    try{
        # Without a supplied AES key this uses current-user DPAPI on Windows.
        $encrypted=ConvertFrom-SecureString -SecureString $secure
        $temp=Join-Path $directory ([guid]::NewGuid().ToString('N')+'.tmp')
        try{
            [IO.File]::WriteAllText($temp,$encrypted)
            if([IO.File]::Exists($file)){[IO.File]::Replace($temp,$file,[NullString]::Value)}
            else{[IO.File]::Move($temp,$file)}
        }finally{if([IO.File]::Exists($temp)){[IO.File]::Delete($temp)}}
    }finally{$secure.Dispose()}
}
if(!(Test-Path -LiteralPath $file -PathType Leaf)){
    throw "No local RAX credential for port $Port. Start the standalone API first."
}
$secure=ConvertTo-SecureString -String ([IO.File]::ReadAllText($file))
$ptr=[IntPtr]::Zero
try{
    $ptr=[Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
    $value=[Runtime.InteropServices.Marshal]::PtrToStringBSTR($ptr)
    if([string]::IsNullOrWhiteSpace($value)){throw 'Empty local RAX credential.'}
    return $value
}finally{
    if($ptr -ne [IntPtr]::Zero){[Runtime.InteropServices.Marshal]::ZeroFreeBSTR($ptr)}
    $secure.Dispose()
}
