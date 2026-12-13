[CmdletBinding(SupportsShouldProcess=$true,ConfirmImpact='Medium')]
param(
    [Parameter(Mandatory=$true,Position=0)][string]$Manifest,
    [ValidateSet('Show','Move','Remove')][string]$Action='Show',
    [ValidatePattern('^[A-Za-z]$')][string]$From='S',
    [ValidatePattern('^[A-Za-z]$')][string]$To='C'
)
$ErrorActionPreference='Stop'
$From=$From.ToUpperInvariant()
$To=$To.ToUpperInvariant()
$map=Get-Item -LiteralPath $Manifest
if($map.PSIsContainer -or $map.Extension -ine '.rootsmap' -or
   ($map.Attributes -band [IO.FileAttributes]::ReparsePoint) -or
   $map.Length -gt 128MB){throw 'Expected a regular local .rootsmap file.'}
$path=$map.FullName
$lock=$path+'.lock'
function Assert-PlainItem([string]$p,[bool]$directory){
    if(!(Test-Path -LiteralPath $p)){return}
    $item=Get-Item -LiteralPath $p -Force
    if($item.PSIsContainer -ne $directory -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)){
        throw "Unexpected item type or reparse point: $p"
    }
}
function Assert-ShardPath([string]$p){
    # Only delete/move files produced in the standard Roots cache layout.
    # No recursive deletion, arbitrary manifest paths or junction traversal.
    if($p -notmatch '^[A-Za-z]:\\roots-cache\\roots-stripe--?\d+-\d+\\weights\.bin$'){
        throw "Not a standard Roots-owned shard: $p"
    }
    $parent=Split-Path $p -Parent
    $cache=Split-Path $parent -Parent
    Assert-PlainItem $cache $true
    Assert-PlainItem $parent $true
    Assert-PlainItem $p $false
}
function Read-Layout {
    $lines=[IO.File]::ReadAllLines($path,[Text.UTF8Encoding]::new($false,$true))
    if(!$lines.Count -or $lines[0] -notmatch '^ROOTS_STRIPE_1 (\d+) (\d+) (\d+) (\d+)$'){throw 'Invalid stripe manifest header.'}
    $size=[long]$Matches[1];$stripe=[long]$Matches[2];$lanes=[int]$Matches[3];$count=[int]$Matches[4]
    if($size -le 0 -or $stripe -le 0 -or $stripe -gt 64MB -or $lanes -lt 1 -or $lanes -gt 16 -or $count -lt 1 -or $count -gt 1000000 -or $lines.Count -ne (1+$lanes+$count)){
        throw 'Invalid stripe manifest dimensions.'
    }
    $files=@()
    $sizes=@(for($i=0;$i -lt $lanes;$i++){[long]0})
    for($i=0;$i -lt $lanes;$i++){
        $line=$lines[1+$i]
        if($line -notmatch '^"((?:[^"\\]|\\["\\])*)"$'){throw 'Invalid quoted shard path.'}
        $file=$Matches[1].Replace('\\','\').Replace('\"','"')
        Assert-ShardPath $file
        if($files -contains $file){throw "Duplicate shard: $file"}
        $files+=@($file)
    }
    [long]$at=0
    for($i=1+$lanes;$i -lt $lines.Count;$i++){
        if($lines[$i] -notmatch '^(\d+) (\d+) (\d+) (\d+)$'){throw 'Invalid stripe extent.'}
        $logical=[long]$Matches[1];$physical=[long]$Matches[2];$length=[long]$Matches[3];$lane=[int]$Matches[4]
        if($lane -lt 0 -or $lane -ge $lanes -or $logical -ne $at -or $physical -ne $sizes[$lane] -or
           $length -le 0 -or $length -ne [Math]::Min($stripe,($size-$at))){throw 'Invalid stripe extent bounds.'}
        $at+=$length;$sizes[$lane]+=$length
    }
    if($at -ne $size){throw 'Incomplete stripe map.'}
    for($i=0;$i -lt $lanes;$i++){
        if((Test-Path -LiteralPath $files[$i]) -and (Get-Item -LiteralPath $files[$i]).Length -ne $sizes[$i]){
            throw "Shard size mismatch: $($files[$i])"
        }
    }
    [pscustomobject]@{Lines=$lines;Files=$files;Sizes=$sizes;Count=$lanes}
}
function Remove-Shard([string]$p){
    Assert-ShardPath $p
    if(Test-Path -LiteralPath $p){Remove-Item -LiteralPath $p -Force -ErrorAction Stop}
    $parent=Split-Path $p -Parent
    if((Test-Path -LiteralPath $parent) -and !(Get-ChildItem -LiteralPath $parent -Force | Select-Object -First 1)){
        # Nonrecursive, and never remove the shared roots-cache directory.
        [IO.Directory]::Delete($parent,$false)
    }
}
if($Action -eq 'Show'){
    $layout=Read-Layout
    for($i=0;$i -lt $layout.Count;$i++){
        [pscustomobject]@{Path=$layout.Files[$i];Bytes=$layout.Sizes[$i];Exists=(Test-Path -LiteralPath $layout.Files[$i])}
    }
    return
}
$initial=Read-Layout
$description=if($Action -eq 'Move'){"Move $From shard to $To and replace its manifest entry"}else{'Delete only listed Roots cache shards and manifest'}
if(!$PSCmdlet.ShouldProcess($path,$description)){return}
# Stop readers/engines before using either mutation. Existing reader does
# not participate in this writer lock. No force-unlock or recursive delete.
New-Item -ItemType Directory -Path $lock -ErrorAction Stop | Out-Null
try{
    $layout=Read-Layout
    if($Action -eq 'Remove'){
        foreach($file in $layout.Files){Remove-Shard $file}
        Remove-Item -LiteralPath $path -Force
        Write-Host "Removed striped cache and manifest: $path"
        return
    }
    if($From -eq $To){throw 'Source and destination drives must differ.'}
    $indices=@(for($i=0;$i -lt $layout.Count;$i++){if($layout.Files[$i].Substring(0,1) -ieq $From){$i}})
    if($indices.Count -ne 1){throw "Expected exactly one shard on $From."}
    if(@($layout.Files | Where-Object {$_.Substring(0,1) -ieq $To}).Count){throw "A shard already resides on $To; this operation moves one lane, not rebalances."}
    foreach($file in $layout.Files){if(!(Test-Path -LiteralPath $file -PathType Leaf)){throw "Missing shard: $file"}}
    $index=$indices[0]
    $old=$layout.Files[$index]
    $new=$To+$old.Substring(1)
    $dir=Split-Path $new -Parent
    $cache=Split-Path $dir -Parent
    Assert-ShardPath $new
    if(Test-Path -LiteralPath $dir){throw "Destination generation already exists: $dir"}
    $drive=Get-PSDrive -Name $To -PSProvider FileSystem
    if($null -ne $drive.Free -and $drive.Free -lt $layout.Sizes[$index]){throw "Insufficient free space on $To."}
    $tmp=$path+'.move-'+[guid]::NewGuid().ToString('N')+'.tmp'
    $backup=$tmp+'.bak'
    $published=$false
    $created=$false
    try{
        New-Item -ItemType Directory -Path $cache -Force | Out-Null
        Assert-PlainItem $cache $true
        New-Item -ItemType Directory -Path $dir -ErrorAction Stop | Out-Null
        $created=$true
        # Existing bytes keep their exact physical offsets on the new disk.
        # Buffered OS copy for relocation; no extra content readback.
        [IO.File]::Copy($old,$new,$false)
        $stream=[IO.File]::Open($new,[IO.FileMode]::Open,[IO.FileAccess]::Write,[IO.FileShare]::None)
        try{$stream.Flush($true);if($stream.Length -ne $layout.Sizes[$index]){throw 'Copied shard length mismatch.'}}finally{$stream.Dispose()}
        $layout.Lines[1+$index]='"'+$new.Replace('\','\\')+'"'
        [IO.File]::WriteAllLines($tmp,$layout.Lines,[Text.UTF8Encoding]::new($false))
        [IO.File]::Replace($tmp,$path,$backup)
        $published=$true
        try{Remove-Shard $old}catch{Write-Warning "New map is active, but old shard cleanup failed: $old. Remove that exact file after readers stop. $($_.Exception.Message)"}
        Write-Host "Moved: $old -> $new"
        Write-Host "Updated manifest: $path"
    }finally{
        if(Test-Path -LiteralPath $tmp){Remove-Item -LiteralPath $tmp -Force}
        if($published){
            if(Test-Path -LiteralPath $backup){Remove-Item -LiteralPath $backup -Force}
        }elseif($created -and !(Test-Path -LiteralPath $backup)){
            # Do not delete the destination if replacement state is uncertain.
            # If a backup exists, preserve both copies for manual recovery.
            Remove-Shard $new
        }elseif(Test-Path -LiteralPath $backup){
            Write-Warning "Replacement may be incomplete; both shards preserved. Backup: $backup"
        }
    }
}finally{
    [IO.Directory]::Delete($lock,$false)
}
