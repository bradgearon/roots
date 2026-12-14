param([int]$Port=18083,[switch]$SkipStreaming,[switch]$RequireFastArray,[switch]$RequireAdaptiveMemo)
$ErrorActionPreference='Stop'
$headers=@{Authorization="Bearer $(& (Join-Path $PSScriptRoot 'Get-RaxModelApiKey.ps1') -Port $Port)"}
$base="http://127.0.0.1:$Port"
function Request([string]$Path,[hashtable]$Body,[switch]$Raw){
    $data=[Text.Encoding]::UTF8.GetBytes(($Body|ConvertTo-Json -Depth 10 -Compress))
    $args=@{Uri=($base+$Path);Headers=$headers;Method='Post';ContentType='application/json; charset=utf-8';Body=$data;TimeoutSec=600}
    if($Raw){Invoke-WebRequest @args}else{Invoke-RestMethod @args}
}
$h=Invoke-RestMethod -Uri "$base/health" -Headers $headers
if($h.backend -ne 'rct' -or $h.status -ne 'ready'){throw 'Native RCT not ready'}
function Assert-MemoUsage($health,[switch]$Initial){
    $allocated=[long]$health.operation_memo_bytes
    $used=[long]$health.operation_memo_used_bytes
    $limit=[long]$health.operation_memo_capacity_limit_bytes
    if($limit -le 0 -or $allocated -le 0 -or $used -lt 0 -or $used -gt $allocated -or $allocated -gt $limit){
        throw 'Adaptive RCT operation memo accounting failed'
    }
    if($Initial -and $allocated -gt 64MB){throw 'Fresh RCT operation memo allocated beyond 64 MiB'}
}
if($RequireAdaptiveMemo){Assert-MemoUsage $h -Initial}
if($RequireFastArray){
    if($h.storage_route -ne 'rootsmap' -or $h.storage_workers -ne $true){throw 'Native RCT did not select RootsMap workers'}
    if($null -eq $h.base_hash_enabled -or $h.base_hash_enabled -ne $false){throw 'Native RCT base hashing not disabled'}
    Write-Host 'Native RCT RootsMap worker ingress selected; base SHA-256 disabled.'
}
$q='Explain in one sentence why the sky is blue.'
$r=Request '/completion' @{prompt=$q;prompt_mode='chat';n_predict=48;temperature=0}
if([string]::IsNullOrWhiteSpace($r.content) -or @($r.tokens).Count -ne $r.tokens_predicted){throw 'Native completion content/token contract failed'}
$r2=Request '/v1/completions' @{prompt=$q;prompt_mode='chat';max_tokens=48;temperature=0}
if($r.content -cne $r2.choices[0].text){throw 'Repeated deterministic completion differs between routes'}
$messages=@(@{role='user';content=$q})
$r3=Request '/v1/chat/completions' @{messages=$messages;max_tokens=48;temperature=0}
if($r.content -cne $r3.choices[0].message.content){throw 'Chat template/response contract differs'}
if(-not $SkipStreaming){
    $response=Request '/v1/chat/completions' @{messages=$messages;max_tokens=48;temperature=0;stream=$true} -Raw
    $parts=foreach($line in ($response.Content -split "\r?\n")){
        if($line.StartsWith('data: ') -and $line -ne 'data: [DONE]'){
            $event=$line.Substring(6)|ConvertFrom-Json
            if($event.error){throw $event.error}
            $event.choices[0].delta.content
        }
    }
    if(($parts -join '') -cne $r.content -or $response.Content -notmatch 'data: \[DONE\]'){throw 'Streaming output differs from completion'}
}
if($RequireAdaptiveMemo){
    Assert-MemoUsage (Invoke-RestMethod -Uri "$base/health" -Headers $headers)
    Write-Host 'Adaptive RCT memo initial allocation and live usage checks passed.'
}
$r.content
$r.telemetry|Format-List
Write-Host 'RCT API content, token count, chat and selected streaming checks passed.'
