// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Diagnostics;
using System.Text;
using System.Text.Json;
using System.Xml.Linq;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

// Windows Sandbox is an interactive VM adapter, not direct host execution.
// The writable result mount is disposable and treated as untrusted. A
// launcher exit alone is not proof that every sandbox process has stopped.
internal sealed class DevelopmentWindowsValidator:IDevelopmentValidator
{
    static readonly JsonSerializerOptions Json=new(JsonSerializerDefaults.Web);
    readonly string id,directory;
    readonly DevelopmentWorkspace workspace;
    readonly DevelopmentWindowsValidationProfile profile;
    internal DevelopmentWindowsValidator(string id,DevelopmentWindowsValidationProfile profile,
        DevelopmentWorkspace workspace,string directory)
    {
        profile.Validate();this.id=id;this.profile=profile;this.workspace=workspace;this.directory=directory;
        string tools=Path.TrimEndingDirectorySeparator(Path.GetFullPath(profile.ToolchainDirectory));
        string source=Path.TrimEndingDirectorySeparator(workspace.SourcePath);
        static bool Overlap(string a,string b)=>string.Equals(a,b,StringComparison.OrdinalIgnoreCase)||
            a.StartsWith(b+Path.DirectorySeparatorChar,StringComparison.OrdinalIgnoreCase)||
            b.StartsWith(a+Path.DirectorySeparatorChar,StringComparison.OrdinalIgnoreCase);
        if(Overlap(tools,source)||Overlap(tools,Path.GetFullPath(directory)))
            throw new ArgumentException("Use a separate dedicated toolchain directory, outside the original repository and run.");
        for(string? p=tools;p!=null;p=Path.GetDirectoryName(p))
            if((File.GetAttributes(p)&FileAttributes.ReparsePoint)!=0)throw new IOException("Linked toolchain root.");
        foreach(var command in new[]{profile.Build,profile.Test}.OfType<DevelopmentWindowsCommand>()){
            string file=Path.GetFullPath(Path.Combine(tools,command.Executable.Replace('/',Path.DirectorySeparatorChar)));
            if(!file.StartsWith(tools+Path.DirectorySeparatorChar,StringComparison.OrdinalIgnoreCase)||!File.Exists(file))
                throw new ArgumentException("Fixed command not present in offline toolchain.");
            for(string? p=file;p!=null&&!string.Equals(p,tools,StringComparison.OrdinalIgnoreCase);p=Path.GetDirectoryName(p))
                if((File.GetAttributes(p)&FileAttributes.ReparsePoint)!=0)throw new IOException("Linked toolchain command.");
        }
    }
    internal static DevelopmentWindowsValidationProfile Load(string configuration,string id)
    {
        if(!DevelopmentValidationProfile.ValidId(id)||!File.Exists(configuration)||new FileInfo(configuration).Length>65536)
            throw new ArgumentException("Configure the Windows Sandbox validation profile.");
        var profiles=JsonSerializer.Deserialize<Dictionary<string,DevelopmentWindowsValidationProfile>>(File.ReadAllText(configuration),
            new JsonSerializerOptions(Json){UnmappedMemberHandling=System.Text.Json.Serialization.JsonUnmappedMemberHandling.Disallow});
        if(profiles==null||profiles.Count>16||!profiles.TryGetValue(id,out var profile)||profile==null)
            throw new ArgumentException("Unknown Windows Sandbox validation profile.");
        profile.Validate();return profile;
    }
    internal static string Configuration(string input,string tools,string control,string output,int memory)
    {
        static XElement Map(string host,string guest,bool readOnly)=>new("MappedFolder",
            new XElement("HostFolder",host),new XElement("SandboxFolder",guest),new XElement("ReadOnly",readOnly?"true":"false"));
        return new XElement("Configuration",new XElement("VGpu","Disable"),new XElement("Networking","Disable"),
            new XElement("ClipboardRedirection","Disable"),new XElement("AudioInput","Disable"),new XElement("VideoInput","Disable"),
            new XElement("PrinterRedirection","Disable"),new XElement("ProtectedClient","Enable"),new XElement("MemoryInMB",memory),
            new XElement("MappedFolders",Map(input,@"C:\roots-input",true),Map(tools,@"C:\roots-tools",true),
                Map(control,@"C:\roots-control",true),Map(output,@"C:\roots-output",false)),
            new XElement("LogonCommand",new XElement("Command",@"powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -File C:\roots-control\validate.ps1"))).ToString();
    }

    // This script is fixed host code. Commands and argv come only from an
    // owner profile serialized as data. Never run a guest-returned command.
    internal const string GuestScript="""
        $ErrorActionPreference = 'Stop'
        $config = Get-Content -Raw -LiteralPath 'C:\roots-control\request.json' | ConvertFrom-Json
        $results = @()
        function Invoke-Check($kind, $command) {
            $watch = [Diagnostics.Stopwatch]::StartNew()
            $log = New-Object System.Text.StringBuilder
            $exe = Join-Path 'C:\roots-tools' $command.executable
            $arguments = @($command.arguments)
            $global:LASTEXITCODE = 1
            & $exe @arguments 2>&1 | ForEach-Object {
                if ($log.Length -lt 12000) {
                    $line = [string]$_
                    $remaining = 12000 - $log.Length
                    [void]$log.AppendLine($line.Substring(0,[Math]::Min($remaining,$line.Length)))
                }
            }
            $exit = [int]$LASTEXITCODE
            $state = if ($exit -eq 0) { 'Passed' } else { 'Failed' }
            return @{ kind=$kind; status=$state; exitCode=$exit; elapsedMs=$watch.ElapsedMilliseconds; output=$log.ToString() }
        }
        try {
            New-Item -ItemType Directory -Path 'C:\roots-work' | Out-Null
            Copy-Item -Path 'C:\roots-input\*' -Destination 'C:\roots-work' -Recurse -Force
            Set-Location 'C:\roots-work'
            if ($null -ne $config.environment) {
                foreach ($p in $config.environment.PSObject.Properties) {
                    [Environment]::SetEnvironmentVariable($p.Name,[string]$p.Value,'Process')
                }
            }
            $results += Invoke-Check 'build' $config.build
            if ($null -ne $config.test) {
                if ($results[0].status -eq 'Passed') { $results += Invoke-Check 'test' $config.test }
                else { $results += @{kind='test';status='Skipped';exitCode=$null;elapsedMs=0;output='Build did not pass.'} }
            }
        } catch {
            $results = @(@{kind='build';status='Unavailable';exitCode=$null;elapsedMs=0;output='Sandbox setup or command failed.'})
            if ($null -ne $config.test) { $results += @{kind='test';status='Skipped';exitCode=$null;elapsedMs=0;output='Build unavailable.'} }
        }
        @{nonce=$config.nonce;revision=$config.revision;steps=$results} | ConvertTo-Json -Depth 8 -Compress |
            Set-Content -Encoding UTF8 -LiteralPath 'C:\roots-output\result.tmp'
        Move-Item -LiteralPath 'C:\roots-output\result.tmp' -Destination 'C:\roots-output\result.json'
        shutdown.exe /s /t 0
        """;
    sealed record GuestResult(string Nonce,string Revision,DevelopmentValidationStep[] Steps);
    static bool SafeOutput(string output)
    {
        if((File.GetAttributes(output)&FileAttributes.ReparsePoint)!=0)return false;
        long bytes=0;int count=0;
        foreach(string path in Directory.EnumerateFileSystemEntries(output)){
            if(++count>4)return false;
            var attrs=File.GetAttributes(path);
            if((attrs&(FileAttributes.ReparsePoint|FileAttributes.Directory))!=0)return false;
            if(Path.GetFileName(path) is not ("result.tmp" or "result.json"))return false;
            bytes+=new FileInfo(path).Length;if(bytes>128*1024)return false;
        }
        return true;
    }
    public async Task<DevelopmentValidationReceipt> ValidateAsync(int attempt,CancellationToken ct)
    {
        if(!OperatingSystem.IsWindows()||!Environment.UserInteractive)
            throw new InvalidOperationException("Windows Sandbox requires an interactive Windows host with the feature enabled.");
        string launcher=Path.Combine(Environment.SystemDirectory,"WindowsSandbox.exe");
        if(!File.Exists(launcher))throw new InvalidOperationException("Enable Windows Sandbox before native validation.");
        if(Process.GetProcessesByName("WindowsSandboxClient").Any(p=>{using(p)return !p.HasExited;}))
            throw new InvalidOperationException("Close other Windows Sandbox sessions before native validation.");
        string snapshot=Path.Combine(directory,"validation-"+Guid.NewGuid().ToString("N"));
        // Keep all mapped content within one run directory. The existing
        // resume guard blocks unresolved validation artifacts.
        string control=snapshot+"-control",output=snapshot+"-output";
        bool safeCleanup=false;
        Process? process=null;
        try{
            string revision=workspace.MaterializeValidation(snapshot,ct);
            PoeticProvider.EnsurePrivate(control);PoeticProvider.EnsurePrivate(output);
            string nonce=Guid.NewGuid().ToString("N");
            PoeticProvider.Atomic(Path.Combine(control,"request.json"),new{nonce,revision,build=profile.Build,test=profile.Test,environment=profile.Environment});
            File.WriteAllText(Path.Combine(control,"validate.ps1"),GuestScript,new UTF8Encoding(true));
            string wsb=Path.Combine(control,"validation.wsb");
            File.WriteAllText(wsb,Configuration(snapshot,profile.ToolchainDirectory,control,output,profile.MemoryMiB));
            // No use of shell association, model-controlled process args or
            // inherited host build environment inside the guest.
            var start=new ProcessStartInfo(launcher){UseShellExecute=false};start.ArgumentList.Add(wsb);
            process=Process.Start(start)??throw new IOException("Windows Sandbox launcher unavailable.");
            using var deadline=CancellationTokenSource.CreateLinkedTokenSource(ct);
            deadline.CancelAfter(TimeSpan.FromSeconds(90+profile.Build.TimeoutSeconds+(profile.Test?.TimeoutSeconds??0)));
            string receipt=Path.Combine(output,"result.json");
            while(!File.Exists(receipt)){
                deadline.Token.ThrowIfCancellationRequested();
                if(!SafeOutput(output))throw new IOException("Unexpected sandbox output.");
                await Task.Delay(250,deadline.Token);
            }
            if(!SafeOutput(output))throw new IOException("Unexpected sandbox output.");
            byte[] receiptBytes;
            using(var stream=new FileStream(receipt,FileMode.Open,FileAccess.Read,FileShare.Read)){
                if(stream.Length is <1 or >128*1024)throw new IOException("Sandbox receipt size.");
                receiptBytes=new byte[(int)stream.Length];stream.ReadExactly(receiptBytes);
                if(stream.ReadByte()!=-1)throw new IOException("Sandbox receipt changed.");
            }
            var result=JsonSerializer.Deserialize<GuestResult>(Encoding.UTF8.GetString(receiptBytes).TrimStart('\uFEFF'),Json)
                ??throw new IOException("Missing sandbox result.");
            if(result.Nonce!=nonce||result.Revision!=revision||result.Steps==null||
                result.Steps.Length!=(profile.Test==null?1:2)||result.Steps[0].Kind!="build"||
                result.Steps.Length==2&&result.Steps[1].Kind!="test"||
                result.Steps.Any(x=>x.Output==null||x.Output.Length>13000||x.ElapsedMs<0||
                    x.Status is not ("Passed" or "Failed" or "Unavailable" or "Skipped")||
                    (x.Status=="Passed")!=(x.ExitCode==0))||
                result.Steps.Length==2&&result.Steps[0].Status!="Passed"&&result.Steps[1].Status!="Skipped"||
                workspace.Revision(true)!=revision)
                throw new IOException("Sandbox validation result correlation.");
            // The guest requests shutdown after writing its receipt. Require
            // launcher exit and no known Sandbox client process before cleanup.
            using var shutdown=CancellationTokenSource.CreateLinkedTokenSource(ct);
            shutdown.CancelAfter(TimeSpan.FromSeconds(30));
            await process.WaitForExitAsync(shutdown.Token);
            if(Process.GetProcessesByName("WindowsSandboxClient").Any(p=>{using(p)return !p.HasExited;}))
                throw new IOException("Close the Windows Sandbox client and inspect retained validation output.");
            safeCleanup=true;
            return new(id,revision,attempt,result.Steps,DateTimeOffset.UtcNow);
        }catch(Exception e) when(e is not OutOfMemoryException){
            if(process==null)safeCleanup=true;
            else try{if(!process.HasExited)process.Kill(true);}catch(Exception err) when(err is InvalidOperationException or System.ComponentModel.Win32Exception){}
            // Do not automatically retry if the detached VM or writable
            // output could still be active. Leave artifacts for inspection.
            throw new InvalidOperationException("Windows Sandbox validation incomplete; close any remaining Sandbox session and inspect validation artifacts.",e);
        }finally{
            process?.Dispose();
            if(safeCleanup){
                foreach(string path in new[]{output,control,snapshot})
                    if(Directory.Exists(path))Directory.Delete(path,true);
            }
        }
    }
}
