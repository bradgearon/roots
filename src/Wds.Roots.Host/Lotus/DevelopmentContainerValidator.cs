// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Diagnostics;
using System.Text;
using System.Text.Json;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

internal interface IDevelopmentValidator
{
    Task<DevelopmentValidationReceipt> ValidateAsync(int attempt,CancellationToken ct);
}

// The owner configures a local, pre-installed, trusted Linux toolchain image.
// Only a disposable source snapshot is mounted, read-only. Build outputs live
// in bounded tmpfs, and the actual working tree is never mounted.
internal sealed class DevelopmentContainerValidator:IDevelopmentValidator
{
    readonly string id;
    readonly DevelopmentValidationProfile profile;
    readonly DevelopmentWorkspace workspace;
    readonly string directory;
    internal DevelopmentContainerValidator(string id,DevelopmentValidationProfile profile,
        DevelopmentWorkspace workspace,string directory)
    {profile.Validate();this.id=id;this.profile=profile;this.workspace=workspace;this.directory=directory;}

    internal static DevelopmentValidationProfile Load(string configuration,string id)
    {
        if(!DevelopmentValidationProfile.ValidId(id)||!File.Exists(configuration)||new FileInfo(configuration).Length>65536)
            throw new ArgumentException("Configure the selected local validation profile first.");
        var profiles=JsonSerializer.Deserialize<Dictionary<string,DevelopmentValidationProfile>>(File.ReadAllText(configuration),
            new JsonSerializerOptions(JsonSerializerDefaults.Web){UnmappedMemberHandling=System.Text.Json.Serialization.JsonUnmappedMemberHandling.Disallow});
        if(profiles==null||profiles.Count>16||!profiles.TryGetValue(id,out var profile)||profile==null)
            throw new ArgumentException("Unknown validation profile.");
        profile.Validate();return profile;
    }

    internal static string[] Arguments(DevelopmentValidationProfile p,string snapshot,string name,DevelopmentValidationCommand command)
    {
        if(!Path.IsPathFullyQualified(snapshot)||snapshot.Any(c=>char.IsControl(c)||c is ',' or '"')||
            !name.StartsWith("roots-dev-",StringComparison.Ordinal)||!name.All(c=>char.IsAsciiLetterOrDigit(c)||c=='-'))
            throw new ArgumentException("Invalid sandbox snapshot or identity.");
        string memory=p.MemoryMiB.ToString(System.Globalization.CultureInfo.InvariantCulture)+"m";
        string work=p.ScratchMiB.ToString(System.Globalization.CultureInfo.InvariantCulture)+"m";
        // The shell text is constant host code, not a model or repository
        // string. The owner-configured command is passed as distinct argv.
        return ["--host",p.LocalHost,"run","--rm","--name",name,"--pull","never",
            "--network","none","--ipc","private","--read-only","--cap-drop","ALL",
            "--security-opt","no-new-privileges=true","--user","65534:65534",
            "--pids-limit","128","--memory",memory,"--memory-swap",memory,
            "--cpus",p.Cpus.ToString(System.Globalization.CultureInfo.InvariantCulture),
            "--log-driver","local","--log-opt","max-size=1m","--log-opt","max-file=1",
            "--no-healthcheck","--init",
            "--mount","type=bind,source="+snapshot+",target=/input,readonly",
            "--tmpfs","/work:rw,exec,nosuid,nodev,mode=1777,size="+work,
            "--tmpfs","/tmp:rw,exec,nosuid,nodev,mode=1777,size=256m",
            "--env","HOME=/tmp","--env","DOTNET_CLI_HOME=/tmp","--env","DOTNET_CLI_TELEMETRY_OPTOUT=1",
            "--entrypoint","/bin/sh",p.ImageId,"-c",
            "cp -R /input/. /work/ && cd /work && exec \"$@\"","roots-validation",command.Executable,..command.Arguments];
    }

    sealed class CleanupUnconfirmedException(string message,Exception inner):InvalidOperationException(message,inner){}
    sealed record ProcessResult(int? Code,bool TimedOut,string Output);
    static async Task<string> DrainAsync(StreamReader reader)
    {
        // Keep bounded first/tail output and still drain all pipe bytes.
        const int headLimit=1500,tailLimit=3500;
        char[] buffer=new char[2048];
        var head=new StringBuilder();var tail=new StringBuilder();
        long count=0;
        while(true){
            int n=await reader.ReadAsync(buffer.AsMemory());
            if(n==0)break;
            count+=n;
            int first=Math.Min(n,Math.Max(0,headLimit-head.Length));
            if(first>0)head.Append(buffer,0,first);
            if(n>first)tail.Append(buffer,first,n-first);
            if(tail.Length>tailLimit)tail.Remove(0,tail.Length-tailLimit);
        }
        return head.ToString()+(count>head.Length+tail.Length?"\n[output truncated]\n":"")+tail;
    }
    async Task<ProcessResult> ExecuteAsync(string[] arguments,TimeSpan limit,CancellationToken ct)
    {
        var start=new ProcessStartInfo(profile.DockerPath){
            UseShellExecute=false,RedirectStandardOutput=true,RedirectStandardError=true,CreateNoWindow=true,
            WorkingDirectory=Path.GetDirectoryName(profile.DockerPath)!
        };
        foreach(var key in start.Environment.Keys.Where(k=>k.StartsWith("DOCKER_",StringComparison.OrdinalIgnoreCase)||
            k.EndsWith("_PROXY",StringComparison.OrdinalIgnoreCase)).ToArray())start.Environment.Remove(key);
        foreach(string arg in arguments)start.ArgumentList.Add(arg);
        using var process=Process.Start(start)??throw new IOException("Docker client unavailable.");
        var stdout=DrainAsync(process.StandardOutput);var stderr=DrainAsync(process.StandardError);
        using var stop=CancellationTokenSource.CreateLinkedTokenSource(ct);
        stop.CancelAfter(limit);
        bool timedOut=false;
        try{await process.WaitForExitAsync(stop.Token);}
        catch(OperationCanceledException){
            timedOut=true;
            try{if(!process.HasExited)process.Kill(true);}catch(InvalidOperationException){}
            using var reap=new CancellationTokenSource(TimeSpan.FromSeconds(5));
            await process.WaitForExitAsync(reap.Token);
        }
        string output=await stdout.WaitAsync(TimeSpan.FromSeconds(5))+"\n"+await stderr.WaitAsync(TimeSpan.FromSeconds(5));
        // Remove terminal control sequences from evidence shown to Spark/UI.
        output=new string(output.Where(c=>!char.IsControl(c)||c is '\n' or '\r' or '\t').ToArray());
        ct.ThrowIfCancellationRequested();
        return new(timedOut?null:process.ExitCode,timedOut,output);
    }
    async Task<DevelopmentValidationStep> RunStepAsync(string kind,DevelopmentValidationCommand command,
        string snapshot,CancellationToken ct)
    {
        string name="roots-dev-"+Guid.NewGuid().ToString("N");
        var timer=Stopwatch.StartNew();
        bool normal=false;
        try{
            var result=await ExecuteAsync(Arguments(profile,snapshot,name,command),TimeSpan.FromSeconds(command.TimeoutSeconds),ct);
            normal=!result.TimedOut&&result.Code==0;
            string status=result.TimedOut?"TimedOut":result.Code==0?"Passed":result.Code is 125 or 126 or 127?"Unavailable":"Failed";
            return new(kind,status,result.Code,timer.ElapsedMilliseconds,result.Output);
        }catch(Exception e) when(e is IOException or System.ComponentModel.Win32Exception or TimeoutException){
            return new(kind,"Unavailable",null,timer.ElapsedMilliseconds,e.GetType().Name);
        }finally{
            if(!normal){
                // Killing the CLI is not sufficient to stop a daemon-owned
                // container. Explicitly remove only this generated name.
                try{
                    var cleanup=await ExecuteAsync(["--host",profile.LocalHost,"rm","-f",name],TimeSpan.FromSeconds(10),CancellationToken.None);
                    if(cleanup.Code!=0&&!cleanup.Output.Contains("No such container",StringComparison.OrdinalIgnoreCase))
                        throw new IOException("Validation container cleanup not confirmed: "+name);
                }catch(Exception e) when(e is not OutOfMemoryException){
                    Console.Error.WriteLine("Roots development sandbox cleanup unconfirmed: "+name+" ("+e.GetType().Name+")");
                    throw new CleanupUnconfirmedException("Validation container cleanup unconfirmed; inspect the local daemon.",e);
                }
            }
        }
    }
    public async Task<DevelopmentValidationReceipt> ValidateAsync(int attempt,CancellationToken ct)
    {
        string snapshot=Path.Combine(directory,"validation-"+Guid.NewGuid().ToString("N"));
        bool cleanupUnconfirmed=false;
        try{
            string revision=workspace.MaterializeValidation(snapshot,ct);
            var steps=new List<DevelopmentValidationStep>();
            var build=await RunStepAsync("build",profile.Build,snapshot,ct);
            steps.Add(build);
            if(profile.Test!=null&&build.Status=="Passed")
                steps.Add(await RunStepAsync("test",profile.Test,snapshot,ct));
            if(profile.Test!=null&&build.Status!="Passed")
                steps.Add(new("test","Skipped",null,0,"Build did not pass."));
            if(workspace.Revision(verify:true)!=revision)
                throw new IOException("Workspace revision changed during validation.");
            return new(id,revision,attempt,steps.ToArray(),DateTimeOffset.UtcNow);
        }catch(CleanupUnconfirmedException){cleanupUnconfirmed=true;throw;}
        finally{
            if(!cleanupUnconfirmed&&Directory.Exists(snapshot))Directory.Delete(snapshot,true);
        }
    }
}
