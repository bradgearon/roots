// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Text.RegularExpressions;
namespace Wds.Roots.Api.Lotus;

// Selected by ID only. Executable paths, image identity and commands are
// configured by the local owner, never supplied by a model or remote worker.
public sealed record DevelopmentValidationCommand(string Executable,string[] Arguments,int TimeoutSeconds=90)
{
    public void Validate()
    {
        if(string.IsNullOrEmpty(Executable)||Executable.Length>256||!Executable.StartsWith('/')||
            Executable.Any(c=>char.IsControl(c)||char.IsWhiteSpace(c))||Executable.Contains('\\')||
            Executable.Split('/').Any(p=>p is "." or "..")||
            Arguments is not {Length:<=48}||Arguments.Any(a=>a==null||a.Length>1024||a.Any(char.IsControl))||
            TimeoutSeconds is <5 or >180)
            throw new ArgumentException("Invalid owner-configured validation command.");
    }
}
public sealed record DevelopmentValidationProfile(string DockerPath,string ImageId,
    DevelopmentValidationCommand Build,DevelopmentValidationCommand? Test=null,
    int MemoryMiB=2048,int Cpus=2,int ScratchMiB=1024,string? DockerHost=null)
{
    public static bool ValidId(string? id)=>id is {Length:>=1 and <=64}&&
        id.All(c=>char.IsAsciiLetterOrDigit(c)||c is '-' or '_');
    public void Validate()
    {
        if(string.IsNullOrWhiteSpace(DockerPath)||DockerPath.Length>2048||!Path.IsPathFullyQualified(DockerPath)||
            !File.Exists(DockerPath)||ImageId==null||!ImageId.StartsWith("sha256:",StringComparison.Ordinal)||
            !PoeticCache.IsDigest(ImageId[7..])||ImageId[7..]==PoeticCache.EmptyDigest||
            Build==null||MemoryMiB is <512 or >8192||Cpus is <1 or >8||
            ScratchMiB is <128 or >4096||ScratchMiB>=MemoryMiB||
            DockerHost!=null&&DockerHost is not ("unix:///var/run/docker.sock" or "npipe:////./pipe/docker_engine" or "npipe:////./pipe/dockerDesktopLinuxEngine"))
            throw new ArgumentException("Select a local Docker executable and an already installed, digest-pinned Linux image.");
        if(DockerHost!=null&&OperatingSystem.IsWindows()!=DockerHost.StartsWith("npipe:",StringComparison.Ordinal))
            throw new ArgumentException("Docker endpoint must be local to the current OS.");
        Build.Validate();Test?.Validate();
    }
    public string LocalHost=>DockerHost??(OperatingSystem.IsWindows()?"npipe:////./pipe/docker_engine":"unix:///var/run/docker.sock");
}
public sealed record DevelopmentValidationStep(string Kind,string Status,int? ExitCode,long ElapsedMs,string Output);
public sealed record DevelopmentValidationReceipt(string Profile,string Revision,int Attempt,
    DevelopmentValidationStep[] Steps,DateTimeOffset At)
{
    public bool Passed=>Steps.Length>0&&Steps.All(x=>x.Status=="Passed"&&x.ExitCode==0);
}
public sealed record DevelopmentSymbol(string Path,int Line,string Kind,string Name,string Signature,string Revision);
public sealed record DevelopmentDependency(string Path,int Line,string Declaration,string Revision);
public sealed record DevelopmentDocumentHit(int Source,string Title,string Url,string Description);
