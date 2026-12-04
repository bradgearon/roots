// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
namespace Wds.Roots.Api.Lotus;

// Fixed owner-selected command inside a disposable Windows Sandbox, not a
// host process. Provision SDKs and offline package caches in a dedicated
// toolchain directory before granting it.
public sealed record DevelopmentWindowsCommand(string Executable,string[] Arguments,int TimeoutSeconds=180)
{
    public void Validate()
    {
        if(string.IsNullOrWhiteSpace(Executable)||Executable.Length>256||Executable.Contains('\\')||
            Executable.Split('/').Any(p=>p.Length==0||p is "." or ".."||p.Any(c=>char.IsControl(c)||c is ':' or '"' or '*' or '?' or '<' or '>' or '|'))||
            Path.GetExtension(Executable).ToLowerInvariant() is not (".exe" or ".cmd" or ".bat")||
            Arguments is not {Length:<=48}||Arguments.Any(x=>x==null||x.Length>1024||x.Any(char.IsControl))||
            TimeoutSeconds is <10 or >300)
            throw new ArgumentException("Invalid fixed Windows Sandbox command.");
    }
}
public sealed record DevelopmentWindowsValidationProfile(string ToolchainDirectory,
    DevelopmentWindowsCommand Build,DevelopmentWindowsCommand? Test=null,
    int MemoryMiB=4096,Dictionary<string,string>? Environment=null)
{
    public void Validate()
    {
        if(string.IsNullOrWhiteSpace(ToolchainDirectory)||ToolchainDirectory.Length>2048||
            !Path.IsPathFullyQualified(ToolchainDirectory)||!Directory.Exists(ToolchainDirectory)||
            string.Equals(Path.GetPathRoot(ToolchainDirectory),Path.TrimEndingDirectorySeparator(ToolchainDirectory),StringComparison.OrdinalIgnoreCase)||
            Build==null||MemoryMiB is <2048 or >16384||Environment is {Count:>16}||
            (Environment??new()).Any(x=>string.IsNullOrEmpty(x.Key)||x.Key.Length>64||
                !x.Key.All(c=>char.IsAsciiLetterOrDigit(c)||c=='_')||x.Value==null||x.Value.Length>2048||x.Value.Any(char.IsControl)))
            throw new ArgumentException("Select a dedicated offline Windows toolchain and bounded commands.");
        Build.Validate();Test?.Validate();
    }
}
