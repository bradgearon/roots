// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text.Json;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

internal sealed record AstroProfile(string Model, string? ModelSha256, string Backend, string Runtime,
    int? BackendSlots, int? ContextSize, bool Managed);
internal sealed record AstroGpu(int Index, long TotalMiB, long FreeMiB, int UtilizationPercent,string? Uuid=null);
internal sealed record AstroHardware(long ObservedUnixMs, int LogicalCpuCount, long? AvailableRamBytes,
    long? TotalRamBytes, AstroGpu[] Gpus, string GpuSource,double? CpuUtilizationPercent=null);

// Host-owned background sampling only. No commands supplied by the network,
// no dependency installation, no GPU benchmark or new inference.
internal sealed class AstroLocalMonitor : IAsyncDisposable
{
    sealed record Saved(int Version, AstroProfile Profile, AstroPerformance Performance);
    readonly CancellationTokenSource stop = new();
    readonly Task worker;
    readonly string? historyPath;
    readonly AstroProfile profile;
    readonly AstroPerformanceIndex index;
    AstroHardware? hardware;
    readonly SemaphoreSlim sampling=new(1,1);
    (ulong Idle,ulong Total)? previousCpu=AstroHardwareReadings.CpuTimes();
    public AstroLocalMonitor(AstroProfile profile, string directory)
    {
        this.profile = profile;
        AstroPerformance? restored = null;
        // Unknown/external identities must never inherit another model's rate.
        if (profile.Managed && profile.ModelSha256 is {Length:64} digest && digest.All(Uri.IsHexDigit) &&
            profile.BackendSlots is >0 && profile.ContextSize is >0)
        {
            try
            {
                Directory.CreateDirectory(directory);
                if (!OperatingSystem.IsWindows()) File.SetUnixFileMode(directory, UnixFileMode.UserRead|UnixFileMode.UserWrite|UnixFileMode.UserExecute);
                historyPath = Path.Combine(directory,"astro-performance.json");
                if (File.Exists(historyPath) && new FileInfo(historyPath).Length <= 16384)
                {
                    var saved = JsonSerializer.Deserialize<Saved>(File.ReadAllText(historyPath));
                    if (saved is {Version:1} && saved.Profile == profile && saved.Performance is {Valid:true} p &&
                        p.Samples <= 256 && p.ObservedUnixMs <= DateTimeOffset.UtcNow.ToUnixTimeMilliseconds() &&
                        p.ObservedUnixMs >= DateTimeOffset.UtcNow.AddDays(-30).ToUnixTimeMilliseconds()) restored = p;
                }
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException or JsonException or ArgumentException) {}
        }
        index = new(restored);
        worker = Task.Run(RunAsync);
    }
    public AstroPerformanceIndex Index => index;
    public AstroProfile Profile => profile;
    public AstroHardware? Hardware => Volatile.Read(ref hardware);
    public bool HistoryEnabled => historyPath != null;
    internal event Action? HardwareChanged;
    // All demand-triggered and background readings use the same serialized
    // sampler. Native switching awaits real fresh readings after model exit.
    internal async Task RefreshHardwareAsync(CancellationToken ct)
    {
        using var linked=CancellationTokenSource.CreateLinkedTokenSource(ct,stop.Token);
        await sampling.WaitAsync(linked.Token).ConfigureAwait(false);
        try{
            var (available,total)=Memory();
            var gpus=await NvidiaAsync(linked.Token).ConfigureAwait(false);
            var cpu=AstroHardwareReadings.CpuTimes();
            double? utilization=AstroHardwareReadings.CpuPercent(previousCpu,cpu);
            previousCpu=cpu;
            var old=Hardware;
            long now=DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
            if(utilization==null&&old!=null&&now-old.ObservedUnixMs is >=0 and <=25000)
                utilization=old.CpuUtilizationPercent;
            Volatile.Write(ref hardware,new AstroHardware(now,Environment.ProcessorCount,
                available,total,gpus,gpus.Length>0?"nvidia-smi":"unavailable",utilization));
        }finally{sampling.Release();}
        HardwareChanged?.Invoke();
    }
    async Task RunAsync()
    {
        try{
            using var timer=new PeriodicTimer(TimeSpan.FromSeconds(10));
            do{
                try{await RefreshHardwareAsync(stop.Token);Save();}
                catch(Exception) when(!stop.IsCancellationRequested){
                    Volatile.Write(ref hardware,null);HardwareChanged?.Invoke();
                }
            }while(await timer.WaitForNextTickAsync(stop.Token));
        }catch(OperationCanceledException) when(stop.IsCancellationRequested){}
    }
    long persistedAt;
    void Save()
    {
        var current = index.Snapshot;
        if (historyPath == null || current.Samples == 0 || current.ObservedUnixMs == persistedAt) return;
        string temp = historyPath + ".tmp";
        try
        {
            File.WriteAllText(temp,JsonSerializer.Serialize(new Saved(1,profile,current)));
            if (!OperatingSystem.IsWindows()) File.SetUnixFileMode(temp, UnixFileMode.UserRead|UnixFileMode.UserWrite);
            File.Move(temp,historyPath,true);
            persistedAt = current.ObservedUnixMs;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException) {}
        finally { try { File.Delete(temp); } catch (Exception e) when (e is IOException or UnauthorizedAccessException) {} }
    }
    static (long?,long?) Memory()
    {
        if (OperatingSystem.IsWindows())
        {
            var state = new MemoryStatus { Length=(uint)Marshal.SizeOf<MemoryStatus>() };
            if (GlobalMemoryStatusEx(ref state) && state.AvailablePhysical <= long.MaxValue && state.TotalPhysical <= long.MaxValue)
                return ((long)state.AvailablePhysical,(long)state.TotalPhysical);
        }
        if (OperatingSystem.IsLinux())
        {
            long? available=null,total=null;
            foreach (var line in File.ReadLines("/proc/meminfo"))
            {
                var parts=line.Split(' ',StringSplitOptions.RemoveEmptyEntries);
                if (parts.Length<3 || parts[2]!="kB" || !long.TryParse(parts[1],out long n) || n<0 || n>long.MaxValue/1024) continue;
                if (parts[0]=="MemAvailable:") available=n*1024;
                if (parts[0]=="MemTotal:") total=n*1024;
            }
            return (available,total);
        }
        return (null,null);
    }
    [StructLayout(LayoutKind.Sequential)]
    struct MemoryStatus
    {
        public uint Length,Load;
        public ulong TotalPhysical,AvailablePhysical,TotalPageFile,AvailablePageFile,TotalVirtual,AvailableVirtual,AvailableExtendedVirtual;
    }
    [DllImport("kernel32.dll",SetLastError=true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    static extern bool GlobalMemoryStatusEx(ref MemoryStatus state);

    static async Task<AstroGpu[]> NvidiaAsync(CancellationToken ct)
    {
        string[] candidates = OperatingSystem.IsWindows() ?
            [Path.Combine(Environment.SystemDirectory,"nvidia-smi.exe"),
             Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles),"NVIDIA Corporation","NVSMI","nvidia-smi.exe"),
             Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Windows),"System32","nvidia-smi.exe")] :
            OperatingSystem.IsLinux()?["/usr/bin/nvidia-smi"]:[];
        string? path=candidates.FirstOrDefault(p=>Path.IsPathFullyQualified(p)&&File.Exists(p));
        if (path==null) return [];
        using var timeout=CancellationTokenSource.CreateLinkedTokenSource(ct);
        timeout.CancelAfter(TimeSpan.FromSeconds(2));
        using var process=new Process { StartInfo=new ProcessStartInfo(path) {
            UseShellExecute=false,CreateNoWindow=true,RedirectStandardOutput=true,
            ArgumentList={"--query-gpu=index,memory.total,memory.free,utilization.gpu,uuid","--format=csv,noheader,nounits"} } };
        try
        {
            if (!process.Start()) return [];
            var text=await process.StandardOutput.ReadToEndAsync(timeout.Token);
            await process.WaitForExitAsync(timeout.Token);
            if (process.ExitCode!=0||text.Length>8192) return [];
            return ParseNvidia(text);
        }
        catch (Exception e) when (e is OperationCanceledException or System.ComponentModel.Win32Exception or IOException)
        {
            try { if (!process.HasExited) process.Kill(); } catch {}
            ct.ThrowIfCancellationRequested();
            return [];
        }
    }
    internal static AstroGpu[] ParseNvidia(string text)
    {
        if (text.Length>8192) return [];
        var result=new List<AstroGpu>();
        foreach(var line in text.Split('\n',StringSplitOptions.RemoveEmptyEntries))
        {
            var p=line.Split(',',StringSplitOptions.TrimEntries);
            if (p.Length is not (4 or 5) || !int.TryParse(p[0],NumberStyles.None,CultureInfo.InvariantCulture,out int i) ||
                !long.TryParse(p[1],NumberStyles.None,CultureInfo.InvariantCulture,out long total) ||
                !long.TryParse(p[2],NumberStyles.None,CultureInfo.InvariantCulture,out long free) ||
                i<0 || i>1024 || total<=0 || free<0 || free>total ||
                result.Any(g=>g.Index==i) || result.Count>=16) continue;
            int utilization=int.TryParse(p[3],NumberStyles.None,CultureInfo.InvariantCulture,out int u)&&u is >=0 and <=100?u:-1;
            string? uuid=p.Length==5&&System.Text.RegularExpressions.Regex.IsMatch(p[4],@"^GPU-[0-9a-fA-F-]{36}$")?p[4]:null;
            result.Add(new(i,total,free,utilization,uuid));
        }
        return result.ToArray();
    }
    public async ValueTask DisposeAsync()
    {
        stop.Cancel();
        try { await worker; } finally { Save(); stop.Dispose(); }
    }
}
