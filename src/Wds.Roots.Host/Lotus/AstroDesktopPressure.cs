// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

// Local-only, privilege-free signals. No shader files, process command lines,
// window titles or screen contents are collected. Recognized GPU-heavy
// executables are detected in a process snapshot before their next allocation.
internal sealed class AstroDesktopPressure:IDisposable
{
    readonly string path;
    readonly Dictionary<string,long> profiles=new(StringComparer.Ordinal);
    readonly Dictionary<int,int> sustained=new();
    readonly AstroPdhGpu pdh=new();
    readonly AstroNvml nvml=new();
    long lastScan;
    bool learnedRunning;
    static readonly HashSet<string> Excluded=new(StringComparer.OrdinalIgnoreCase){
        "dwm","explorer","system","idle","svchost","csrss","winlogon","taskmgr",
        "llama-server","whisper-server","tts-server","six-stars","six-stars-launcher","dotnet",
        "roots-surface-audio","roots-inworld-worker","roots-speaker-worker","Wds.Roots.Host",
        "chrome","msedge","firefox","brave","opera","devenv","Code","Discord","steam","steamwebhelper"
    };
    internal AstroDesktopPressure(string path)
    {
        this.path=path;
        try{
            if(File.Exists(path)&&new FileInfo(path).Length<=65536){
                var saved=JsonSerializer.Deserialize<Dictionary<string,long>>(File.ReadAllText(path));
                if(saved!=null)foreach(var item in saved.Where(x=>x.Key.Length==64&&x.Key.All(Uri.IsHexDigit)&&x.Value>0).Take(256))
                    profiles[item.Key]=item.Value;
            }
        }catch(Exception e) when(e is IOException or UnauthorizedAccessException or JsonException){}
    }
    static string Key(string name)=>Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(name.ToLowerInvariant())));
    internal AstroPressureReading Sample(AstroResidencySettings settings,AstroHardware? fallback,int brainPid)
    {
        var foreground=GetForegroundWindow();
        _=GetWindowThreadProcessId(foreground,out uint fg);
        bool full=settings.FullscreenPriority&&AstroHardwareReadings.Foreground()==AstroForeground.Busy;
        if(full&&fg!=0){
            try{using var p=Process.GetProcessById((int)fg);if(p.ProcessName is "six-stars" or "six-stars-launcher")full=false;}
            catch(ArgumentException){}
            catch(InvalidOperationException){}
        }
        long now=Environment.TickCount64;
        if(now-lastScan>=750||lastScan==0){
            lastScan=now;
            if(settings.LearnApplications)Scan((int)fg,brainPid);
            else learnedRunning=false;
        }
        long? available=nvml.FreeMiB();
        bool fresh=fallback!=null&&DateTimeOffset.UtcNow.ToUnixTimeMilliseconds()-fallback.ObservedUnixMs is >=0 and <=25000;
        if(available==null&&fresh&&fallback!.Gpus.Length>0)available=fallback.Gpus.Min(x=>x.FreeMiB);
        return new(available,fresh?fallback!.AvailableRamBytes/1048576:null,full,learnedRunning,profiles.Count);
    }
    void Scan(int foreground,int brainPid)
    {
        var memory=pdh.SampleMiB();
        bool changed=false;learnedRunning=false;
        var live=new HashSet<int>();
        foreach(var p in Process.GetProcesses()){
            using(p){
                try{
                    int id=p.Id;string name=p.ProcessName;
                    if(id==brainPid||id==Environment.ProcessId||Excluded.Contains(name)||name.StartsWith("roots-",StringComparison.OrdinalIgnoreCase)||
                        name.StartsWith("Wds.Roots.",StringComparison.OrdinalIgnoreCase))continue;
                    string key=Key(name);live.Add(id);
                    if(profiles.ContainsKey(key))learnedRunning=true;
                    // Learn only substantial measured dedicated allocation,
                    // not a fullscreen window alone. Two samples avoid noise.
                    long used=memory.GetValueOrDefault(id);
                    int count=used>=2048&&(id==foreground||used>=4096)?sustained.GetValueOrDefault(id)+1:0;
                    sustained[id]=Math.Min(count,2);
                    if(count>=2){
                        learnedRunning=true;
                        if(!profiles.TryGetValue(key,out long old)||used>old+256){
                            profiles[key]=used;changed=true;
                        }
                    }
                }catch(Exception e) when(e is InvalidOperationException or System.ComponentModel.Win32Exception or NotSupportedException){}
            }
        }
        foreach(int pid in sustained.Keys.Where(pid=>!live.Contains(pid)).ToArray())sustained.Remove(pid);
        if(changed){
            while(profiles.Count>256)profiles.Remove(profiles.MinBy(x=>x.Value).Key);
            try{PoeticProvider.Atomic(path,profiles);}catch(Exception e) when(e is IOException or UnauthorizedAccessException){}
        }
    }
    [DllImport("user32.dll")]static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll")]static extern uint GetWindowThreadProcessId(IntPtr hwnd,out uint processId);
    public void Dispose(){pdh.Dispose();nvml.Dispose();}
}

// WDDM per-process dedicated-memory counters. If the counter isn't installed
// or the driver doesn't expose it, fall back to fullscreen + global VRAM.
internal sealed class AstroPdhGpu:IDisposable
{
    IntPtr query,counter;
    internal AstroPdhGpu()
    {
        if(!OperatingSystem.IsWindows()||!Environment.Is64BitProcess)return;
        try{
            if(PdhOpenQueryW(null,UIntPtr.Zero,out query)!=0)return;
            if(PdhAddEnglishCounterW(query,@"\GPU Process Memory(*)\Dedicated Usage",UIntPtr.Zero,out counter)!=0){Dispose();return;}
        }catch(Exception e) when(e is DllNotFoundException or EntryPointNotFoundException){Dispose();}
    }
    internal Dictionary<int,long> SampleMiB()
    {
        var result=new Dictionary<int,long>();
        if(query==IntPtr.Zero||counter==IntPtr.Zero||PdhCollectQueryData(query)!=0)return result;
        uint bytes=0,count=0;
        const uint fmt=0x400; // PDH_FMT_LARGE
        if(PdhGetFormattedCounterArrayW(counter,fmt,ref bytes,out count,IntPtr.Zero)!=0x800007D2||bytes is 0 or >8388608)return result;
        IntPtr buffer=Marshal.AllocHGlobal((int)bytes);
        try{
            if(PdhGetFormattedCounterArrayW(counter,fmt,ref bytes,out count,buffer)!=0||count>bytes/24)return result;
            for(int i=0;i<count;i++){
                IntPtr item=IntPtr.Add(buffer,i*24);
                uint status=unchecked((uint)Marshal.ReadInt32(item,8));
                string? name=Marshal.PtrToStringUni(Marshal.ReadIntPtr(item));
                long value=Marshal.ReadInt64(item,16);
                if(status>1||value<0||name==null||!name.StartsWith("pid_",StringComparison.OrdinalIgnoreCase))continue;
                int end=name.IndexOf('_',4);
                if(end<0||!int.TryParse(name.AsSpan(4,end-4),out int pid))continue;
                result[pid]=result.GetValueOrDefault(pid)+value/1048576;
            }
        }finally{Marshal.FreeHGlobal(buffer);}
        return result;
    }
    [DllImport("pdh.dll",CharSet=CharSet.Unicode,ExactSpelling=true)]static extern uint PdhOpenQueryW(string? source,UIntPtr user,out IntPtr query);
    [DllImport("pdh.dll",CharSet=CharSet.Unicode,ExactSpelling=true)]static extern uint PdhAddEnglishCounterW(IntPtr query,string path,UIntPtr user,out IntPtr counter);
    [DllImport("pdh.dll")]static extern uint PdhCollectQueryData(IntPtr query);
    [DllImport("pdh.dll",ExactSpelling=true)]static extern uint PdhGetFormattedCounterArrayW(IntPtr counter,uint format,ref uint bytes,out uint count,IntPtr items);
    [DllImport("pdh.dll")]static extern uint PdhCloseQuery(IntPtr query);
    public void Dispose(){if(query!=IntPtr.Zero){PdhCloseQuery(query);query=counter=IntPtr.Zero;}}
}

// NVML is loaded only from Windows/NVIDIA install directories. Native
// polling avoids starting nvidia-smi on every 500 ms controller heartbeat.
internal sealed class AstroNvml:IDisposable
{
    IntPtr library;
    Shutdown? shutdown;
    Memory? memory;
    readonly List<IntPtr> devices=new();
    bool initialized;
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]delegate int Init();
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]delegate int Shutdown();
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]delegate int Count(out uint count);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]delegate int Handle(uint index,out IntPtr device);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]delegate int Memory(IntPtr device,out MemoryInfo info);
    [StructLayout(LayoutKind.Sequential)]struct MemoryInfo{public ulong Total,Free,Used;}
    internal AstroNvml()
    {
        if(!OperatingSystem.IsWindows())return;
        try{
            foreach(string candidate in new[]{Path.Combine(Environment.SystemDirectory,"nvml.dll"),
                Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles),"NVIDIA Corporation","NVSMI","nvml.dll")})
                if(NativeLibrary.TryLoad(candidate,out library))break;
            if(library==IntPtr.Zero)return;
            T Load<T>(string name) where T:Delegate=>Marshal.GetDelegateForFunctionPointer<T>(NativeLibrary.GetExport(library,name));
            shutdown=Load<Shutdown>("nvmlShutdown");
            if(Load<Init>("nvmlInit_v2")()!=0){Dispose();return;}
            initialized=true;
            if(Load<Count>("nvmlDeviceGetCount_v2")(out uint n)!=0||n is 0 or >64){Dispose();return;}
            var handle=Load<Handle>("nvmlDeviceGetHandleByIndex_v2");
            memory=Load<Memory>("nvmlDeviceGetMemoryInfo");
            for(uint i=0;i<n;i++)if(handle(i,out var device)==0)devices.Add(device);
        }catch(Exception e) when(e is DllNotFoundException or EntryPointNotFoundException or BadImageFormatException){Dispose();}
    }
    internal long? FreeMiB()
    {
        if(memory==null||devices.Count==0)return null;
        long? free=null;
        foreach(var device in devices)if(memory(device,out var info)==0){
            long mib=(long)(info.Free/1048576);free=free==null?mib:Math.Min(free.Value,mib);
        }else return null;
        return free;
    }
    public void Dispose(){
        memory=null;devices.Clear();
        if(initialized){shutdown?.Invoke();initialized=false;}
        if(library!=IntPtr.Zero){NativeLibrary.Free(library);library=IntPtr.Zero;}
    }
}
