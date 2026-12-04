// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Management;
using System.Runtime.InteropServices;

namespace Wds.Roots.Host;

// The WMI process trace provider delivers start/stop notifications (no
// intrinsic WITHIN polling query). Window hooks live on a message-loop
// thread. DXGI signals budget changes; NVML is sampled by Astro afterward.
internal sealed class AstroDesktopEvents:IDisposable
{
    readonly Action signal;
    readonly Thread thread;
    uint threadId;
    int stopping;
    internal AstroDesktopEvents(Action signal)
    {
        this.signal=signal;
        thread=new Thread(Run){IsBackground=true,Name="Roots Astro desktop events"};
        thread.Start();
    }
    void Run()
    {
        // Establish the message queue before publishing the thread ID.
        _=PeekMessageW(out _,IntPtr.Zero,0,0,0);
        Volatile.Write(ref threadId,GetCurrentThreadId());
        if(Volatile.Read(ref stopping)!=0)return;
        ManagementEventWatcher? starts=null,stops=null;
        AstroDxgiBudgetEvents? gpu=null;
        IntPtr foreground=IntPtr.Zero,location=IntPtr.Zero;
        bool wasFull=AstroHardwareReadings.Foreground()==Wds.Roots.Api.Lotus.AstroForeground.Busy;
        WinEventProc callback=(_,kind,hwnd,obj,child,_,_)=>{
            if(hwnd==IntPtr.Zero||obj!=0||child!=0)return;
            if(kind==3){wasFull=AstroHardwareReadings.Foreground()==Wds.Roots.Api.Lotus.AstroForeground.Busy;signal();}
            else if(hwnd==GetForegroundWindow()){
                bool full=AstroHardwareReadings.Foreground()==Wds.Roots.Api.Lotus.AstroForeground.Busy;
                if(full!=wasFull){wasFull=full;signal();}
            }
        };
        try{
            foreground=SetWinEventHook(3,3,IntPtr.Zero,callback,0,0,0);
            location=SetWinEventHook(0x800B,0x800B,IntPtr.Zero,callback,0,0,0);
            starts=Watch("Win32_ProcessStartTrace");
            stops=Watch("Win32_ProcessStopTrace");
            gpu=new AstroDxgiBudgetEvents(signal);
            Console.WriteLine("ASTRO EVENTS   process trace="+(starts!=null&&stops!=null)+
                " window="+(foreground!=IntPtr.Zero&&location!=IntPtr.Zero)+" DXGI="+gpu.Available);
            signal();
            while(Volatile.Read(ref stopping)==0&&GetMessageW(out var msg,IntPtr.Zero,0,0)>0)
            {TranslateMessage(ref msg);DispatchMessageW(ref msg);}
        }
        catch(Exception e) when(e is not OutOfMemoryException)
        {Console.Error.WriteLine("Astro desktop notifications unavailable: "+e.GetType().Name);}
        finally{
            if(foreground!=IntPtr.Zero)UnhookWinEvent(foreground);
            if(location!=IntPtr.Zero)UnhookWinEvent(location);
            GC.KeepAlive(callback);
            gpu?.Dispose();
            Close(starts);Close(stops);
        }
    }
    ManagementEventWatcher? Watch(string eventClass)
    {
        ManagementEventWatcher? watcher=null;
        try{
            watcher=new ManagementEventWatcher(new WqlEventQuery("SELECT * FROM "+eventClass));
            watcher.EventArrived+=OnProcess;
            watcher.Start();
            return watcher;
        }catch(Exception e) when(e is not OutOfMemoryException){
            Close(watcher);
            return null; // existing hardware event fallback covers unavailable WMI
        }
    }
    void OnProcess(object sender,EventArrivedEventArgs args)=>signal();
    void Close(ManagementEventWatcher? watcher)
    {
        if(watcher==null)return;
        watcher.EventArrived-=OnProcess;
        try{watcher.Stop();}catch(Exception e) when(e is not OutOfMemoryException){}
        try{watcher.Dispose();}catch(Exception e) when(e is not OutOfMemoryException){}
    }
    public void Dispose()
    {
        Interlocked.Exchange(ref stopping,1);
        uint id=Volatile.Read(ref threadId);
        if(id!=0)PostThreadMessageW(id,0x0012,UIntPtr.Zero,IntPtr.Zero);
        // A blocked WMI provider must not prevent Roots shutting down. Its
        // thread owns and releases the subscriptions when it returns.
        thread.Join(TimeSpan.FromSeconds(2));
    }
    [UnmanagedFunctionPointer(CallingConvention.Winapi)]
    delegate void WinEventProc(IntPtr hook,uint kind,IntPtr window,int objectId,int childId,uint thread,uint time);
    [StructLayout(LayoutKind.Sequential)]struct Msg
    {public IntPtr Hwnd;public uint Message;public UIntPtr WParam;public IntPtr LParam;public uint Time;public int X,Y;public uint Private;}
    [DllImport("kernel32.dll")]static extern uint GetCurrentThreadId();
    [DllImport("user32.dll")]static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll")]static extern IntPtr SetWinEventHook(uint min,uint max,IntPtr module,WinEventProc proc,uint process,uint thread,uint flags);
    [DllImport("user32.dll")][return:MarshalAs(UnmanagedType.Bool)]static extern bool UnhookWinEvent(IntPtr hook);
    [DllImport("user32.dll")][return:MarshalAs(UnmanagedType.Bool)]static extern bool PeekMessageW(out Msg msg,IntPtr window,uint min,uint max,uint remove);
    [DllImport("user32.dll")]static extern int GetMessageW(out Msg msg,IntPtr window,uint min,uint max);
    [DllImport("user32.dll")][return:MarshalAs(UnmanagedType.Bool)]static extern bool TranslateMessage(ref Msg msg);
    [DllImport("user32.dll")]static extern IntPtr DispatchMessageW(ref Msg msg);
    [DllImport("user32.dll")][return:MarshalAs(UnmanagedType.Bool)]static extern bool PostThreadMessageW(uint thread,uint msg,UIntPtr wp,IntPtr lp);
}

// Explicit COM ABI slots are from IDXGIFactory1 and IDXGIAdapter3. No
// GPU allocations or reservations; events are just reasons to resample.
internal sealed class AstroDxgiBudgetEvents:IDisposable
{
    static readonly Guid FactoryId=new("770aae78-f26f-4dba-a829-253c83d1b387");
    static readonly Guid AdapterId=new("645967a4-1392-4310-a798-8053ce3e93fd");
    readonly List<Registration> registrations=new();
    internal bool Available=>registrations.Count>0;
    [UnmanagedFunctionPointer(CallingConvention.Winapi)]delegate int EnumAdapters1(IntPtr self,uint index,out IntPtr adapter);
    [UnmanagedFunctionPointer(CallingConvention.Winapi)]delegate int RegisterBudget(IntPtr self,IntPtr handle,out uint cookie);
    [UnmanagedFunctionPointer(CallingConvention.Winapi)]delegate void UnregisterBudget(IntPtr self,uint cookie);
    static T Method<T>(IntPtr obj,int index) where T:Delegate=>Marshal.GetDelegateForFunctionPointer<T>(
        Marshal.ReadIntPtr(Marshal.ReadIntPtr(obj),index*IntPtr.Size));
    [DllImport("dxgi.dll",ExactSpelling=true)]static extern int CreateDXGIFactory1(ref Guid iid,out IntPtr factory);
    internal AstroDxgiBudgetEvents(Action signal)
    {
        IntPtr factory=IntPtr.Zero;
        try{
            Guid id=FactoryId;
            if(CreateDXGIFactory1(ref id,out factory)<0||factory==IntPtr.Zero)return;
            var enumerate=Method<EnumAdapters1>(factory,12);
            for(uint i=0;i<32;i++){
                if(enumerate(factory,i,out var adapter)<0||adapter==IntPtr.Zero)break;
                IntPtr adapter3=IntPtr.Zero;
                try{
                    Guid iid=AdapterId;
                    if(Marshal.QueryInterface(adapter,ref iid,out adapter3)<0||adapter3==IntPtr.Zero)continue;
                    var registration=Registration.TryCreate(adapter3,signal);
                    if(registration!=null){registrations.Add(registration);adapter3=IntPtr.Zero;}
                }finally{
                    if(adapter3!=IntPtr.Zero)Marshal.Release(adapter3);
                    Marshal.Release(adapter);
                }
            }
        }catch(Exception e) when(e is DllNotFoundException or EntryPointNotFoundException or COMException or ArgumentException or NotSupportedException){}
        finally{if(factory!=IntPtr.Zero)Marshal.Release(factory);}
    }
    sealed class Registration:IDisposable
    {
        readonly IntPtr adapter;
        readonly uint cookie;
        readonly AutoResetEvent changed;
        readonly RegisteredWaitHandle wait;
        Registration(IntPtr adapter,uint cookie,AutoResetEvent changed,RegisteredWaitHandle wait)
        {this.adapter=adapter;this.cookie=cookie;this.changed=changed;this.wait=wait;}
        internal static Registration? TryCreate(IntPtr adapter,Action signal)
        {
            var ev=new AutoResetEvent(false);
            uint cookie=0;bool registered=false;
            try{
                if(Method<RegisterBudget>(adapter,16)(adapter,ev.SafeWaitHandle.DangerousGetHandle(),out cookie)<0)
                    return null;
                registered=true;
                var wait=ThreadPool.RegisterWaitForSingleObject(ev,(_,_)=>signal(),null,Timeout.Infinite,false);
                var result=new Registration(adapter,cookie,ev,wait);
                ev=null!;return result;
            }finally{
                if(ev!=null){
                    if(registered)Method<UnregisterBudget>(adapter,17)(adapter,cookie);
                    ev.Dispose();
                }
            }
        }
        public void Dispose()
        {
            wait.Unregister(null);
            Method<UnregisterBudget>(adapter,17)(adapter,cookie);
            changed.Dispose();Marshal.Release(adapter);
        }
    }
    public void Dispose(){foreach(var registration in registrations)registration.Dispose();registrations.Clear();}
}
