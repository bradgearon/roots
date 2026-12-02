// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Runtime.InteropServices;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

internal static class AstroHardwareReadings
{
    internal static (ulong Idle,ulong Total)? CpuTimes()
    {
        try{
            if(OperatingSystem.IsWindows()&&GetSystemTimes(out var idle,out var kernel,out var user))
                return (idle.Value,kernel.Value+user.Value);
            if(OperatingSystem.IsLinux()){
                var fields=File.ReadLines("/proc/stat").First().Split(' ',StringSplitOptions.RemoveEmptyEntries);
                if(fields.Length>=9&&fields[0]=="cpu"){
                    var ticks=fields.Skip(1).Take(8).Select(x=>ulong.Parse(x,System.Globalization.CultureInfo.InvariantCulture)).ToArray();
                    ulong total=0;foreach(var n in ticks)total+=n;
                    return (ticks[3]+ticks[4],total);
                }
            }
        }catch(Exception e) when(e is IOException or UnauthorizedAccessException or FormatException or OverflowException){}
        return null;
    }
    internal static double? CpuPercent((ulong Idle,ulong Total)? before,(ulong Idle,ulong Total)? after)
    {
        if(before is not { } a||after is not { } b||b.Total<=a.Total||b.Idle<a.Idle)return null;
        return Math.Clamp(100d*(1-(double)(b.Idle-a.Idle)/(b.Total-a.Total)),0,100);
    }
    // Conservative fullscreen foreground heuristic, not process-name spying,
    // game detection or exclusive GPU ownership. No titles/paths retained.
    internal static AstroForeground Foreground()
    {
        if(!OperatingSystem.IsWindows())return AstroForeground.Unknown;
        IntPtr hwnd=GetForegroundWindow();
        if(hwnd==IntPtr.Zero)return AstroForeground.Unknown;
        if(hwnd==GetShellWindow()||hwnd==GetDesktopWindow())return AstroForeground.Clear;
        if(!GetWindowRect(hwnd,out var rect))return AstroForeground.Unknown;
        IntPtr monitor=MonitorFromWindow(hwnd,2);
        var info=new MonitorInfo{Size=(uint)Marshal.SizeOf<MonitorInfo>()};
        if(monitor==IntPtr.Zero||!GetMonitorInfo(monitor,ref info))return AstroForeground.Unknown;
        return rect.Left<=info.Monitor.Left+2&&rect.Top<=info.Monitor.Top+2&&
            rect.Right>=info.Monitor.Right-2&&rect.Bottom>=info.Monitor.Bottom-2?AstroForeground.Busy:AstroForeground.Clear;
    }
    [StructLayout(LayoutKind.Sequential)]struct FileTime{public uint Low,High;public ulong Value=>((ulong)High<<32)|Low;}
    [StructLayout(LayoutKind.Sequential)]struct Rect{public int Left,Top,Right,Bottom;}
    [StructLayout(LayoutKind.Sequential)]struct MonitorInfo{public uint Size;public Rect Monitor,Work;public uint Flags;}
    [DllImport("kernel32.dll")] [return:MarshalAs(UnmanagedType.Bool)]static extern bool GetSystemTimes(out FileTime idle,out FileTime kernel,out FileTime user);
    [DllImport("user32.dll")]static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll")]static extern IntPtr GetShellWindow();
    [DllImport("user32.dll")]static extern IntPtr GetDesktopWindow();
    [DllImport("user32.dll")] [return:MarshalAs(UnmanagedType.Bool)]static extern bool GetWindowRect(IntPtr hwnd,out Rect rect);
    [DllImport("user32.dll")]static extern IntPtr MonitorFromWindow(IntPtr hwnd,uint flags);
    [DllImport("user32.dll",CharSet=CharSet.Unicode)] [return:MarshalAs(UnmanagedType.Bool)]static extern bool GetMonitorInfo(IntPtr monitor,ref MonitorInfo info);
}
