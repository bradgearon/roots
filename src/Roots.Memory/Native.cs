using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

namespace Roots.Memory;

internal sealed class GpuDevice : SafeHandleZeroOrMinusOneIsInvalid
{
    private GpuDevice(nint value,bool readback) : base(true) {SetHandle(value);UsesGpuReadback=readback;}
    internal bool UsesGpuReadback {get;}
    private const string Lib = "roots_memory_native";
    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)] private static extern int rm_open_v2(uint index, ulong budget, ulong slab,uint chunk,uint depth,out nint result,out int readback);
    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)] private static extern void rm_close(nint device);
    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)] private static extern nint rm_error();
    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)] private static extern int rm_available(GpuDevice device, out ulong bytes);
    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)] private static extern int rm_alloc(GpuDevice device, ulong length, out ulong id);
    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)] private static extern unsafe int rm_write(GpuDevice device, ulong id, ulong offset, byte* ptr, nuint length);
    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)] private static extern unsafe int rm_read(GpuDevice device, ulong id, ulong offset, byte* ptr, nuint length);
    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)] private static extern int rm_free(GpuDevice device, ulong id);
    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)] private static extern int rm_trim(GpuDevice device);
    [StructLayout(LayoutKind.Sequential)]
    internal struct FileMetrics
    {
        internal ulong Length,Unbuffered,Buffered,GpuBytes,Submissions,StagingBytes,Mode;
        internal double AllocationMs,IngressMs;
    }
    [DllImport(Lib,CallingConvention=CallingConvention.Cdecl,CharSet=CharSet.Unicode,ExactSpelling=true)]
    private static extern int rm_load_file(GpuDevice device,string path,ulong expected,uint chunk,uint depth,out ulong id,out FileMetrics metrics);
    [DllImport(Lib,CallingConvention=CallingConvention.Cdecl)]
    private static extern int rm_trim_ingress(GpuDevice device);
    internal ulong LoadFile(string path,int length,int chunk,int depth,out FileMetrics metrics)
    {Check(rm_load_file(this,path,(ulong)length,(uint)chunk,(uint)depth,out var id,out metrics));return id;}
    internal void TrimIngress()=>Check(rm_trim_ingress(this));
    private static void Check(int result)
    {
        if (result != 0) throw new InvalidOperationException(Marshal.PtrToStringUTF8(rm_error()) ?? "Native memory error");
    }
    internal static GpuDevice Open(uint index,long budget,int slab,int chunk,int depth)
    {Check(rm_open_v2(index,(ulong)budget,(ulong)slab,(uint)chunk,(uint)depth,out var p,out var readback));return new(p,readback!=0);}
    internal ulong Available { get { Check(rm_available(this, out var bytes)); return bytes; } }
    internal ulong Allocate(int length) { Check(rm_alloc(this, (ulong)length, out var id)); return id; }
    internal unsafe void Write(ulong id, int offset, ReadOnlySpan<byte> bytes)
    { if (bytes.IsEmpty) return; fixed(byte* p = bytes) Check(rm_write(this,id,(ulong)offset,p,(nuint)bytes.Length)); }
    internal unsafe void Read(ulong id, int offset, Span<byte> bytes)
    { if (bytes.IsEmpty) return; fixed(byte* p = bytes) Check(rm_read(this,id,(ulong)offset,p,(nuint)bytes.Length)); }
    internal void Free(ulong id) => Check(rm_free(this,id));
    internal void Trim() => Check(rm_trim(this));
    protected override bool ReleaseHandle() { rm_close(handle); return true; }
}
