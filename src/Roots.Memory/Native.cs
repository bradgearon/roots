using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

namespace Roots.Memory;

internal sealed class RamBlock : SafeHandleZeroOrMinusOneIsInvalid
{
    internal unsafe RamBlock(int length) : base(true)
    {
        SetHandle((nint)NativeMemory.AllocZeroed((nuint)length));
        if (IsInvalid) throw new OutOfMemoryException();
    }
    internal unsafe Span<byte> Span(int length) => new((void*)handle, length);
    protected override unsafe bool ReleaseHandle() { NativeMemory.Free((void*)handle); return true; }
}

internal sealed class GpuDevice : SafeHandleZeroOrMinusOneIsInvalid
{
    private GpuDevice(nint value) : base(true) => SetHandle(value);
    private const string Lib = "roots_memory_native";
    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)] private static extern int rm_open(uint index, ulong budget, ulong slab, out nint result);
    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)] private static extern void rm_close(nint device);
    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)] private static extern nint rm_error();
    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)] private static extern int rm_available(GpuDevice device, out ulong bytes);
    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)] private static extern int rm_alloc(GpuDevice device, ulong length, out ulong id);
    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)] private static extern unsafe int rm_write(GpuDevice device, ulong id, ulong offset, byte* ptr, nuint length);
    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)] private static extern unsafe int rm_read(GpuDevice device, ulong id, ulong offset, byte* ptr, nuint length);
    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)] private static extern int rm_free(GpuDevice device, ulong id);
    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)] private static extern int rm_trim(GpuDevice device);
    private static void Check(int result)
    {
        if (result != 0) throw new InvalidOperationException(Marshal.PtrToStringUTF8(rm_error()) ?? "Native memory error");
    }
    internal static GpuDevice Open(uint index, long budget, int slab)
    { Check(rm_open(index, (ulong)budget, (ulong)slab, out var p)); return new(p); }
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
