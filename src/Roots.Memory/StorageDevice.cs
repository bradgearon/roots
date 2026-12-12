using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

namespace Roots.Memory;

internal sealed class StorageDevice : SafeHandleZeroOrMinusOneIsInvalid
{
    private StorageDevice(nint value):base(true)=>SetHandle(value);
    private const string Lib="roots_memory_storage";
    [DllImport(Lib,CallingConvention=CallingConvention.Cdecl,CharSet=CharSet.Unicode,ExactSpelling=true)] private static extern int rs_open(string directory,ulong budget,out nint result);
    [DllImport(Lib,CallingConvention=CallingConvention.Cdecl)] private static extern void rs_close(nint device);
    [DllImport(Lib,CallingConvention=CallingConvention.Cdecl)] private static extern nint rs_error();
    [DllImport(Lib,CallingConvention=CallingConvention.Cdecl)] private static extern int rs_alloc(StorageDevice device,ulong length,out ulong id);
    [DllImport(Lib,CallingConvention=CallingConvention.Cdecl)] private static extern unsafe int rs_write(StorageDevice device,ulong id,ulong offset,byte* ptr,nuint length);
    [DllImport(Lib,CallingConvention=CallingConvention.Cdecl)] private static extern unsafe int rs_read(StorageDevice device,ulong id,ulong offset,byte* ptr,nuint length);
    [DllImport(Lib,CallingConvention=CallingConvention.Cdecl)] private static extern int rs_free(StorageDevice device,ulong id);
    private static void Check(int result)
    {if(result!=0)throw new IOException(Marshal.PtrToStringUTF8(rs_error())??"Native storage error");}
    internal static StorageDevice Open(string directory,long budget)
    {
        if(!OperatingSystem.IsWindows())throw new PlatformNotSupportedException("Memory-mesh mapped file provider requires Windows");
        Check(rs_open(directory,(ulong)budget,out var p));return new(p);
    }
    internal ulong Allocate(int length){Check(rs_alloc(this,(ulong)length,out var id));return id;}
    internal unsafe void Write(ulong id,int offset,ReadOnlySpan<byte> bytes)
    {if(bytes.IsEmpty)return;fixed(byte* p=bytes)Check(rs_write(this,id,(ulong)offset,p,(nuint)bytes.Length));}
    internal unsafe void Read(ulong id,int offset,Span<byte> bytes)
    {if(bytes.IsEmpty)return;fixed(byte* p=bytes)Check(rs_read(this,id,(ulong)offset,p,(nuint)bytes.Length));}
    internal void Free(ulong id)=>Check(rs_free(this,id));
    protected override bool ReleaseHandle(){rs_close(handle);return true;}
}
