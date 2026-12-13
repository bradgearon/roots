using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;
namespace Roots.Memory.SqlServer;

internal sealed class GpuIndex : SafeHandleZeroOrMinusOneIsInvalid
{
    private GpuIndex(nint value):base(true)=>SetHandle(value);
    const string Lib="roots_sql_index";
    [DllImport(Lib,CallingConvention=CallingConvention.Cdecl)] static extern int rsi_open(int device,ulong budget,uint maxRows,out nint value);
    [DllImport(Lib,CallingConvention=CallingConvention.Cdecl)] static extern void rsi_close(nint value);
    [DllImport(Lib,CallingConvention=CallingConvention.Cdecl)] static extern nint rsi_error();
    [DllImport(Lib,CallingConvention=CallingConvention.Cdecl)] static extern unsafe int rsi_add(GpuIndex value,long* a,long* b,uint n,out uint id);
    [DllImport(Lib,CallingConvention=CallingConvention.Cdecl)] static extern unsafe int rsi_scan(GpuIndex value,uint id,long al,long ah,long bl,long bh,uint* bits,uint words,out ulong count);
    static void Check(int code){if(code!=0)throw new InvalidOperationException(Marshal.PtrToStringUTF8(rsi_error())??"Native SQL index error");}
    internal static GpuIndex Open(int device,long budget,int rows)
    {Check(rsi_open(device,(ulong)budget,(uint)rows,out var p));return new(p);}
    internal unsafe uint Add(ReadOnlySpan<long> a,ReadOnlySpan<long> b)
    {if(a.Length!=b.Length)throw new ArgumentException("Column length");fixed(long* x=a,y=b){Check(rsi_add(this,x,y,(uint)a.Length,out var id));return id;}}
    internal unsafe long Scan(uint id,IndexRange r,Span<uint> bits)
    {fixed(uint* p=bits){Check(rsi_scan(this,id,r.FirstMin,r.FirstMax,r.SecondMin,r.SecondMax,p,(uint)bits.Length,out var n));return checked((long)n);}}
    protected override bool ReleaseHandle(){rsi_close(handle);return true;}
}
