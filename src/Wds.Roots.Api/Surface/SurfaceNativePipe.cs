// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Buffers.Binary;
using System.Text;
using Wds.Roots.Api.Binary;

namespace Wds.Roots.Api.Surface;

// Local child-process protocol, using the common RBIN header. No object
// serialization, hex text, network grants, or native compiler struct casts.
public sealed record NativeSurfaceObservation(byte Kind,ulong Session,uint Pid,ulong Created,ulong Window,
    long StartUtc,long EndUtc,long StartMono,long EndMono,string Process,int[] Bounds,string Text);
public sealed record NativeSceneSource(uint Pid,ulong Created,ulong Window);
public static class SurfaceNativePipe
{
    public const ushort Observation=0x0502, SceneBegin=0x0503, SceneItem=0x0504, SceneEnd=0x0505,
        ExperienceEpoch=0x0506, ContentBatch=0x0507;
    public const int MaxFrame=262144, ObservationPrefix=84, ItemPrefix=36;
    static readonly UTF8Encoding Utf8=new(false,true);
    public static ushort Type(ReadOnlySpan<byte> frame)
    {
        if(frame.Length<20||frame.Length>MaxFrame)throw new InvalidDataException("Native pipe frame bounds.");
        ushort type=BinaryPrimitives.ReadUInt16LittleEndian(frame[6..]);
        var view=RootsBinaryFrame.Read(frame,type);
        if(!view.Extensions.IsEmpty)throw new InvalidDataException("Native pipe extensions not negotiated.");
        return type;
    }
    public static async Task<byte[]?> ReadAsync(Stream stream,CancellationToken ct)
    {
        byte[] header=new byte[20];
        if(await stream.ReadAsync(header.AsMemory(0,1),ct)==0)return null;
        await stream.ReadExactlyAsync(header.AsMemory(1),ct);
        if(!header.AsSpan(0,4).SequenceEqual("RBIN"u8)||BinaryPrimitives.ReadUInt16LittleEndian(header.AsSpan(4))!=1)
            throw new InvalidDataException("Native pipe version mismatch; rebuild the native Surface agent.");
        uint n=BinaryPrimitives.ReadUInt32LittleEndian(header.AsSpan(12));
        if(n>MaxFrame-20)throw new InvalidDataException("Oversized native pipe frame.");
        byte[] frame=new byte[20+(int)n];header.CopyTo(frame,0);
        await stream.ReadExactlyAsync(frame.AsMemory(20),ct);
        _=Type(frame);return frame;
    }
    static ReadOnlySpan<byte> Core(ReadOnlySpan<byte> frame,ushort type)
    {
        if(Type(frame)!=type)throw new InvalidDataException("Unexpected native pipe record.");
        return frame[20..];
    }
    static uint U32(ReadOnlySpan<byte> b,int o)=>BinaryPrimitives.ReadUInt32LittleEndian(b[o..]);
    static ulong U64(ReadOnlySpan<byte> b,int o)=>BinaryPrimitives.ReadUInt64LittleEndian(b[o..]);
    static int I32(ReadOnlySpan<byte> b,int o)=>BinaryPrimitives.ReadInt32LittleEndian(b[o..]);
    static long I64(ReadOnlySpan<byte> b,int o)=>BinaryPrimitives.ReadInt64LittleEndian(b[o..]);
    static ushort U16(ReadOnlySpan<byte> b,int o)=>BinaryPrimitives.ReadUInt16LittleEndian(b[o..]);
    public static NativeSurfaceObservation ReadObservation(ReadOnlySpan<byte> frame)
    {
        var b=Core(frame,Observation);
        if(b.Length<ObservationPrefix||b[0] is <1 or >4||b[1]!=0||U16(b,2)!=0)
            throw new InvalidDataException("Native observation header.");
        int p=U16(b,80),n=U16(b,82);
        if(p is <1 or >512||n is <1 or >8192||b.Length!=ObservationPrefix+p+n)
            throw new InvalidDataException("Native observation fields.");
        return new(b[0],U64(b,4),U32(b,12),U64(b,16),U64(b,24),I64(b,32),I64(b,40),
            I64(b,48),I64(b,56),Utf8.GetString(b.Slice(ObservationPrefix,p)),
            [I32(b,64),I32(b,68),I32(b,72),I32(b,76)],Utf8.GetString(b.Slice(ObservationPrefix+p,n)));
    }
    public static NativeSceneSource ReadSceneBegin(ReadOnlySpan<byte> frame)
    {
        var b=Core(frame,SceneBegin);
        if(b.Length!=20)throw new InvalidDataException("Scene source size.");
        var s=new NativeSceneSource(U32(b,0),U64(b,4),U64(b,12));
        if((s.Pid==0||s.Created==0||s.Window==0)&&(s.Pid!=0||s.Created!=0||s.Window!=0))
            throw new InvalidDataException("Scene source identity.");
        return s;
    }
    public static SurfaceTextPacket ReadSceneItem(ReadOnlySpan<byte> frame,string target)
    {
        var b=Core(frame,SceneItem);
        if(b.Length<ItemPrefix)throw new InvalidDataException("Native scene item header.");
        int n=U16(b,24);
        if(n is <1 or >SurfaceWire.MaxText||b.Length!=ItemPrefix+n)throw new InvalidDataException("Native scene item size.");
        var p=new SurfaceTextPacket(SurfaceWire.Observe,U64(b,0),I32(b,8),I32(b,12),I32(b,16),I32(b,20),
            U16(b,26),U32(b,28),U32(b,32),target,Utf8.GetString(b[ItemPrefix..]));
        SurfaceWire.CheckText(p);return p;
    }
    public static void CheckSceneEnd(ReadOnlySpan<byte> frame)
    {if(!Core(frame,SceneEnd).IsEmpty)throw new InvalidDataException("Scene end payload.");}
    public static string ReadEpoch(ReadOnlySpan<byte> frame)
    {
        var b=Core(frame,ExperienceEpoch);
        if(b.Length==1&&b[0]==0)return "-";
        if(b.Length!=17||b[0]!=1)throw new InvalidDataException("Native Experience epoch.");
        return new Guid(b[1..],true).ToString("N");
    }
    public static byte[] EncodeEpoch(string epoch)
    {
        if(epoch=="-")return RootsBinaryFrame.Allocate(ExperienceEpoch,1);
        if(!Guid.TryParseExact(epoch,"N",out var guid))throw new ArgumentException("Invalid capture epoch.");
        var frame=RootsBinaryFrame.Allocate(ExperienceEpoch,17);frame[20]=1;guid.TryWriteBytes(frame.AsSpan(21),true,out _);return frame;
    }
    // Return only complete content pairs, up to the frame budget. The
    // returned count is used to update the managed delivery/cache state.
    public static (byte[] Frame,int Count) EncodeContentBatch(IReadOnlyList<(string Source,string Replacement)> items)
    {
        if(items.Count<1)throw new ArgumentException("Empty content batch.");
        int size=4,count=0;var lengths=new List<(int A,int B)>();
        foreach(var item in items)
        {
            int a=Utf8.GetByteCount(item.Source),b=Utf8.GetByteCount(item.Replacement);
            if(a is <1 or >8192||b>8192||item.Source.Contains('\0')||item.Replacement.Contains('\0'))
                throw new InvalidDataException("Invalid native content.");
            if(count==256||20+size+4+a+b>MaxFrame)break;
            lengths.Add((a,b));size+=4+a+b;count++;
        }
        if(count==0)throw new InvalidDataException("Content exceeds native pipe budget.");
        var frame=RootsBinaryFrame.Allocate(ContentBatch,size);var c=frame.AsSpan(20);
        BinaryPrimitives.WriteUInt16LittleEndian(c,(ushort)count);int offset=4;
        for(int i=0;i<count;i++){
            var (a,b)=lengths[i];
            BinaryPrimitives.WriteUInt16LittleEndian(c[offset..],(ushort)a);
            BinaryPrimitives.WriteUInt16LittleEndian(c[(offset+2)..],(ushort)b);offset+=4;
            Utf8.GetBytes(items[i].Source.AsSpan(),c.Slice(offset,a));offset+=a;
            Utf8.GetBytes(items[i].Replacement.AsSpan(),c.Slice(offset,b));offset+=b;
        }
        return (frame,count);
    }
    public static IReadOnlyList<(string Source,string Replacement)> ReadContentBatch(ReadOnlySpan<byte> frame)
    {
        var c=Core(frame,ContentBatch);
        if(c.Length<4||U16(c,0) is <1 or >256||U16(c,2)!=0)throw new InvalidDataException("Content batch header.");
        int count=U16(c,0),offset=4;var result=new List<(string,string)>(count);
        for(int i=0;i<count;i++){
            if(c.Length-offset<4)throw new InvalidDataException("Content pair header.");
            int a=U16(c,offset),b=U16(c,offset+2);offset+=4;
            if(a is <1 or >8192||b>8192||a+b>c.Length-offset)throw new InvalidDataException("Content pair size.");
            string source=Utf8.GetString(c.Slice(offset,a)),replacement=Utf8.GetString(c.Slice(offset+a,b));offset+=a+b;
            if(source.Contains('\0')||replacement.Contains('\0'))throw new InvalidDataException("Invalid content pair.");
            result.Add((source,replacement));
        }
        if(offset!=c.Length)throw new InvalidDataException("Trailing content batch.");
        return result;
    }
}
