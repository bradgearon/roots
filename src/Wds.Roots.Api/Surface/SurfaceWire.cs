// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Buffers;
using System.Buffers.Binary;
using System.IO.Compression;
using System.Net.WebSockets;
using System.Text;

namespace Wds.Roots.Api.Surface;

// Independent local binary lanes; no payload encryption or connection-wide
// compression context. Text is compressed only when the result is smaller.
public sealed record SurfaceTextPacket(byte Kind, ulong Element, int X, int Y, int Width,
    int Height, ushort Font16, uint Foreground, uint Background, string Language, string Text);

public sealed record SurfaceAudioPacket(byte Kind, ulong Epoch, ulong Element, uint Ordinal,
    uint Frames, ushort Head, ushort Tail, byte[] Pcm);

public readonly record struct SurfaceAudioHeader(byte Kind,ulong Epoch,ulong Element,uint Ordinal,uint Frames,ushort Head,ushort Tail);

public static class SurfaceWire
{
    public const byte Observe=1, Translated=2, Original=3, Retry=4;
    public const byte Pcm=1, Silence=2, End=3, Reset=4, OriginalPcm=5, BackgroundPcm=6;
    public const int AudioRate=48000, AudioChannels=2, MaxAudioFrames=4800;
    public const int MaxText=8192, MaxMessage=65536;
    private const int TextHeader=44, AudioHeader=36;
    private static readonly UTF8Encoding Utf8=new(false,true);
    public static bool LanguageValid(string s) => s.Length is 2 or 3 && s.All(c=>c is >= 'a' and <= 'z');
    public static byte[] EncodeText(SurfaceTextPacket p)
    {
        ValidateText(p);
        var text=Utf8.GetBytes(p.Text);
        byte[] payload=text; bool compressed=false;
        if(text.Length>=128){
            var candidate=new byte[BrotliEncoder.GetMaxCompressedLength(text.Length)];
            if(BrotliEncoder.TryCompress(text,candidate,out int n,quality:3,window:18)&&n+4<text.Length){
                payload=candidate[..n]; compressed=true;
            }
        }
        var b=new byte[TextHeader+p.Language.Length+payload.Length];
        "RST1"u8.CopyTo(b);b[4]=p.Kind;b[5]=(byte)(compressed?1:0);b[6]=(byte)p.Language.Length;
        BinaryPrimitives.WriteUInt64LittleEndian(b.AsSpan(8),p.Element);
        BinaryPrimitives.WriteInt32LittleEndian(b.AsSpan(16),p.X);
        BinaryPrimitives.WriteInt32LittleEndian(b.AsSpan(20),p.Y);
        BinaryPrimitives.WriteInt32LittleEndian(b.AsSpan(24),p.Width);
        BinaryPrimitives.WriteInt32LittleEndian(b.AsSpan(28),p.Height);
        BinaryPrimitives.WriteUInt16LittleEndian(b.AsSpan(32),p.Font16);
        BinaryPrimitives.WriteUInt32LittleEndian(b.AsSpan(34),p.Foreground);
        BinaryPrimitives.WriteUInt32LittleEndian(b.AsSpan(38),p.Background);
        BinaryPrimitives.WriteUInt16LittleEndian(b.AsSpan(42),(ushort)text.Length);
        Encoding.ASCII.GetBytes(p.Language).CopyTo(b,TextHeader);
        payload.CopyTo(b,TextHeader+p.Language.Length);return b;
    }
    public static SurfaceTextPacket DecodeText(ReadOnlySpan<byte> b)
    {
        if(b.Length<TextHeader||b.Length>TextHeader+3+MaxText||!b[..4].SequenceEqual("RST1"u8)||
            b[5]>1||b[6] is <2 or >3||b[7]!=0||b.Length<TextHeader+b[6])
            throw new InvalidDataException("Invalid text header.");
        int size=BinaryPrimitives.ReadUInt16LittleEndian(b[42..]);
        if(size>MaxText)throw new InvalidDataException("Text limit.");
        var data=b[(TextHeader+b[6])..];ReadOnlySpan<byte> decoded=data;
        if(b[5]==0){if(data.Length!=size)throw new InvalidDataException("Text length.");}
        else{
            byte[] uncompressed=new byte[size];
            using var decoder=new BrotliDecoder();
            if(decoder.Decompress(data,uncompressed,out int consumed,out int written)!=System.Buffers.OperationStatus.Done||
               consumed!=data.Length||written!=size)throw new InvalidDataException("Invalid compressed text.");
            decoded=uncompressed;
        }
        string language=Encoding.ASCII.GetString(b.Slice(TextHeader,b[6]));
        var p=new SurfaceTextPacket(b[4],BinaryPrimitives.ReadUInt64LittleEndian(b[8..]),
            BinaryPrimitives.ReadInt32LittleEndian(b[16..]),BinaryPrimitives.ReadInt32LittleEndian(b[20..]),
            BinaryPrimitives.ReadInt32LittleEndian(b[24..]),BinaryPrimitives.ReadInt32LittleEndian(b[28..]),
            BinaryPrimitives.ReadUInt16LittleEndian(b[32..]),BinaryPrimitives.ReadUInt32LittleEndian(b[34..]),
            BinaryPrimitives.ReadUInt32LittleEndian(b[38..]),language,Utf8.GetString(decoded));
        ValidateText(p);return p;
    }
    public static void CheckText(SurfaceTextPacket p)=>ValidateText(p);
    private static void ValidateText(SurfaceTextPacket p)
    {
        if(p.Kind is not (Observe or Translated or Original or Retry)||p.Element==0||
           p.X is <-32768 or >32768||p.Y is <-32768 or >32768||
           p.Width is <1 or >8192||p.Height is <1 or >8192||p.Font16 is <64 or >4096||
           !LanguageValid(p.Language)||p.Text.Contains('\0')||Utf8.GetByteCount(p.Text)>MaxText||
           (p.Kind is Original or Retry?p.Text.Length!=0:string.IsNullOrWhiteSpace(p.Text)))
            throw new InvalidDataException("Invalid text element.");
    }
    // Audio is always signed little-endian PCM16, 48 kHz stereo. Silence
    // carries a frame count, not thousands of zeros. Head/tail count silent
    // stereo frames appended at the boundaries of a translated speech element.
    public static byte[] EncodeAudio(SurfaceAudioPacket p)
    {
        ValidateAudio(p);
        var b=new byte[AudioHeader+p.Pcm.Length];"RSA1"u8.CopyTo(b);b[4]=p.Kind;
        BinaryPrimitives.WriteUInt64LittleEndian(b.AsSpan(8),p.Epoch);
        BinaryPrimitives.WriteUInt64LittleEndian(b.AsSpan(16),p.Element);
        BinaryPrimitives.WriteUInt32LittleEndian(b.AsSpan(24),p.Ordinal);
        BinaryPrimitives.WriteUInt32LittleEndian(b.AsSpan(28),p.Frames);
        BinaryPrimitives.WriteUInt16LittleEndian(b.AsSpan(32),p.Head);
        BinaryPrimitives.WriteUInt16LittleEndian(b.AsSpan(34),p.Tail);
        p.Pcm.CopyTo(b,AudioHeader);return b;
    }
    public static SurfaceAudioHeader ReadAudioHeader(ReadOnlySpan<byte> b)
    {
        if(b.Length<AudioHeader||b.Length>AudioHeader+MaxAudioFrames*4||
            !b[..4].SequenceEqual("RSA1"u8)||b[5]!=0||b[6]!=0||b[7]!=0)
            throw new InvalidDataException("Invalid audio header.");
        var h=new SurfaceAudioHeader(b[4],BinaryPrimitives.ReadUInt64LittleEndian(b[8..]),
            BinaryPrimitives.ReadUInt64LittleEndian(b[16..]),BinaryPrimitives.ReadUInt32LittleEndian(b[24..]),
            BinaryPrimitives.ReadUInt32LittleEndian(b[28..]),BinaryPrimitives.ReadUInt16LittleEndian(b[32..]),
            BinaryPrimitives.ReadUInt16LittleEndian(b[34..]));
        ValidateAudio(h,b.Length-AudioHeader);return h;
    }
    public static SurfaceAudioPacket DecodeAudio(ReadOnlySpan<byte> b)
    {
        var h=ReadAudioHeader(b);
        return new(h.Kind,h.Epoch,h.Element,h.Ordinal,h.Frames,h.Head,h.Tail,b[AudioHeader..].ToArray());
    }
    private static void ValidateAudio(SurfaceAudioPacket p)=>
        ValidateAudio(new(p.Kind,p.Epoch,p.Element,p.Ordinal,p.Frames,p.Head,p.Tail),p.Pcm.Length);
    private static void ValidateAudio(SurfaceAudioHeader p,int payloadLength)
    {
        if(p.Epoch==0||p.Kind is <Pcm or >BackgroundPcm||p.Frames>MaxAudioFrames||
            p.Head>MaxAudioFrames||p.Tail>MaxAudioFrames)
            throw new InvalidDataException("Invalid audio timing.");
        bool raw=p.Kind is Pcm or OriginalPcm or BackgroundPcm;
        if(payloadLength!=(raw?(int)p.Frames*4:0)||
            ((raw||p.Kind==Silence)!=(p.Frames>0))||
            (p.Kind!=Pcm&&(p.Head!=0||p.Tail!=0))||
            (p.Kind is Pcm or Silence or End && p.Element==0)||
            (p.Kind==Reset&&(p.Element!=0||p.Ordinal!=0))||
            (p.Kind is OriginalPcm or BackgroundPcm && p.Element!=0))
            throw new InvalidDataException("Invalid audio payload.");
    }
    // One borrowed, bounded pooled message. No packet data survives disposal.
    // A caller retaining a decoded string/PCM must own that value separately.
    public static async Task<SurfaceMessage?> ReceiveOwnedAsync(WebSocket socket,CancellationToken ct)
    {
        byte[]? bytes=ArrayPool<byte>.Shared.Rent(8192);
        int used=0;
        try
        {
            while(true)
            {
                if(used==MaxMessage)throw new InvalidDataException("Binary message exceeds size limit.");
                if(used==bytes.Length)
                {
                    byte[] larger=ArrayPool<byte>.Shared.Rent(Math.Min(MaxMessage,checked(bytes.Length*2)));
                    bytes.AsSpan(0,used).CopyTo(larger);
                    ArrayPool<byte>.Shared.Return(bytes,clearArray:true);
                    bytes=larger;
                }
                int available=Math.Min(bytes.Length-used,MaxMessage-used);
                var r=await socket.ReceiveAsync(bytes.AsMemory(used,available),ct);
                if(r.MessageType==WebSocketMessageType.Close)return null;
                if(r.MessageType!=WebSocketMessageType.Binary||r.Count>available)
                    throw new InvalidDataException("Binary message required or size exceeded.");
                used+=r.Count;
                if(r.EndOfMessage)
                {
                    var message=new SurfaceMessage(bytes,used);
                    bytes=null;return message;
                }
            }
        }
        finally{if(bytes!=null)ArrayPool<byte>.Shared.Return(bytes,clearArray:true);}
    }
    public static async Task<byte[]?> ReceiveAsync(WebSocket socket,CancellationToken ct)
    {
        using var message=await ReceiveOwnedAsync(socket,ct);
        return message?.Memory.ToArray();
    }
    public static ValueTask SendAsync(WebSocket socket,ReadOnlyMemory<byte> bytes,CancellationToken ct)=>
        socket.SendAsync(bytes,WebSocketMessageType.Binary,true,ct);
}
public sealed class SurfaceMessage:IDisposable
{
    byte[]? bytes;
    readonly int length;
    internal SurfaceMessage(byte[] bytes,int length){this.bytes=bytes;this.length=length;}
    public ReadOnlyMemory<byte> Memory=>
        (bytes??throw new ObjectDisposedException(nameof(SurfaceMessage))).AsMemory(0,length);
    public void Dispose()
    {
        var owned=Interlocked.Exchange(ref bytes,null);
        if(owned!=null)ArrayPool<byte>.Shared.Return(owned,clearArray:true);
    }
}
