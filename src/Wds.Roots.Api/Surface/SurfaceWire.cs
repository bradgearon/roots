// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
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
        var data=b[(TextHeader+b[6])..];byte[] decoded=new byte[size];
        if(b[5]==0){if(data.Length!=size)throw new InvalidDataException("Text length.");data.CopyTo(decoded);}
        else{
            using var decoder=new BrotliDecoder();
            if(decoder.Decompress(data,decoded,out int consumed,out int written)!=System.Buffers.OperationStatus.Done||
               consumed!=data.Length||written!=size)throw new InvalidDataException("Invalid compressed text.");
        }
        string language=Encoding.ASCII.GetString(b.Slice(TextHeader,b[6]));
        var p=new SurfaceTextPacket(b[4],BinaryPrimitives.ReadUInt64LittleEndian(b[8..]),
            BinaryPrimitives.ReadInt32LittleEndian(b[16..]),BinaryPrimitives.ReadInt32LittleEndian(b[20..]),
            BinaryPrimitives.ReadInt32LittleEndian(b[24..]),BinaryPrimitives.ReadInt32LittleEndian(b[28..]),
            BinaryPrimitives.ReadUInt16LittleEndian(b[32..]),BinaryPrimitives.ReadUInt32LittleEndian(b[34..]),
            BinaryPrimitives.ReadUInt32LittleEndian(b[38..]),language,Utf8.GetString(decoded));
        ValidateText(p);return p;
    }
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
    public static SurfaceAudioPacket DecodeAudio(ReadOnlySpan<byte> b)
    {
        if(b.Length<AudioHeader||b.Length>AudioHeader+MaxAudioFrames*4||
            !b[..4].SequenceEqual("RSA1"u8)||b[5]!=0||b[6]!=0||b[7]!=0)
            throw new InvalidDataException("Invalid audio header.");
        var p=new SurfaceAudioPacket(b[4],BinaryPrimitives.ReadUInt64LittleEndian(b[8..]),
            BinaryPrimitives.ReadUInt64LittleEndian(b[16..]),BinaryPrimitives.ReadUInt32LittleEndian(b[24..]),
            BinaryPrimitives.ReadUInt32LittleEndian(b[28..]),BinaryPrimitives.ReadUInt16LittleEndian(b[32..]),
            BinaryPrimitives.ReadUInt16LittleEndian(b[34..]),b[AudioHeader..].ToArray());
        ValidateAudio(p);return p;
    }
    private static void ValidateAudio(SurfaceAudioPacket p)
    {
        if(p.Epoch==0||p.Kind is <Pcm or >BackgroundPcm||p.Frames>MaxAudioFrames||
            p.Head>MaxAudioFrames||p.Tail>MaxAudioFrames)
            throw new InvalidDataException("Invalid audio timing.");
        bool raw=p.Kind is Pcm or OriginalPcm or BackgroundPcm;
        if(p.Pcm.Length!=(raw?(int)p.Frames*4:0)||
            ((raw||p.Kind==Silence)!=(p.Frames>0))||
            (p.Kind!=Pcm&&(p.Head!=0||p.Tail!=0))||
            (p.Kind is Pcm or Silence or End && p.Element==0)||
            (p.Kind==Reset&&(p.Element!=0||p.Ordinal!=0))||
            (p.Kind is OriginalPcm or BackgroundPcm && p.Element!=0))
            throw new InvalidDataException("Invalid audio payload.");
    }
    public static async Task<byte[]?> ReceiveAsync(WebSocket socket,CancellationToken ct)
    {
        using var buffer=new MemoryStream();
        byte[] chunk=new byte[8192];
        while(true){
            var r=await socket.ReceiveAsync(chunk.AsMemory(),ct);
            if(r.MessageType==WebSocketMessageType.Close)return null;
            if(r.MessageType!=WebSocketMessageType.Binary||buffer.Length+r.Count>MaxMessage)
                throw new InvalidDataException("Binary message required or size exceeded.");
            buffer.Write(chunk,0,r.Count);
            if(r.EndOfMessage)return buffer.ToArray();
        }
    }
    public static ValueTask SendAsync(WebSocket socket,byte[] bytes,CancellationToken ct)=>
        socket.SendAsync(bytes.AsMemory(),WebSocketMessageType.Binary,true,ct);
}
