// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Buffers.Binary;

namespace Wds.Roots.Api.Surface;

// Acoustic presentation only; not a person's gender identity.
public enum VoicePresentation : byte { Unknown=0, Female=1, Male=2, Unavailable=3 }
public readonly record struct VoiceReading(VoicePresentation Presentation,float Score);

public static class SurfaceVoiceReadingWire
{
    public const int MinBytes=24000, MaxBytes=32000; // 0.75–1s, 16kHz mono PCM16 LE
    private const int Header=16;
    private static void HeaderTo(Span<byte> b,byte kind,ulong id){
        if(id==0)throw new InvalidDataException("Neural reading ID.");
        "RNV1"u8.CopyTo(b);b[4]=kind;
        BinaryPrimitives.WriteUInt64LittleEndian(b[8..],id);
    }
    private static ulong HeaderFrom(ReadOnlySpan<byte> b,byte kind){
        if(b.Length<Header||!b[..4].SequenceEqual("RNV1"u8)||b[4]!=kind||
            b[5]!=0||b[6]!=0||b[7]!=0)throw new InvalidDataException("Neural reading frame.");
        ulong id=BinaryPrimitives.ReadUInt64LittleEndian(b[8..]);
        if(id==0)throw new InvalidDataException("Neural reading ID.");
        return id;
    }
    private static void CheckPcm(int length){
        if(length<MinBytes||length>MaxBytes||length%2!=0)
            throw new InvalidDataException("Expected 0.75–1s of mono 16kHz PCM16.");
    }
    public static byte[] Request(ulong id,ReadOnlySpan<byte> pcm){
        CheckPcm(pcm.Length);var b=new byte[Header+pcm.Length];
        HeaderTo(b,1,id);pcm.CopyTo(b.AsSpan(Header));return b;
    }
    public static (ulong Id,byte[] Pcm) ReadRequest(ReadOnlySpan<byte> b){
        ulong id=HeaderFrom(b,1);CheckPcm(b.Length-Header);return(id,b[Header..].ToArray());
    }
    private static void CheckReading(VoiceReading v){
        if((byte)v.Presentation>3||!float.IsFinite(v.Score)||v.Score<0||v.Score>1||
           ((v.Presentation is VoicePresentation.Female or VoicePresentation.Male)&&v.Score<.5f))
            throw new InvalidDataException("Neural reading result.");
    }
    public static byte[] Reply(ulong id,VoiceReading v){
        CheckReading(v);var b=new byte[24];HeaderTo(b,2,id);b[16]=(byte)v.Presentation;
        BinaryPrimitives.WriteInt32LittleEndian(b.AsSpan(20),BitConverter.SingleToInt32Bits(v.Score));return b;
    }
    public static (ulong Id,VoiceReading Reading) ReadReply(ReadOnlySpan<byte> b){
        ulong id=HeaderFrom(b,2);
        if(b.Length!=24||b[17]!=0||b[18]!=0||b[19]!=0)throw new InvalidDataException("Neural reading reply.");
        var v=new VoiceReading((VoicePresentation)b[16],BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(b[20..])));
        CheckReading(v);return(id,v);
    }
}
