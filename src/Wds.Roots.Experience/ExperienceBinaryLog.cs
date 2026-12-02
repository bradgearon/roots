// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Buffers.Binary;
using System.Security.Cryptography;
using Wds.Roots.Api.Binary;
using Wds.Roots.Api.Surface;

// Optional private sidecar. SQLite remains the authoritative Experience
// record. Only the capture lease owner opens this file for writing. Callers
// must fence every append with the existing ExperienceCaptureControl gate.
internal sealed class ExperienceBinaryLog:IDisposable
{
    internal const ushort Type=0x0508;
    internal const int Prefix=96,MaxBytes=64*1024*1024;
    readonly FileStream stream;
    readonly Dictionary<(Guid Run,long Sequence),long> offsets=new();
    public int Count=>offsets.Count;
    public ExperienceBinaryLog(string path)
    {
        stream=new FileStream(path,FileMode.OpenOrCreate,FileAccess.ReadWrite,FileShare.Read);
        try{
            if(!OperatingSystem.IsWindows())File.SetUnixFileMode(path,UnixFileMode.UserRead|UnixFileMode.UserWrite);
            if(stream.Length>MaxBytes)throw new InvalidDataException("Binary capture quota.");
            while(stream.Position<stream.Length){
                long start=stream.Position;
                byte[] frame;
                try{frame=ReadFrame(stream);}
                catch(EndOfStreamException){stream.SetLength(start);stream.Flush(true);break;}
                var record=Open(frame);
                if(!offsets.TryAdd((record.Run,record.Sequence),start))throw new InvalidDataException("Duplicate binary observation.");
            }
            stream.Position=stream.Length;
        }catch{stream.Dispose();throw;}
    }
    internal sealed record Retained(Guid Device,Guid Run,Guid Epoch,long Sequence,ReadOnlyMemory<byte> NativeFrame);
    internal static Retained Open(ReadOnlyMemory<byte> frame)
    {
        var b=RootsBinaryFrame.Read(frame.Span,Type).Core;
        if(b.Length<Prefix||b.Length>Prefix+SurfaceNativePipe.MaxFrame||b.Slice(92,4).IndexOfAnyExcept((byte)0)>=0)
            throw new InvalidDataException("Retained observation header.");
        Guid device=new(b[..16],true),run=new(b.Slice(16,16),true),epoch=new(b.Slice(32,16),true);
        long seq=BinaryPrimitives.ReadInt64LittleEndian(b[48..]);
        uint n=BinaryPrimitives.ReadUInt32LittleEndian(b[56..]);
        if(device==Guid.Empty||run==Guid.Empty||seq<=0||b.Length!=Prefix+(long)n||
            !CryptographicOperations.FixedTimeEquals(b.Slice(60,32),SHA256.HashData(b[Prefix..])))
            throw new InvalidDataException("Retained observation identity or digest.");
        if(SurfaceNativePipe.ReadObservation(b[Prefix..]).Kind is not(1 or 2))
            throw new InvalidDataException("Only admitted UIA/OCR observations may be retained.");
        return new(device,run,epoch,seq,frame.Slice(20+Prefix,(int)n));
    }
    internal bool Append(Guid device,Guid run,Guid epoch,long sequence,ReadOnlySpan<byte> native)
    {
        if(device==Guid.Empty||run==Guid.Empty||sequence<=0||native.Length>SurfaceNativePipe.MaxFrame||
            SurfaceNativePipe.Type(native)!=SurfaceNativePipe.Observation||native.Length<20+SurfaceNativePipe.ObservationPrefix||native[20] is not(1 or 2))
            throw new InvalidDataException("Invalid private binary capture.");
        if(offsets.ContainsKey((run,sequence)))return false;
        var frame=RootsBinaryFrame.Allocate(Type,Prefix+native.Length);
        if(stream.Length+frame.Length>MaxBytes)return false;
        var b=frame.AsSpan(20);device.TryWriteBytes(b,true,out _);run.TryWriteBytes(b[16..],true,out _);
        epoch.TryWriteBytes(b[32..],true,out _);BinaryPrimitives.WriteInt64LittleEndian(b[48..],sequence);
        BinaryPrimitives.WriteUInt32LittleEndian(b[56..],(uint)native.Length);SHA256.HashData(native,b.Slice(60,32));
        native.CopyTo(b[Prefix..]);
        long start=stream.Length;stream.Position=start;
        stream.Write(frame);stream.Flush(true);offsets.Add((run,sequence),start);return true;
    }
    internal Retained? Get(Guid run,long sequence)
    {
        if(!offsets.TryGetValue((run,sequence),out long offset))return null;
        stream.Position=offset;
        try{return Open(ReadFrame(stream));}finally{stream.Position=stream.Length;}
    }
    static byte[] ReadFrame(Stream stream)
    {
        byte[] header=new byte[20];stream.ReadExactly(header);
        if(!header.AsSpan(0,4).SequenceEqual("RBIN"u8))throw new InvalidDataException("Binary capture magic.");
        uint n=BinaryPrimitives.ReadUInt32LittleEndian(header.AsSpan(12));
        if(n<Prefix||n>Prefix+SurfaceNativePipe.MaxFrame)throw new InvalidDataException("Binary capture length.");
        var frame=new byte[20+(int)n];header.CopyTo(frame,0);stream.ReadExactly(frame.AsSpan(20));return frame;
    }
    public void Dispose()=>stream.Dispose();
}


// Default retention follows the existing Experience policy. No file is
// opened until the first admitted observation; opting out leaves existing
// history untouched. Quota/write failures never stop the primary Tree.
internal sealed class LazyExperienceBinaryLog(string path,bool enabled):IDisposable
{
    ExperienceBinaryLog? log;
    bool stopped=!enabled;
    internal bool Append(Guid device,Guid run,Guid epoch,long sequence,ReadOnlySpan<byte> frame)
    {
        if(stopped)return false;
        try{
            log??=new ExperienceBinaryLog(path);
            if(log.Append(device,run,epoch,sequence,frame))return true;
        }catch(Exception e) when(e is IOException or UnauthorizedAccessException or InvalidDataException){}
        stopped=true;Console.Error.WriteLine("Binary observation retention stopped (quota or write failure); Tree remains authoritative.");
        return false;
    }
    public void Dispose()=>log?.Dispose();
}
