// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Buffers.Binary;
using System.Diagnostics;

namespace Wds.Roots.Api.Surface;

// Adapter for the native C++ audio.cpp/Inworld worker. One owned warm
// streaming model per capture epoch. The RVI1 PCM protocol is unchanged.
public sealed record SurfaceSeparatedPacket(SurfaceAudioPacket Background, byte[] VoiceMonoPcm);
public sealed class InworldStreamException(string message,Exception? inner=null):IOException(message,inner){}

public sealed class InworldStereoSeparator : IAsyncDisposable
{
    private const int MaxPending=SurfaceWire.AudioRate*2;
    private readonly Process process;
    private readonly Task stderrDrain;
    private readonly Stream input,output;
    private readonly ulong epoch;
    private readonly short[] pending=new short[MaxPending*2];
    private uint written,read;
    private bool failed;
    private int disposed;
    public uint LatencySamples {get;private set;}
    private InworldStereoSeparator(Process process,ulong epoch)
    {
        this.process=process;this.epoch=epoch;
        input=process.StandardInput.BaseStream;output=process.StandardOutput.BaseStream;
        stderrDrain=DrainAsync(process.StandardError);
    }
    private static async Task DrainAsync(StreamReader error){
        try{while(await error.ReadLineAsync()!=null){}}catch(IOException){}catch(ObjectDisposedException){}
    }
    public static async Task<InworldStereoSeparator> OpenAsync(string worker,string checkpoint,
        string device,ulong epoch,CancellationToken ct,Action<Process>? ownChild=null)
    {
        if(epoch==0||device is not ("cpu" or "cuda" or "vulkan")||
           new[]{worker,checkpoint}.Any(p=>!Path.IsPathFullyQualified(p)||!File.Exists(p))||
           !worker.EndsWith(".exe",StringComparison.OrdinalIgnoreCase)||
           !checkpoint.EndsWith(".gguf",StringComparison.OrdinalIgnoreCase))
            throw new ArgumentException("Existing native Inworld worker and realtime GGUF required.");
        var start=new ProcessStartInfo(worker){
            WorkingDirectory=Path.GetDirectoryName(worker)!,
            UseShellExecute=false,CreateNoWindow=true,RedirectStandardInput=true,
            RedirectStandardOutput=true,RedirectStandardError=true
        };
        string gpu=Environment.GetEnvironmentVariable("ROOTS_INWORLD_GPU")??"0";
        string threads=Environment.GetEnvironmentVariable("ROOTS_INWORLD_THREADS")??"8";
        foreach(var a in new[]{checkpoint,device,gpu,threads})start.ArgumentList.Add(a);
        var child=Process.Start(start)??throw new InvalidOperationException("Inworld worker did not start.");
        try{ownChild?.Invoke(child);}catch{try{child.Kill(entireProcessTree:true);}catch{}child.Dispose();throw;}
        var adapter=new InworldStereoSeparator(child,epoch);
        try{
            using var timeout=CancellationTokenSource.CreateLinkedTokenSource(ct);
            timeout.CancelAfter(TimeSpan.FromMinutes(2));
            byte[] ready=new byte[12];
            await adapter.output.ReadExactlyAsync(ready,timeout.Token);
            if(!ready.AsSpan(0,4).SequenceEqual("RVI1"u8)||
               BinaryPrimitives.ReadUInt32LittleEndian(ready.AsSpan(4))!=SurfaceWire.AudioRate)
                throw new InvalidDataException("Inworld readiness format.");
            adapter.LatencySamples=BinaryPrimitives.ReadUInt32LittleEndian(ready.AsSpan(8));
            if(adapter.LatencySamples>SurfaceWire.AudioRate)throw new InvalidDataException("Inworld latency limit.");
            return adapter;
        }catch{await adapter.DisposeAsync();throw;}
    }
    // The same native model survives a dropped PCM interval; only its
    // streaming context and uncommitted alignment buffer are discarded.
    public async Task ResetStreamAsync(CancellationToken ct){
        if(failed)throw new InworldStreamException("cannot reset a failed native Inworld stream");
        try{
            using var limit=CancellationTokenSource.CreateLinkedTokenSource(ct);
            limit.CancelAfter(TimeSpan.FromSeconds(10));
            var token=limit.Token;
            byte[] command=new byte[4];BinaryPrimitives.WriteUInt32LittleEndian(command,uint.MaxValue);
            await input.WriteAsync(command,token);await input.FlushAsync(token);
            byte[] ack=new byte[4];await output.ReadExactlyAsync(ack,token);
            if(!ack.AsSpan().SequenceEqual("RVR1"u8))throw new InworldStreamException("native Inworld reset handshake");
            written=read=0;
        }catch{failed=true;throw;}
    }
    private static short Sample(byte[] p,int index)=>BinaryPrimitives.ReadInt16LittleEndian(p.AsSpan(index*2));
    private static short Saturate(float x)=>(short)Math.Clamp(MathF.Round(x),short.MinValue,short.MaxValue);
    // One caller serializes input. Returns final background packets in source
    // sample order; no alignment to video, synthesized sentences or wall time.
    // The model estimates mono voice from (L+R)/2. Subtract that estimate from
    // both original channels, preserving the original stereo side channel.
    // Off-center/overlapping speech and separation leakage still need evaluation.
    public async Task<IReadOnlyList<SurfaceAudioPacket>> PushAsync(SurfaceAudioPacket original,CancellationToken ct)
        => (await PushSeparatedAsync(original,ct)).Select(p=>p.Background).ToArray();

    // The exact same separator supplies both the estimated dialogue and residual.
    // No independent ASR separation model or additional model invocation.
    public async Task<IReadOnlyList<SurfaceSeparatedPacket>> PushSeparatedAsync(SurfaceAudioPacket original,CancellationToken ct)
    {
        if(failed||original.Kind!=SurfaceWire.OriginalPcm||original.Epoch!=epoch||
           original.Element!=0||original.Ordinal!=written||original.Frames is 0 or >SurfaceWire.MaxAudioFrames||
           original.Pcm.Length!=(int)original.Frames*4||written>uint.MaxValue-original.Frames||
           (long)written+original.Frames-read>MaxPending)
            throw new InworldStreamException("invalid or backed-up separator input");
        try{
            byte[] request=new byte[4+(int)original.Frames*4];
            BinaryPrimitives.WriteUInt32LittleEndian(request,original.Frames);
            for(int i=0;i<(int)original.Frames;i++){
                int pos=(int)((written+(uint)i)%MaxPending)*2;
                short l=Sample(original.Pcm,i*2),r=Sample(original.Pcm,i*2+1);
                pending[pos]=l;pending[pos+1]=r;
                float mono=(l+r)/65536f;
                BinaryPrimitives.WriteInt32LittleEndian(request.AsSpan(4+i*4),BitConverter.SingleToInt32Bits(mono));
            }
            written+=original.Frames;
            using var timeout=CancellationTokenSource.CreateLinkedTokenSource(ct);
            timeout.CancelAfter(TimeSpan.FromSeconds(15));
            var token=timeout.Token;
            await input.WriteAsync(request,token);await input.FlushAsync(token);
            byte[] header=new byte[12];await output.ReadExactlyAsync(header,token);
            ulong first=BinaryPrimitives.ReadUInt64LittleEndian(header);
            uint count=BinaryPrimitives.ReadUInt32LittleEndian(header.AsSpan(8));
            if(first!=read||count>written-read||count>MaxPending)
                throw new InworldStreamException($"unaligned native Inworld PCM (first {first}, expected {read}, count {count}, submitted {written})");
            var pairs=new byte[(int)count*8];await output.ReadExactlyAsync(pairs,token);
            var result=new List<SurfaceSeparatedPacket>();
            uint consumed=0;
            while(consumed<count){
                uint frames=Math.Min((uint)SurfaceWire.MaxAudioFrames,count-consumed);
                byte[] stereo=new byte[(int)frames*4];
                byte[] mono=new byte[(int)frames*2];
                for(uint i=0;i<frames;i++){
                    int offset=(int)(consumed+i)*8;
                    float voice=BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(pairs.AsSpan(offset)));
                    float residual=BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(pairs.AsSpan(offset+4)));
                    int pos=(int)((read+consumed+i)%MaxPending)*2;
                    if(!float.IsFinite(voice)||!float.IsFinite(residual)||
                       Math.Abs(voice+residual-(pending[pos]+pending[pos+1])/65536f)>0.001f)
                        throw new InworldStreamException("nonfinite or unaligned native Inworld estimate");
                    float estimate=voice*32768f;
                    BinaryPrimitives.WriteInt16LittleEndian(mono.AsSpan((int)i*2),Saturate(estimate));
                    BinaryPrimitives.WriteInt16LittleEndian(stereo.AsSpan((int)i*4),Saturate(pending[pos]-estimate));
                    BinaryPrimitives.WriteInt16LittleEndian(stereo.AsSpan((int)i*4+2),Saturate(pending[pos+1]-estimate));
                }
                result.Add(new(new(SurfaceWire.BackgroundPcm,epoch,0,read+consumed,frames,0,0,stereo),mono));
                consumed+=frames;
            }
            read+=count;return result;
        }catch(OperationCanceledException ex) when(!ct.IsCancellationRequested){
            failed=true;throw new InworldStreamException("native Inworld did not return PCM within 15 seconds",ex);
        }catch(IOException ex) when(ex is not InworldStreamException){
            failed=true;
            try{await process.WaitForExitAsync(ct).WaitAsync(TimeSpan.FromMilliseconds(250),ct);}catch(TimeoutException){}catch(OperationCanceledException){}
            string state=process.HasExited?"native exit "+process.ExitCode:"native process still running";
            throw new InworldStreamException($"native Inworld pipe failed ({state}, submitted {written}, emitted {read} frames)",ex);
        }catch{failed=true;throw;}
    }
    public async ValueTask DisposeAsync(){
        if(Interlocked.Exchange(ref disposed,1)!=0)return;
        failed=true;
        try{process.StandardInput.Close();}catch(Exception){}
        try{
            if(!process.HasExited){
                process.Kill(entireProcessTree:true);
                await process.WaitForExitAsync().WaitAsync(TimeSpan.FromSeconds(3));
            }
        }catch(Exception){}
        try{await stderrDrain.WaitAsync(TimeSpan.FromMilliseconds(500));}catch(Exception){}
        process.Dispose();
    }
}
