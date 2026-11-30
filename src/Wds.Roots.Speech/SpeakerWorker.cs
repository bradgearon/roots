// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Buffers.Binary;
using System.Diagnostics;
using System.Globalization;
using System.Security.Cryptography;
using Wds.Roots.Host.Runtime;

namespace Wds.Roots.Speech;

internal sealed record SpeakerRegion(long First, int Slot, byte[] Pcm, float[] Embedding, int DirtyFrames)
{
    public const int Rate=16000;
    public long End=>First+Pcm.Length/2;
}

// One child per capture epoch, owned by the same Windows Job as WASAPI/Inworld.
// The native worker runs model inference off the capture and playback threads.
internal sealed class SpeakerWorker : IAsyncDisposable
{
    private readonly Process child;
    private readonly Task drain;
    private readonly Stream input,output;
    private long sent,lastEnd;
    public string ModelFingerprint {get;}
    private SpeakerWorker(Process child,string fingerprint){
        this.child=child;ModelFingerprint=fingerprint;
        input=child.StandardInput.BaseStream;output=child.StandardOutput.BaseStream;
        drain=DrainAsync(child.StandardError);
    }
    private static async Task DrainAsync(StreamReader reader){
        try{while(await reader.ReadLineAsync()!=null){}}catch(IOException){}catch(ObjectDisposedException){}
    }
    private static string ModelPath(string name){
        string path=SpeechSetup.EnvironmentFile(name);
        string hash=Environment.GetEnvironmentVariable(name+"_SHA256")??"";
        if(hash.Length!=64||!hash.All(Uri.IsHexDigit))
            throw new SpeechSetupException("Set "+name+"_SHA256 to the verified 64-character SHA-256 of the existing model.");
        return path;
    }
    private static string Pinned(string name){
        string path=ModelPath(name);
        string hash=Environment.GetEnvironmentVariable(name+"_SHA256")!;
        using var f=File.OpenRead(path);
        if(!string.Equals(Convert.ToHexString(SHA256.HashData(f)),hash,StringComparison.OrdinalIgnoreCase))
            throw new SpeechSetupException(name+" checksum mismatch; verify the existing pinned model.");
        return path;
    }
    private static string WorkerPath(string root)=>SpeechSetup.RequireFile(
        Environment.GetEnvironmentVariable("ROOTS_SPEAKER_WORKER")??
            Path.Combine(root,"build","desktop-surface","speaker","Release","roots-speaker-worker.exe"),
        "Native speaker worker (--discover-voices)",
        "Set ROOTS_SPEAKER_BUILD=1 and configure the existing NeMo/sherpa SDK paths before build-speech.cmd, or omit --discover-voices for ordinary speech translation.");
    internal static void CheckConfiguration(string root){
        WorkerPath(root);ModelPath("ROOTS_DIAR_MODEL");ModelPath("ROOTS_CAM_MODEL");
    }
    public static async Task<SpeakerWorker> OpenAsync(string root,ChildProcessJob owner,CancellationToken ct){
        string exe=WorkerPath(root);
        string diar=Pinned("ROOTS_DIAR_MODEL"),cam=Pinned("ROOTS_CAM_MODEL");
        if(!int.TryParse(Environment.GetEnvironmentVariable("ROOTS_DIAR_GPU")??"-1",out int gpu)||gpu< -1)
            throw new ArgumentException("Invalid diarizer GPU index.");
        var start=new ProcessStartInfo(exe){UseShellExecute=false,CreateNoWindow=true,
            RedirectStandardInput=true,RedirectStandardOutput=true,RedirectStandardError=true};
        start.ArgumentList.Add(diar);start.ArgumentList.Add(cam);start.ArgumentList.Add(gpu.ToString(CultureInfo.InvariantCulture));
        // Both model files are verified above; the SDKs load only these paths.
        var p=Process.Start(start)??throw new IOException("Speaker worker failed to start.");
        var worker=new SpeakerWorker(p,(Environment.GetEnvironmentVariable("ROOTS_CAM_MODEL_SHA256")??"").ToLowerInvariant());
        try{
            owner.Attach(p);
            using var timeout=CancellationTokenSource.CreateLinkedTokenSource(ct);
            timeout.CancelAfter(TimeSpan.FromMinutes(2));
            byte[] magic=new byte[4];await worker.output.ReadExactlyAsync(magic,timeout.Token);
            if(!magic.AsSpan().SequenceEqual("RSV1"u8))throw new InvalidDataException("Speaker worker handshake.");
            return worker;
        }catch{await worker.DisposeAsync();throw;}
    }
    public async Task<IReadOnlyList<SpeakerRegion>> PushAsync(byte[] pcm,uint offset,CancellationToken ct){
        if(pcm.Length==0||pcm.Length%2!=0||pcm.Length>96000||sent!=offset)
            throw new InvalidDataException("Speaker input discontinuity.");
        sent+=pcm.Length/2;
        return await ExchangeAsync(pcm,ct);
    }
    public Task<IReadOnlyList<SpeakerRegion>> FinishAsync(CancellationToken ct)=>ExchangeAsync([],ct);
    private async Task<IReadOnlyList<SpeakerRegion>> ExchangeAsync(byte[] pcm,CancellationToken ct){
        using var timeout=CancellationTokenSource.CreateLinkedTokenSource(ct);
        timeout.CancelAfter(TimeSpan.FromSeconds(8));var token=timeout.Token;
        byte[] h=new byte[24];
        BinaryPrimitives.WriteUInt32LittleEndian(h,(uint)pcm.Length/2);
        await input.WriteAsync(h.AsMemory(0,4),token);
        if(pcm.Length!=0)await input.WriteAsync(pcm,token);
        await input.FlushAsync(token);
        await output.ReadExactlyAsync(h.AsMemory(0,4),token);
        uint count=BinaryPrimitives.ReadUInt32LittleEndian(h);
        if(count>2048)throw new InvalidDataException("Speaker response count.");
        var regions=new List<SpeakerRegion>();
        long batchSamples=0;
        for(uint i=0;i<count;i++){
            await output.ReadExactlyAsync(h,token);
            ulong first=BinaryPrimitives.ReadUInt64LittleEndian(h);
            uint n=BinaryPrimitives.ReadUInt32LittleEndian(h.AsSpan(8));
            int slot=BinaryPrimitives.ReadInt32LittleEndian(h.AsSpan(12));
            uint dim=BinaryPrimitives.ReadUInt32LittleEndian(h.AsSpan(16));
            uint dirty=BinaryPrimitives.ReadUInt32LittleEndian(h.AsSpan(20));
            if(first>long.MaxValue||first<(ulong)lastEnd||n==0||n>12*SpeakerRegion.Rate||
                first+n>(ulong)(sent/3)||slot is < -1 or >8||slot==0||dim>4096||
                (slot<1&&dim!=0)||(batchSamples+=n)>24*SpeakerRegion.Rate)
                throw new InvalidDataException("Speaker response geometry.");
            byte[] audio=new byte[(int)n*2];await output.ReadExactlyAsync(audio,token);
            byte[] embedding=new byte[(int)dim*4];await output.ReadExactlyAsync(embedding,token);
            var vector=new float[(int)dim];double norm=0;
            for(int j=0;j<vector.Length;j++){
                vector[j]=BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(embedding.AsSpan(j*4)));
                if(!float.IsFinite(vector[j]))throw new InvalidDataException("Speaker embedding.");
                norm+=(double)vector[j]*vector[j];
            }
            if(dim>0&&Math.Abs(norm-1)>.02)throw new InvalidDataException("Speaker embedding normalization.");
            regions.Add(new((long)first,slot,audio,vector,(int)dirty));
            lastEnd=(long)first+n;
        }
        return regions;
    }
    public async ValueTask DisposeAsync(){
        try{if(!child.HasExited){child.Kill(entireProcessTree:true);await child.WaitForExitAsync().WaitAsync(TimeSpan.FromSeconds(3));}}catch{}
        try{await drain.WaitAsync(TimeSpan.FromMilliseconds(500));}catch{}
        child.Dispose();
    }
}
