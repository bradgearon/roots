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
    private static string Pinned(string name){
        string path=Environment.GetEnvironmentVariable(name)??"";
        string hash=Environment.GetEnvironmentVariable(name+"_SHA256")??"";
        // Defaults match Ensure-SpeakerDependencies.ps1. Explicit custom
        // model paths require their own checksum, never an inferred trust pin.
        if(path.Length==0&&hash.Length==0){
            string root=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                "Roots","models","speaker-v1");
            (path,hash)=name switch{
                "ROOTS_DIAR_MODEL"=>(Path.Combine(root,"Nemotron-3-Diarization.q8_0.gguf"),"08456d9e22cd9a323c0364d98375f3746d6e68507ebb705cd46438c534c7a3a1"),
                "ROOTS_CAM_MODEL"=>(Path.Combine(root,"3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"),"53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b"),
                _=>throw new ArgumentException("Unknown speaker model.")
            };
        }
        if(!Path.IsPathFullyQualified(path)||!File.Exists(path)||hash.Length!=64||!hash.All(Uri.IsHexDigit))
            throw new ArgumentException("Explicit pinned speaker model configuration required: "+name);
        using var f=File.OpenRead(path);
        if(!string.Equals(Convert.ToHexString(SHA256.HashData(f)),hash,StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Speaker model checksum mismatch.");
        return path;
    }
    public static async Task<SpeakerWorker> OpenAsync(string root,ChildProcessJob owner,CancellationToken ct){
        string exe=Environment.GetEnvironmentVariable("ROOTS_SPEAKER_WORKER")??
            Path.Combine(root,"build","desktop-surface","speaker","Release","roots-speaker-worker.exe");
        if(!Path.IsPathFullyQualified(exe)||!File.Exists(exe))throw new FileNotFoundException("Build native speaker worker first.");
        string diar=Pinned("ROOTS_DIAR_MODEL"),cam=Pinned("ROOTS_CAM_MODEL");
        if(!int.TryParse(Environment.GetEnvironmentVariable("ROOTS_DIAR_GPU")??"-1",out int gpu)||gpu< -1)
            throw new ArgumentException("Invalid diarizer GPU index.");
        var start=new ProcessStartInfo(exe){UseShellExecute=false,CreateNoWindow=true,
            RedirectStandardInput=true,RedirectStandardOutput=true,RedirectStandardError=true};
        start.ArgumentList.Add(diar);start.ArgumentList.Add(cam);start.ArgumentList.Add(gpu.ToString(CultureInfo.InvariantCulture));
        // Both model files are verified above; the SDKs load only these paths.
        var p=Process.Start(start)??throw new IOException("Speaker worker failed to start.");
        var worker=new SpeakerWorker(p,(Environment.GetEnvironmentVariable("ROOTS_CAM_MODEL_SHA256")??
            "53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b").ToLowerInvariant());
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
