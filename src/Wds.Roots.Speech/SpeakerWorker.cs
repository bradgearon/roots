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
    private int disposed;
    public string ModelFingerprint {get;}
    private SpeakerWorker(Process child,string fingerprint){
        this.child=child;ModelFingerprint=fingerprint;
        input=child.StandardInput.BaseStream;output=child.StandardOutput.BaseStream;
        drain=DrainAsync(child.StandardError);
    }
    private static async Task DrainAsync(StreamReader reader){
        try{while(await reader.ReadLineAsync()!=null){}}catch(IOException){}catch(ObjectDisposedException){}
    }
    // The default paths and SHA-256 values match Ensure-SpeakerDependencies.ps1.
    // An explicit user override is never downloaded over or silently replaced.
    private static (string Path,string Hash) ModelPin(string name,string file,string defaultHash){
        string? configured=Environment.GetEnvironmentVariable(name);
        string? digest=Environment.GetEnvironmentVariable(name+"_SHA256");
        if(!string.IsNullOrWhiteSpace(configured)){
            string path=SpeechSetup.RequireFile(configured,name,"Provide an existing local pinned model.");
            if(digest==null||digest.Length!=64||!digest.All(Uri.IsHexDigit))
                throw new SpeechSetupException("Set "+name+"_SHA256 to the verified SHA-256 of the configured model.");
            return (path,digest);
        }
        if(!string.IsNullOrWhiteSpace(digest)&&!string.Equals(digest,defaultHash,StringComparison.OrdinalIgnoreCase))
            throw new SpeechSetupException("Set "+name+" with its custom digest, or clear "+name+"_SHA256 to use the pinned default.");
        return (Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "Roots","models","speaker-v1",file),defaultHash);
    }
    private static (string Path,string Hash) DiarPin()=>ModelPin("ROOTS_DIAR_MODEL",
        "Nemotron-3-Diarization.q8_0.gguf","08456d9e22cd9a323c0364d98375f3746d6e68507ebb705cd46438c534c7a3a1");
    private static (string Path,string Hash) CamPin()=>ModelPin("ROOTS_CAM_MODEL",
        "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx","53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b");
    private static string Pinned(string name,(string Path,string Hash) pin){
        string path=SpeechSetup.RequireFile(pin.Path,name,"Run build-speech.cmd --speaker or launch with --discover-voices.");
        using var f=File.OpenRead(path);
        if(!string.Equals(Convert.ToHexString(SHA256.HashData(f)),pin.Hash,StringComparison.OrdinalIgnoreCase))
            throw new SpeechSetupException(name+" checksum mismatch; verify the pinned model. No automatic overwrite.");
        return path;
    }
    private static (string Backend,int Gpu) Backend(){
        string? configured=Environment.GetEnvironmentVariable("ROOTS_SPEAKER_BACKEND");
        string? index=Environment.GetEnvironmentVariable("ROOTS_DIAR_GPU");
        string backend=string.IsNullOrWhiteSpace(configured)?(index=="-1"?"cpu":"cuda"):configured.Trim().ToLowerInvariant();
        if(backend is not ("cpu" or "cuda")||
           !int.TryParse(index??(backend=="cpu"?"-1":"0"),out int gpu)||gpu< -1||
           (backend=="cpu"&&gpu!=-1)||(backend=="cuda"&&gpu<0))
            throw new SpeechSetupException("Configure ROOTS_SPEAKER_BACKEND=cuda or cpu and a matching ROOTS_DIAR_GPU index.");
        return (backend,gpu);
    }
    private static string DefaultWorkerPath(string root)=>
        Path.Combine(root,"build","desktop-surface","speaker-"+Backend().Backend,"Release","roots-speaker-worker.exe");
    private static string WorkerCandidate(string root){
        string? custom=Environment.GetEnvironmentVariable("ROOTS_SPEAKER_WORKER");
        return string.IsNullOrWhiteSpace(custom)?DefaultWorkerPath(root):
            SpeechSetup.RequireFile(custom,"ROOTS_SPEAKER_WORKER","Provide an existing custom native speaker worker or clear this override.");
    }
    private static string WorkerPath(string root)=>SpeechSetup.RequireFile(WorkerCandidate(root),
        "Native speaker worker (--discover-voices)","Run build-speech.cmd --speaker to provision the pinned native dependencies.");
    internal static async Task EnsureConfigurationAsync(string root,ChildProcessJob owner,CancellationToken ct){
        var diar=DiarPin();var cam=CamPin();
        string exe=WorkerCandidate(root);
        bool buildWorker=!File.Exists(exe);
        bool modelsMissing=!File.Exists(diar.Path)||!File.Exists(cam.Path);
        if(!buildWorker&&!modelsMissing)return; // cached launch: no installer or network request
        string script=SpeechSetup.RequireFile(Path.Combine(root,"scripts","Ensure-NativeSpeaker.ps1"),
            "Native speaker provisioning script","Pull the current Inworld branch.");
        string powershell=SpeechSetup.RequireFile(Path.Combine(Environment.SystemDirectory,"WindowsPowerShell","v1.0","powershell.exe"),
            "Windows PowerShell","Use Windows PowerShell 5.1 to provision the native SDKs.");
        Console.WriteLine("Roots speech: preparing missing pinned native speaker dependencies before capture.");
        var start=new ProcessStartInfo(powershell){WorkingDirectory=root,UseShellExecute=false};
        foreach(string arg in new[]{"-NoProfile","-NonInteractive","-ExecutionPolicy","Bypass","-File",script})
            start.ArgumentList.Add(arg);
        if(!buildWorker)start.ArgumentList.Add("-ModelsOnly");
        using var setup=Process.Start(start)??throw new SpeechSetupException("Could not start native speaker provisioning.");
        try{
            owner.Attach(setup);
            await setup.WaitForExitAsync(ct);
        }catch{
            try{if(!setup.HasExited)setup.Kill(entireProcessTree:true);}catch{}
            throw;
        }
        if(setup.ExitCode!=0)throw new SpeechSetupException("Native speaker provisioning failed (exit "+setup.ExitCode+"). See setup output above.");
        WorkerPath(root);
        SpeechSetup.RequireFile(diar.Path,"Nemotron diarization model","Speaker setup did not produce the pinned model.");
        SpeechSetup.RequireFile(cam.Path,"CAM++ model","Speaker setup did not produce the pinned model.");
    }
    public static async Task<SpeakerWorker> OpenAsync(string root,ChildProcessJob owner,CancellationToken ct){
        string exe=WorkerPath(root);
        var diarPin=DiarPin();var camPin=CamPin();
        string diar=Pinned("ROOTS_DIAR_MODEL",diarPin),cam=Pinned("ROOTS_CAM_MODEL",camPin);
        var (backend,gpu)=Backend();
        Console.WriteLine($"Roots speaker: Nemotron {backend} (device {gpu}); CAM++ CPU (one thread, on clean regions only).");
        var start=new ProcessStartInfo(exe){WorkingDirectory=Path.GetDirectoryName(exe)!,UseShellExecute=false,CreateNoWindow=true,
            RedirectStandardInput=true,RedirectStandardOutput=true,RedirectStandardError=true};
        start.ArgumentList.Add(diar);start.ArgumentList.Add(cam);start.ArgumentList.Add(gpu.ToString(CultureInfo.InvariantCulture));
        // Both model files are verified above; the SDKs load only these paths.
        var p=Process.Start(start)??throw new IOException("Speaker worker failed to start.");
        var worker=new SpeakerWorker(p,camPin.Hash.ToLowerInvariant());
        // Optional inference should yield CPU time to the live audio path.
        try{p.PriorityClass=ProcessPriorityClass.BelowNormal;}catch{}
        try{
            owner.Attach(p);
            using var timeout=CancellationTokenSource.CreateLinkedTokenSource(ct);
            timeout.CancelAfter(TimeSpan.FromMinutes(2));
            byte[] magic=new byte[4];await worker.output.ReadExactlyAsync(magic,timeout.Token);
            if(!magic.AsSpan().SequenceEqual("RSV2"u8))throw new InvalidDataException("Speaker worker handshake.");
            return worker;
        }catch{await worker.DisposeAsync();throw;}
    }
    public async Task<IReadOnlyList<SpeakerRegion>> PushAsync(byte[] pcm,uint offset,CancellationToken ct){
        if(pcm.Length==0||pcm.Length%2!=0||pcm.Length>96000||sent!=offset)
            throw new InvalidDataException("Speaker input discontinuity.");
        sent+=pcm.Length/2;
        return await ExchangeAsync(pcm,ct);
    }
    public async Task ResetAsync(CancellationToken ct){
        using var limit=CancellationTokenSource.CreateLinkedTokenSource(ct);
        limit.CancelAfter(TimeSpan.FromSeconds(15));
        byte[] command=new byte[4];BinaryPrimitives.WriteUInt32LittleEndian(command,uint.MaxValue);
        await input.WriteAsync(command,limit.Token);await input.FlushAsync(limit.Token);
        byte[] ack=new byte[4];await output.ReadExactlyAsync(ack,limit.Token);
        if(!ack.AsSpan().SequenceEqual("RSR1"u8))throw new InvalidDataException("Speaker reset handshake.");
        sent=lastEnd=0;
    }
    public Task<IReadOnlyList<SpeakerRegion>> FinishAsync(CancellationToken ct)=>ExchangeAsync([],ct);
    public Task<IReadOnlyList<SpeakerRegion>> ParkAsync(CancellationToken ct)=>ExchangeAsync([],ct,uint.MaxValue-1);
    private async Task<IReadOnlyList<SpeakerRegion>> ExchangeAsync(byte[] pcm,CancellationToken ct,uint? command=null){
        using var timeout=CancellationTokenSource.CreateLinkedTokenSource(ct);
        timeout.CancelAfter(TimeSpan.FromSeconds(20));var token=timeout.Token;
        byte[] h=new byte[24];
        BinaryPrimitives.WriteUInt32LittleEndian(h,command??(uint)pcm.Length/2);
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
        if(Interlocked.Exchange(ref disposed,1)!=0)return;
        try{if(!child.HasExited){child.Kill(entireProcessTree:true);await child.WaitForExitAsync().WaitAsync(TimeSpan.FromSeconds(3));}}catch{}
        try{await drain.WaitAsync(TimeSpan.FromMilliseconds(500));}catch{}
        child.Dispose();
    }
}
