// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Buffers.Binary;
using System.Diagnostics;
using System.Security.Cryptography;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Wds.Roots.Api.Surface;

namespace Wds.Roots.Host;

// Native ORT/CUDA; resident on demand, independent of translation and Forge.
internal sealed class SurfaceVoiceNeural : IAsyncDisposable
{
    internal const string Sha256="f619ba9f6f4007b9e0c36a8872a443bcfc8169bd54b1c3bfe1e71deff9880b57";
    private readonly SemaphoreSlim socketSlot=new(1,1);
    private readonly Lazy<Task<InferenceSession>> model=new(()=>Task.Run(OpenLogged));
    private static string ModelPath=>Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
        "Roots","models","voice-reading-v1","model_fp16.onnx");

    // Opt-in host startup can begin GPU initialization before any source
    // speech arrives. Missing models remain demand-driven.
    internal void WarmIfProvisioned(){
        if(File.Exists(ModelPath))_ = model.Value;
    }

    private static InferenceSession OpenLogged(){
        try{return Open();}
        catch(InvalidOperationException ex){
            Console.Error.WriteLine("Roots neural reading initialization failed: "+ex.Message);
            throw;
        }catch(Exception ex){
            Console.Error.WriteLine("Roots neural reading initialization failed ("+ex.GetType().Name+
                "); check the pinned model, CUDA 13/cuDNN runtime and NVIDIA driver. Restart Roots after correcting setup.");
            throw;
        }
    }

    private static InferenceSession Open(){
        var clock=Stopwatch.StartNew();
        Console.WriteLine("Roots neural reading: initializing pinned CUDA FP16 session.");
        using(var file=File.OpenRead(ModelPath)){
            if(!string.Equals(Convert.ToHexString(SHA256.HashData(file)),Sha256,StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException("Voice reading model checksum mismatch.");
        }
        int gpu=int.Parse(Environment.GetEnvironmentVariable("ROOTS_VOICE_READING_GPU")??"0");
        if(gpu<0)throw new ArgumentException("Voice reading requires a CUDA device index.");
        SurfaceVoiceCudaRuntime.Configure();
        using var options=Microsoft.ML.OnnxRuntime.SessionOptions.MakeSessionOptionWithCudaProvider(gpu);
        options.GraphOptimizationLevel=GraphOptimizationLevel.ORT_ENABLE_ALL;
        options.IntraOpNumThreads=1;options.InterOpNumThreads=1;
        var session=new InferenceSession(ModelPath,options);
        try{
            if(!session.InputMetadata.ContainsKey("input_values")||!session.OutputMetadata.ContainsKey("logits")||
                session.InputMetadata.Keys.Any(x=>x is not ("input_values" or "attention_mask")))
                throw new InvalidDataException("Unexpected pinned voice model signature.");
            // Exercise the actual graph once, not merely construct the session.
            // A synthetic tone is never classified as source speech or retained.
            var warmPcm=new byte[SurfaceVoiceReadingWire.MaxBytes];
            for(int i=0;i<warmPcm.Length/2;i++)
                BinaryPrimitives.WriteInt16LittleEndian(warmPcm.AsSpan(i*2,2),(short)(3000*Math.Sin(2*Math.PI*220*i/16000)));
            try{_ = Infer(session,warmPcm);}finally{Array.Clear(warmPcm);}
            Console.WriteLine($"Roots neural reading: Wav2Vec2 FP16 ONNX, CUDA device {gpu}; resident session warmed in {clock.ElapsedMilliseconds} ms.");
            return session;
        }catch{session.Dispose();throw;}
    }
    // Wav2Vec2 feature extraction: 16kHz, zero mean and unit variance.
    internal static VoiceReading Infer(InferenceSession session,byte[] pcm){
        float[] values=new float[pcm.Length/2];Float16[]? half=null;
        try{
            double mean=0,squares=0;
            for(int i=0;i<values.Length;i++){
                float x=BinaryPrimitives.ReadInt16LittleEndian(pcm.AsSpan(i*2,2))/32768f;
                values[i]=x;mean+=x;squares+=(double)x*x;
            }
            mean/=values.Length;double variance=Math.Max(0,squares/values.Length-mean*mean);
            if(variance<.003*.003)return new(VoicePresentation.Unknown,.5f);
            double scale=1/Math.Sqrt(variance+1e-7);
            for(int i=0;i<values.Length;i++)values[i]=(float)((values[i]-mean)*scale);
            int[] dims=[1,values.Length];
            var metadata=session.InputMetadata["input_values"];
            var inputs=new List<NamedOnnxValue>();
            if(metadata.ElementType==typeof(float))
                inputs.Add(NamedOnnxValue.CreateFromTensor("input_values",new DenseTensor<float>(values,dims)));
            else if(metadata.ElementType==typeof(Float16)){
                half=Array.ConvertAll(values,x=>(Float16)x);
                inputs.Add(NamedOnnxValue.CreateFromTensor("input_values",new DenseTensor<Float16>(half,dims)));
            }else throw new InvalidDataException("Voice reading input type.");
            if(session.InputMetadata.TryGetValue("attention_mask",out var mask)){
                if(mask.ElementType!=typeof(long))throw new InvalidDataException("Voice reading mask type.");
                var ones=new long[values.Length];Array.Fill(ones,1L);
                inputs.Add(NamedOnnxValue.CreateFromTensor("attention_mask",new DenseTensor<long>(ones,dims)));
            }
            using var output=session.Run(inputs);
            var logits=output.Single(x=>x.Name=="logits");
            float[] scores=session.OutputMetadata["logits"].ElementType==typeof(Float16)?
                logits.AsTensor<Float16>().Select(x=>(float)x).ToArray():logits.AsTensor<float>().ToArray();
            if(scores.Length!=2||scores.Any(x=>!float.IsFinite(x)))throw new InvalidDataException("Voice reading logits.");
            // Stable two-class softmax. Published label mapping: 0=female, 1=male.
            float p=(float)(1/(1+Math.Exp(-Math.Abs((double)scores[0]-scores[1]))));
            return p<.55f?new(VoicePresentation.Unknown,p):
                new(scores[1]>scores[0]?VoicePresentation.Male:VoicePresentation.Female,p);
        }finally{Array.Clear(values);if(half!=null)Array.Clear(half);}
    }

    public async Task RunAsync(HttpContext context){
        if(!socketSlot.Wait(0)){context.Response.StatusCode=503;return;}
        try{
            using var ws=await context.WebSockets.AcceptWebSocketAsync();
            using var stop=CancellationTokenSource.CreateLinkedTokenSource(context.RequestAborted);
            using var sendGate=new SemaphoreSlim(1,1);
            using var inferenceGate=new SemaphoreSlim(1,1);
            var jobs=new List<Task>();var active=new HashSet<ulong>();object gate=new();
            var warm=model.Value; // begin while the client starts capture
            async Task Reply(ulong id,VoiceReading reading){
                await sendGate.WaitAsync(stop.Token);
                try{await SurfaceWire.SendAsync(ws,SurfaceVoiceReadingWire.Reply(id,reading),stop.Token);}
                finally{sendGate.Release();}
            }
            async Task Run(ulong id,byte[] pcm){
                try{
                    VoiceReading reading=new(VoicePresentation.Unavailable,0);
                    await inferenceGate.WaitAsync(stop.Token);
                    try{
                        var session=await warm.WaitAsync(stop.Token);
                        stop.Token.ThrowIfCancellationRequested();
                        reading=Infer(session,pcm);
                    }catch(OperationCanceledException) when(stop.IsCancellationRequested){return;}
                    catch(Exception ex){
                        // The resident initialization task logs setup failures once.
                        if(warm.IsCompletedSuccessfully)
                            Console.Error.WriteLine("Roots neural reading inference failed: "+ex.GetType().Name+".");
                    }finally{inferenceGate.Release();}
                    if(!stop.IsCancellationRequested)await Reply(id,reading);
                }catch(OperationCanceledException){}
                catch(Exception){stop.Cancel();ws.Abort();}
                finally{Array.Clear(pcm);lock(gate)active.Remove(id);}
            }
            try{
                while(!stop.IsCancellationRequested){
                    var bytes=await SurfaceWire.ReceiveAsync(ws,stop.Token);
                    if(bytes==null)break;
                    (ulong id,byte[] pcm) request;
                    try{request=SurfaceVoiceReadingWire.ReadRequest(bytes);}
                    finally{Array.Clear(bytes);}
                    bool admitted=false,duplicate;
                    lock(gate){
                        duplicate=active.Contains(request.id);
                        if(!duplicate&&active.Count<4)admitted=active.Add(request.id);
                    }
                    if(!admitted){
                        Array.Clear(request.pcm);
                        if(duplicate)throw new InvalidDataException("Duplicate neural reading request.");
                        await Reply(request.id,new(VoicePresentation.Unavailable,0));continue;
                    }
                    jobs.RemoveAll(t=>t.IsCompleted);
                    jobs.Add(Task.Run(()=>Run(request.id,request.pcm)));
                }
            }finally{stop.Cancel();ws.Abort();await Task.WhenAll(jobs);}
        }catch(OperationCanceledException){}
        catch(Exception ex){Console.Error.WriteLine("Voice neural socket closed: "+ex.GetType().Name);}
        finally{socketSlot.Release();}
    }
    public async ValueTask DisposeAsync(){
        if(model.IsValueCreated){try{(await model.Value).Dispose();}catch{}}
    }
}
