// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Buffers.Binary;
using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Threading.Channels;
using Wds.Roots.Api.LanguageDetection;
using Wds.Roots.Api.Surface;
using Wds.Roots.Client;
using Wds.Roots.Host.Runtime;
using Wds.Roots.Speech;
using Wds.Roots.Tree;
using Wds.SixStars.Api.Audio;
using Wds.SixStars.Api.Forge.Contracts;
using Wds.SixStars.Api.Speech;
using Wds.SixStars.Api.Voice;

if(args.Length>0&&args[0]=="--telephone-lotus")return await TelephoneLotusRun.RunAsync(args);
if(args is ["--self-test"]){SpeechChecks.Run();return 0;}
if(args.Length==0||args.Contains("--help")){
    Console.WriteLine("launch-speech.cmd [--all-audio | --pid PID] --target en [--interpret] [--voice elusiaa|astral|default] [--voice-id ID] [--record | --no-record] [--raw] [--trace-speech] [--no-discover-voices] [--remember-fictional-voices]");
    Console.WriteLine("Default: system playback mix, excluding this Roots process tree. No focus requirement; no microphone. Mix recording requires --record. Ctrl+C or desktop lock stops capture. --pid opts into the legacy foreground-only mode.");
    Console.WriteLine("Speech playback defaults to shared WASAPI; ROOTS_SPEECH_OUTPUT=directsound explicitly selects DirectSound.");
    return 0;
}
try{
    var options=SpeechOptions.Parse(args);
    using var session=new SpeechRun(options);
    await session.RunAsync();
    return 0;
}catch(OperationCanceledException){return 0;}
catch(SpeechSetupException ex){
    // Only our own configuration diagnostics are printed; never provider messages or captured speech.
    Console.Error.WriteLine("Roots speech setup: "+ex.Message);return 1;
}
catch(SpeechRuntimeException ex){
    Console.Error.WriteLine("Roots speech stopped: "+ex.Message);return 1;
}
catch(Exception ex){
    // Captured words, provider response bodies and credentials must never enter logs.
    Console.Error.WriteLine("Roots speech stopped: "+ex.GetType().Name+". Verify the configured local services and capture route.");
    return 1;
}

namespace Wds.Roots.Speech
{
    internal sealed record SpeechOptions(int? Pid,string Target,bool Interpret,bool Record,bool Raw,
        string Root,string Asr,string Tts,VoicePreset? Voice,bool Discover,bool RememberFictional,bool TraceSpeech)
    {
        public static SpeechOptions Parse(string[] args){
            var flags=new HashSet<string>(StringComparer.Ordinal);
            var values=new Dictionary<string,string>(StringComparer.Ordinal);
            for(int i=0;i<args.Length;i++){
                string key=args[i];
                if(key is "--interpret" or "--all-audio" or "--record" or "--no-record" or "--raw" or "--trace-speech" or "--discover-voices" or "--no-discover-voices" or "--remember-fictional-voices"){
                    if(!flags.Add(key))throw new ArgumentException("Duplicate switch.");
                }else if(key is "--pid" or "--target" or "--voice" or "--voice-id" or "--voice-reference" or "--reference-text" or "--asr" or "--tts"){
                    if(++i>=args.Length||args[i].StartsWith("--")||!values.TryAdd(key,args[i]))throw new ArgumentException("Missing or duplicate value.");
                }else throw new ArgumentException("Unsupported option (replacement is not enabled).");
            }
            string? Get(string k)=>values.GetValueOrDefault(k);
            var (pid,record)=SpeechSetup.CaptureScope(Get("--pid"),flags.Contains("--all-audio"),flags.Contains("--record"),flags.Contains("--no-record"));
            if(pid==null&&flags.Contains("--remember-fictional-voices"))
                throw new ArgumentException("Durable fictional voice enrollment requires an explicitly selected application.");
            string target=Get("--target")??"en";
            if(!SurfaceWire.LanguageValid(target)||target=="und")throw new ArgumentException("Use a supported two/three-letter target.");
            bool interpret=flags.Contains("--interpret");
            if(!interpret&&!record)throw new ArgumentException("Enable recording or interpretation.");
            if(interpret&&!VoiceLanguageNormalizer.IsSupported(target))throw new ArgumentException("Target is unsupported by the existing Qwen voice service.");
            string root=Path.GetFullPath(Environment.CurrentDirectory);
            var speech=RootsSpeechClient.ForLocalNode();
            string asr=SpeechEndpoint.Loopback(Get("--asr")??speech.TranscriptionEndpoint.AbsoluteUri);
            string tts=SpeechEndpoint.Loopback(Get("--tts")??speech.SynthesisBase.AbsoluteUri.TrimEnd('/'));
            var preset=interpret?VoicePreset.Load(AppContext.BaseDirectory,Get("--voice")??"elusiaa",Get("--voice-id"),Get("--voice-reference"),Get("--reference-text")):null;
            bool remember=flags.Contains("--remember-fictional-voices");
            bool explicitDiscovery=flags.Contains("--discover-voices")||remember;
            bool disabled=flags.Contains("--no-discover-voices")||Environment.GetEnvironmentVariable("ROOTS_VOICE_FORGE_ENABLED")=="0";
            if(explicitDiscovery&&(disabled||!interpret||flags.Contains("--raw")))
                throw new ArgumentException("Voice discovery requires enabled interpretation and isolated speech.");
            bool discover=interpret&&!flags.Contains("--raw")&&!disabled;
            return new(pid,target,interpret,record,flags.Contains("--raw"),root,asr,tts,preset,discover,remember,flags.Contains("--trace-speech"));
        }

    }

    internal sealed record TranscriptJob(ulong Number,DateTimeOffset Start,DateTimeOffset End,string Text,string? TrackId=null);
    internal sealed record VoiceJob(TranscriptJob Source,string Text);

    internal sealed class SpeechRun : IDisposable
    {
        private readonly SpeechOptions options;
        private readonly CancellationTokenSource stop=new();
        private readonly ChildProcessJob children=ChildProcessJob.Create();
        private readonly AudioFrameQueue capture=new(4,"WASAPI capture");
        private readonly AudioFrameQueue isolated=new(12,"Whisper input");
        private readonly AudioFrameQueue speakerAudio=new(8,"Speaker discovery");
        private readonly SpeakerTimeline speakerTimeline=new();
        private long speakerProcessedThrough;
        private readonly Channel<TranscriptJob> transcripts=Channel.CreateBounded<TranscriptJob>(new BoundedChannelOptions(8){SingleWriter=true,SingleReader=true,FullMode=BoundedChannelFullMode.Wait});
        private readonly Channel<VoiceJob> voices=Channel.CreateBounded<VoiceJob>(new BoundedChannelOptions(4){SingleWriter=true,SingleReader=true,FullMode=BoundedChannelFullMode.Wait});
        private readonly string local=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"Roots");
        private readonly string run=Guid.NewGuid().ToString("N");
        private readonly ulong epoch=1;
        private readonly ExperienceCaptureControl control;
        private string policyEpoch="";
        private long completed,rendered,dropped,translationDropped,capturedFrames,isolatedFrames,clockGaps;
        private long lastRenderBoundary,renderDrainReported;
        private long lastGapSerial;
        private int speechDisabled,speakerDisabled;
        private long speakerFrames,speakerInferenceMs,speakerRegions;
        private string processName="";
        private NativeTree? tree;
        private Process? native;
        private DateTimeOffset sourceStart;
        private long lastCaptureUtcMs;
        private CancellationToken Token=>stop.Token;
        public SpeechRun(SpeechOptions options){
            this.options=options;
            control=new ExperienceCaptureControl(Path.Combine(local,"Experience"));
            Console.CancelKeyPress+=OnCancel;
        }
        private void OnCancel(object? sender,ConsoleCancelEventArgs e){e.Cancel=true;stop.Cancel();}
        public void Dispose(){
            Console.CancelKeyPress-=OnCancel;
            stop.Cancel();children.Dispose();tree?.Dispose();native?.Dispose();stop.Dispose();
        }
        private static HttpClient LocalClient()=>new(new HttpClientHandler{AllowAutoRedirect=false,UseProxy=false});
        public async Task RunAsync(){
            // Check local dependencies before creating devices, starting capture or connecting providers.
            string helper=SpeechSetup.RequireFile(Path.Combine(options.Root,"build","desktop-surface","Release","roots-surface-audio.exe"),
                "Native WASAPI helper","Run build-speech.cmd.");
            string tokenPath=SpeechSetup.RequireFile(Path.Combine(local,"translation-token.txt"),"Roots translation token",
                "Start the existing Roots host with launch.cmd.");
            // Start the optional neural socket before native dependency/model
            // initialization so CUDA can warm while the rest of speech starts.
            await using var neuralSocket=options.Discover?new SurfaceVoiceReadingSocket(File.ReadAllText(tokenPath).Trim(),Token):null;
            Task? neuralWarm=neuralSocket?.WarmAsync(Token);
            string? separatorWorker=null,checkpoint=null,separatorBackend=null;
            if(!options.Raw){
                separatorWorker=SpeechSetup.RequireFile(Environment.GetEnvironmentVariable("ROOTS_INWORLD_WORKER")??
                    Path.Combine(options.Root,"build","desktop-surface","inworld","Release","roots-inworld-worker.exe"),
                    "Native Inworld worker","Run build-speech.cmd.");
                checkpoint=SpeechSetup.RequireFile(Environment.GetEnvironmentVariable("ROOTS_INWORLD_CHECKPOINT")??
                    Path.Combine(local,"models","inworld-realtime-v1","voice-isolator-realtime-f32.gguf"),
                    "Inworld realtime GGUF","Run build-speech.cmd, or set ROOTS_INWORLD_CHECKPOINT to a compatible local GGUF.");
                string backendFile=Path.Combine(Path.GetDirectoryName(separatorWorker)!,"backend.txt");
                separatorBackend=Environment.GetEnvironmentVariable("ROOTS_INWORLD_DEVICE")??
                    (File.Exists(backendFile)?File.ReadAllText(backendFile).Trim():"cuda");
            }
            bool discover=options.Discover;
            if(discover){
                try{await SpeakerWorker.EnsureConfigurationAsync(options.Root,children,Token);}
                catch(Exception e) when(!Token.IsCancellationRequested&&!options.RememberFictional&&e is not OutOfMemoryException){
                    discover=false;Volatile.Write(ref speakerDisabled,1);
                    Console.Error.WriteLine("Voice discovery unavailable ("+e.GetType().Name+"); using configured fallback voice.");
                }
            }
            using var target=options.Pid is int pid?Process.GetProcessById(pid):null;
            using var self=Process.GetCurrentProcess();
            var anchor=target??self; // exclude Roots playback and its children, regardless of output backend
            processName=target?.ProcessName??"system-playback";
            string processCreation=anchor.StartTime.ToUniversalTime().ToFileTimeUtc().ToString(CultureInfo.InvariantCulture);
            if(options.Record){
                var setting=control.Read();
                if(!setting.Enabled)throw new InvalidOperationException("Experience recording is paused.");
                policyEpoch=setting.Epoch;
                string dir=Path.Combine(local,"Experience");Directory.CreateDirectory(dir);
                tree=new NativeTree(Path.Combine(dir,"experience.db"));
            }
            var speech=RootsSpeechClient.ForLocalNode();
            bool asrAxon=options.Asr==speech.TranscriptionEndpoint.AbsoluteUri;
            bool ttsAxon=options.Tts.TrimEnd('/')==speech.SynthesisBase.AbsoluteUri.TrimEnd('/');
            Console.WriteLine("Roots speech routes: ASR="+(asrAxon?"speech.transcribe Axon":"explicit local provider")+
                "; TTS="+(ttsAxon?"speech.synthesize Axon":"explicit local provider"));
            using var asrClient=asrAxon?speech.CreateTranscriptionHttpClient():LocalClient();
            asrClient.Timeout=TimeSpan.FromSeconds(8);
            using var asr=new LocalWhisperHttpSpeechStreamer(asrClient,new WhisperStreamEndpointOptions{
                Provider="whispercpp",EndpointUrl=options.Asr,Language="auto",TimeoutSeconds=8},false);
            using var ttsClient=ttsAxon?speech.CreateSynthesisHttpClient():LocalClient();
            using var generator=options.Interpret?new QwenCppHttpStreamingVoiceGenerator(new QwenCppHttpTtsOptions{
                BaseUrl=options.Tts,ResponseFormat="pcm",PcmPacketMilliseconds=120,TimeoutSeconds=15},ttsClient):null;
            if(generator!=null){Console.WriteLine("Roots speech: connecting to Qwen TTS.");
                using var deadline=CancellationTokenSource.CreateLinkedTokenSource(Token);
                deadline.CancelAfter(TimeSpan.FromSeconds(10));await generator.ConnectAsync(deadline.Token);}
            // Native worker owns one warm model; no Python or silent raw fallback.
            if(!options.Raw)Console.WriteLine("Roots speech: opening native Inworld separator ("+separatorBackend+").");
            Task<InworldStereoSeparator> OpenSeparatorAsync()=>InworldStereoSeparator.OpenAsync(
                separatorWorker!,checkpoint!,separatorBackend!,epoch,Token,children.Attach);
            await using var separator=options.Raw?null:await OpenSeparatorAsync();
            SpeakerWorker? discoveredWorker=null;
            if(discover){
                Console.WriteLine("Roots speech: opening native speaker-discovery worker.");
                try{discoveredWorker=await SpeakerWorker.OpenAsync(options.Root,children,Token);}
                catch(Exception e) when(!Token.IsCancellationRequested&&!options.RememberFictional&&e is not OutOfMemoryException){
                    Volatile.Write(ref speakerDisabled,1);
                    Console.Error.WriteLine("Voice discovery unavailable ("+e.GetType().Name+"); using configured fallback voice.");
                }
            }
            await using var speakerWorker=discoveredWorker;
            await using var speakerTracks=speakerWorker==null?null:new SpeakerTracks(
                options.RememberFictional?(target?.MainModule?.FileName??throw new InvalidOperationException("Target executable path unavailable.")):options.Root,
                speakerWorker.ModelFingerprint,options.RememberFictional,local,
                File.ReadAllText(tokenPath).Trim(),Token);
            if(neuralWarm!=null)await neuralWarm;
            await using var neuralReadings=neuralSocket==null?null:new SpeakerNeuralReadings(neuralSocket.RequestAsync,Token);
            using var speechStop=CancellationTokenSource.CreateLinkedTokenSource(Token);
            using var output=options.Interpret?new InterpretationOutput(epoch,speechStop):null;
            if(output!=null)Console.WriteLine("Roots speech: "+output.Backend+" playback configured; waiting for translated PCM.");
            if(options.TraceSpeech)Console.WriteLine("Speech trace enabled: recognized and translated text will appear in this local console.");
            var renderer=generator==null?null:new ForgeVoiceRenderer(generator,options.Voice!);
            await using var translation=new SurfaceTranslationSocket(tokenPath,Token);
            using var detector=new FastTextLanguageDetectionService();
            var start=new ProcessStartInfo(helper){UseShellExecute=false,CreateNoWindow=true,RedirectStandardOutput=true,RedirectStandardError=true};
            start.ArgumentList.Add(anchor.Id.ToString(CultureInfo.InvariantCulture));start.ArgumentList.Add(processCreation);
            if(target==null)start.ArgumentList.Add("--exclude-tree");
            native=Process.Start(start)??throw new IOException("Audio helper failed to start.");
            try{children.Attach(native);}catch{try{native.Kill(entireProcessTree:true);}catch{}throw;}
            // Only known numeric WASAPI diagnostic lines are forwarded.
            var drain=DrainCaptureDiagnosticsAsync(native.StandardError);
            Console.WriteLine(target==null?
                "Roots speech: system playback mix, excluding Roots output. Switch applications freely. Original audio is unchanged.":
                "Roots speech: focus the explicitly chosen application within 15 seconds. Capture stops when focus is lost. Original audio is unchanged.");
            if(target==null&&options.Record)Console.WriteLine("System playback transcript recording enabled explicitly; no original PCM is stored.");
            if(options.Raw)Console.WriteLine("Raw diagnostic mode: Inworld separation disabled explicitly.");
            var tasks=new List<Task>{
                Stage("WASAPI capture",()=>CaptureAsync(native.StandardOutput.BaseStream)),
                Stage("translation",()=>TranslateAsync(detector,translation)),
                Stage("capture watchdog",()=>WatchAsync(output))
            };
            // Discovery annotates the same PCM independently of ordinary ASR.
            tasks.Add(Stage("Inworld isolation / PCM input",()=>SeparateAsync(separator,options.Raw?null:OpenSeparatorAsync,speakerWorker!=null)));
            tasks.Add(Stage("Whisper recognition",()=>RecognizeAsync(asr)));
            Task? discovery=speakerWorker!=null&&speakerTracks!=null?
                DiscoverAsync(speakerWorker,speakerTracks,neuralReadings):null;
            if(renderer!=null&&output!=null)tasks.Add(Stage("Qwen / "+output.Backend+" playback",()=>SpeakAsync(renderer,output,speakerTracks,neuralReadings,speechStop.Token)));
            try{
                Task first=await Task.WhenAny(tasks);
                await first; // surface a real worker failure rather than silently stopping
            }catch(Exception ex) when(!Token.IsCancellationRequested){
                RecordGap(ex is OperationCanceledException?"provider_deadline":"capture_or_provider_failure");
                if(ex is OperationCanceledException)throw new SpeechRuntimeException("Local speech provider deadline exceeded.",ex);
                throw;
            }finally{
                stop.Cancel();
                children.Dispose(); // stop native capture and owned separator even if an inference call stalls
                capture.Complete();isolated.Complete();speakerAudio.Complete();transcripts.Writer.TryComplete();voices.Writer.TryComplete();
                try{await Task.WhenAll(tasks);}catch{}
                if(discovery!=null){try{await discovery;}catch{}}
                try{await drain.WaitAsync(TimeSpan.FromSeconds(1));}catch{}
                if(native.HasExited&&native.ExitCode is >=2 and <=11)
                    Console.Error.WriteLine("Native capture exit code: "+native.ExitCode+" ("+CaptureExitReason(native.ExitCode)+").");
                if(options.Discover)Console.WriteLine($"Speaker discovery: analyzed {speakerFrames/(double)SurfaceWire.AudioRate:0.00}s; inference {speakerInferenceMs} ms; regions {speakerRegions}; skipped audio {speakerAudio.DroppedFrames/(double)SurfaceWire.AudioRate:0.00}s; disabled {Volatile.Read(ref speakerDisabled)!=0}.");
                Console.WriteLine($"Roots speech stopped. Captured {capturedFrames/(double)SurfaceWire.AudioRate:0.00}s; isolated/PCM {isolatedFrames/(double)SurfaceWire.AudioRate:0.00}s; clock gaps {clockGaps}; overload PCM skipped {capture.DroppedFrames/(double)SurfaceWire.AudioRate:0.00}s capture / {isolated.DroppedFrames/(double)SurfaceWire.AudioRate:0.00}s ASR; transcripts {completed}; rendered/queued {rendered}; skipped synthesis {dropped}; skipped translation {translationDropped}; output callback active {output?.CallbackActive??false}; delivered PCM {(output?.DeliveredFrames??0)/(double)SurfaceWire.AudioRate:0.00}s of {(output?.SubmittedFrames??0)/(double)SurfaceWire.AudioRate:0.00}s; output refills {output?.Underflows??0}.");
            }
        }

        private static async Task DrainCaptureDiagnosticsAsync(StreamReader stream){
            try{
                while(await stream.ReadLineAsync() is string line){
                    if(line.Length<=100&&System.Text.RegularExpressions.Regex.IsMatch(line,
                       @"\AWASAPI (GetNextPacketSize|GetBuffer|ReleaseBuffer) HRESULT 0x[0-9A-Fa-f]{8}\z"))
                        Console.Error.WriteLine(line);
                }
            }catch(IOException){}catch(ObjectDisposedException){}
        }
        private async Task Stage(string name,Func<Task> work){
            try{await work();}
            catch(OperationCanceledException) when(Token.IsCancellationRequested){throw;}
            catch(Exception ex){
                string detail=ex switch{
                    SpeechRuntimeException e=>e.Message,
                    InworldStreamException e=>e.Message,
                    OperationCanceledException=>"worker deadline or audio device cancellation",
                    _=>ex.GetType().Name+" (HRESULT 0x"+ex.HResult.ToString("X8",CultureInfo.InvariantCulture)+")"
                };
                Console.Error.WriteLine("Speech worker failed: "+name+": "+detail);
                throw new SpeechRuntimeException(name+": "+detail,ex);
            }
        }
        internal static string CaptureExitReason(int code)=>code switch{
            2=>"capture anchor invalid",3=>"desktop unavailable or focus lost",4=>"WASAPI activation failed",5=>"audio client initialization failed",
            6=>"capture pipe closed",7=>"WASAPI packet or device failure",8=>"audio discontinuity",9=>"another Roots speech session active",
            10=>"invalid WASAPI timestamp",11=>"oversized audio packet",_=>"native worker stopped"
        };
        private SpeechRuntimeException CaptureExited(int code)=>new("native exit "+code+" ("+CaptureExitReason(code)+")");
        private async Task CaptureAsync(Stream stream){
            byte[] magic=new byte[4];
            using(var start=CancellationTokenSource.CreateLinkedTokenSource(Token)){
                start.CancelAfter(TimeSpan.FromSeconds(25));await stream.ReadExactlyAsync(magic,start.Token);
            }
            if(!magic.AsSpan().SequenceEqual("RAC1"u8))throw new InvalidDataException("Capture handshake.");
            Console.WriteLine("Roots speech capture active.");
            byte[] h=new byte[16];
            uint offset=0;ulong firstQpc=0;
            while(!Token.IsCancellationRequested){
                int n=await stream.ReadAsync(h.AsMemory(0,1),Token);
                if(n==0){await native!.WaitForExitAsync(Token);if(native.ExitCode!=0)throw CaptureExited(native.ExitCode);return;}
                await stream.ReadExactlyAsync(h.AsMemory(1),Token);
                var (frames,qpc,flags)=SpeechPcm.Header(h);
                byte[] pcm=new byte[(int)frames*4];await stream.ReadExactlyAsync(pcm,Token);
                if(firstQpc==0){
                    firstQpc=qpc;
                    double lag=Stopwatch.GetTimestamp()/(double)Stopwatch.Frequency-qpc/10000000.0;
                    if(lag is < -0.5 or >10)throw new SpeechRuntimeException($"first capture timestamp invalid (lag {lag:0.000}s)");
                    sourceStart=DateTimeOffset.UtcNow.AddSeconds(-lag);
                }
                double delta=(qpc-(double)firstQpc)/10000000.0-offset/(double)SurfaceWire.AudioRate;
                // A flag does not necessarily imply a missing time interval.
                // Mark real gaps; insert only bounded, explicitly unobserved
                // silence to keep subsequent PCM aligned to its sample clock.
                if(flags!=0||Math.Abs(delta)>0.05){
                    Interlocked.Increment(ref clockGaps);
                    Console.Error.WriteLine($"WASAPI coverage discontinuity: flags {flags}, clock delta {delta:0.000}s.");
                    RecordGap("wasapi_discontinuity");
                }
                if(delta>0.05&&delta<=2.0){
                    uint missing=(uint)Math.Round(delta*SurfaceWire.AudioRate);
                    if(offset>uint.MaxValue-missing)throw new SpeechRuntimeException("Audio sample counter exhausted.");
                    while(missing>0){
                        uint count=Math.Min(missing,(uint)SurfaceWire.MaxAudioFrames);
                        QueueCapture(new(offset,count,sourceStart.AddSeconds(offset/(double)SurfaceWire.AudioRate),new byte[(int)count*4]));
                        offset+=count;missing-=count;
                    }
                }else if(delta>2.0||delta< -0.25)throw new SpeechRuntimeException($"audio timeline discontinuity ({delta:0.000}s); stopped without inventing audio coverage");
                if(offset>uint.MaxValue-frames)throw new SpeechRuntimeException("Audio sample counter exhausted.");
                var packet=new CaptureFrame(offset,frames,sourceStart.AddSeconds(offset/(double)SurfaceWire.AudioRate),pcm);
                QueueCapture(packet);Interlocked.Add(ref capturedFrames,frames);
                offset+=frames;
                Interlocked.Exchange(ref lastCaptureUtcMs,sourceStart.AddSeconds(offset/(double)SurfaceWire.AudioRate).ToUnixTimeMilliseconds());
            }
        }
        private void QueueCapture(CaptureFrame frame){
            long lost=capture.Add(frame);
            if(lost>0){
                Console.Error.WriteLine($"WASAPI capture overload: skipped {lost/(double)SurfaceWire.AudioRate:0.00}s stale queued audio; continuing.");
                RecordGap("capture_inference_overload");
            }
        }
        private void RecordGap(string reason){
            if(tree==null)return;
            long ms=Interlocked.Read(ref lastCaptureUtcMs);
            if(ms<=0)return;
            string id=$"local:experience:speech:{run}:coverage-gap:{Interlocked.Increment(ref lastGapSerial)}";
            try{
                control.TryCommit(policyEpoch,()=>tree.Observe([
                    new Observation("record.experience.body",id,"Speech coverage interrupted.","en",ms),
                    new Observation("record.experience.kind",id,"speech.gap","",ms),
                    new Observation("record.experience.process",id,processName,"",ms),
                    new Observation("record.experience.parent",id,$"local:experience:speech:{run}","",ms),
                    new Observation("record.experience.evidence",id,JsonSerializer.Serialize(new{version=1,reason,lastAcceptedCaptureUtcMs=ms}),"",ms)
                ]));
            }catch(Exception){Console.Error.WriteLine("Speech coverage gap could not be committed.");}
        }
        private async Task WatchAsync(InterpretationOutput? output){
            using var tick=new PeriodicTimer(TimeSpan.FromMilliseconds(200));
            while(await tick.WaitForNextTickAsync(Token)){
                if(native?.HasExited==true){if(native.ExitCode!=0)throw CaptureExited(native.ExitCode);return;}
                long boundary=Interlocked.Read(ref lastRenderBoundary);
                if(output!=null&&boundary>Interlocked.Read(ref renderDrainReported)&&output.DeliveredFrames>=boundary){
                    Interlocked.Exchange(ref renderDrainReported,boundary);
                    Console.WriteLine($"Speech PCM delivered to device: {boundary*1000.0/SurfaceWire.AudioRate:0} ms cumulative; refills {output.Underflows}.");
                }
                if(options.Record){
                    var current=control.Read();
                    if(!current.Enabled||current.Epoch!=policyEpoch)return;
                }
            }
        }
        private void QueueIsolated(CaptureFrame frame,bool discover){
            long lost=isolated.Add(frame);
            if(lost>0){
                Console.Error.WriteLine($"Whisper overload: skipped {lost/(double)SurfaceWire.AudioRate:0.00}s stale queued audio; continuing.");
                RecordGap("whisper_inference_overload");
            }
            Interlocked.Add(ref isolatedFrames,frame.Frames);
            if(discover&&Volatile.Read(ref speakerDisabled)==0){
                long skipped=speakerAudio.Add(frame);
                if(skipped>0)Console.Error.WriteLine($"Speaker discovery overload: skipped {skipped/(double)SurfaceWire.AudioRate:0.00}s stale audio; translation continues.");
            }
        }
        private async Task SeparateAsync(InworldStereoSeparator? separator,Func<Task<InworldStereoSeparator>>? reopen,bool discover){
            var current=separator;
            uint expected=0,baseOffset=0;
            try{
                await foreach(var f in capture.ReadAllAsync(Token)){
                    try{
                        if(current==null&&reopen!=null){
                            await Task.Delay(2000,Token);
                            current=await reopen();
                            baseOffset=expected=f.Offset;
                            Console.WriteLine("Native Inworld recovered; speech isolation resumed.");
                        }
                        if(f.Offset!=expected){
                            // Retain the model; reset its streaming context across a gap.
                            if(current!=null)await current.ResetStreamAsync(Token);
                            baseOffset=f.Offset;
                            Console.Error.WriteLine("Audio isolation resumed at the next retained capture interval.");
                        }
                        expected=checked(f.Offset+f.Frames);
                        if(current==null)QueueIsolated(f with{Pcm=SpeechPcm.Mono(f.Pcm)},false);
                        else{
                            var input=new SurfaceAudioPacket(SurfaceWire.OriginalPcm,epoch,0,f.Offset-baseOffset,f.Frames,0,0,f.Pcm);
                            foreach(var separated in await current.PushSeparatedAsync(input,Token)){
                                var p=separated.Background;
                                uint offset=checked(baseOffset+p.Ordinal);
                                QueueIsolated(new(offset,p.Frames,sourceStart.AddSeconds(offset/(double)SurfaceWire.AudioRate),separated.VoiceMonoPcm),discover);
                            }
                        }
                    }catch(Exception ex) when(reopen!=null&&!Token.IsCancellationRequested&&
                        (ex is IOException or OperationCanceledException or TimeoutException or InvalidDataException or System.ComponentModel.Win32Exception)){
                        if(current!=null)await current.DisposeAsync();
                        current=null;
                        Console.Error.WriteLine("Native Inworld stalled or failed ("+ex.GetType().Name+"); restarting isolation without stopping capture.");
                        RecordGap("inworld_provider_recovery");
                    }
                }
            }finally{
                if(current!=null)await current.DisposeAsync();
                isolated.Complete();speakerAudio.Complete();
            }
        }
        // Reuse Six Stars VAD and segmentation, but intercept its completed
        // PCM before transcription so speaker changes become real utterance
        // boundaries rather than guesses over already translated text.
        private sealed class SegmentCollector : IWhisperSpeechStreamer {
            public Task BeginSegmentAsync(string id,PcmAudioFormat format,WhisperTranscriptionOptions options,CancellationToken ct)=>Task.CompletedTask;
            public Task PushAudioAsync(string id,byte[] pcm,int offset,int count,CancellationToken ct)=>Task.CompletedTask;
            public Task<SpeechTranscript> EndSegmentAsync(string id,CancellationToken ct)=>
                Task.FromResult(new SpeechTranscript{SegmentId=id,Text=string.Empty});
            public Task CancelSegmentAsync(string id,CancellationToken ct)=>Task.CompletedTask;
        }
        private async Task RecognizeAsync(IWhisperSpeechStreamer asr){
            var format=new PcmAudioFormat{SampleRateHz=SurfaceWire.AudioRate,Channels=1,BitsPerSample=16,Encoding="pcm_s16le"};
            var settings=new WhisperTranscriptionOptions{Language="auto",Prompt="",TranslateToEnglish=false};
            var pipeline=new WhisperSpeechInputPipeline(new SegmentCollector(),new RmsSpeechActivityDetector(),new VoiceCaptureSettings{
                RequireHotwordWhenIdle=false,MuteInputWhileStarSpeaking=false,MinSoundMs=100,PreRollMs=300,
                SilenceEndMs=SpeechSetup.SpeechSilenceEndMs,MaxSegmentMs=SpeechSetup.SpeechMaxSegmentMs,RmsSpeechThreshold=SpeechSetup.SpeechRmsThreshold
            },settings);
            long audioEnd=0;
            ulong next=0;
            SpeechSegment? captured=null;
            pipeline.SpeechSegmentCompleted+=(_,e)=>captured=e.Segment;
            async Task TranscribeAsync(SpeechSegment segment,long end){
                byte[] pcm=segment.Pcm16Audio;
                long first=Math.Max(0,end-pcm.Length/2);
                try{
                    if(pcm.Length==0||end<=first)return;
                    if(options.Discover&&Volatile.Read(ref speakerDisabled)==0){
                        // Only wait briefly for *existing* inference. The
                        // speaker lane never blocks capture or runs on ASR's thread.
                        long until=Environment.TickCount64+700;
                        while(Interlocked.Read(ref speakerProcessedThrough)<end&&
                              Volatile.Read(ref speakerDisabled)==0&&Environment.TickCount64<until)
                            await Task.Delay(25,Token);
                    }
                    IReadOnlyList<SpeakerSlice> slices=options.Discover?
                        speakerTimeline.Partition(first,end):[new(first,end,null)];
                    if(options.TraceSpeech&&options.Discover)
                        Console.WriteLine($"Speech turn segmentation: {slices.Count} slice(s), {(end-first)*1000.0/SurfaceWire.AudioRate:0} ms source.");
                    foreach(var slice in slices){
                        Token.ThrowIfCancellationRequested();
                        int offset=checked((int)((slice.First-first)*2));
                        int count=checked((int)((slice.End-slice.First)*2));
                        // Retain short speech turns; skip only digitally quiet
                        // or unusably tiny slices rather than invent words.
                        if(count<SurfaceWire.AudioRate/10*2||!SpeakerActivity.HasSignal(pcm.AsSpan(offset,count)))continue;
                        string id=Guid.NewGuid().ToString("N");
                        try{
                            await asr.BeginSegmentAsync(id,format,settings,Token);
                            await asr.PushAudioAsync(id,pcm,offset,count,Token);
                            var transcript=await asr.EndSegmentAsync(id,Token);
                            Token.ThrowIfCancellationRequested();
                            if(!string.IsNullOrEmpty(transcript.SegmentId)&&transcript.SegmentId!=id)
                                throw new InvalidDataException("ASR timing correlation.");
                            string text=transcript.Text.Trim();
                            if(text.Length==0)continue;
                            if(text.Contains('\0')||Encoding.UTF8.GetByteCount(text)>SurfaceWire.MaxText)
                                throw new InvalidDataException("Invalid transcript length.");
                            var job=new TranscriptJob(++next,
                                sourceStart.AddSeconds(slice.First/(double)SurfaceWire.AudioRate),
                                sourceStart.AddSeconds(slice.End/(double)SurfaceWire.AudioRate),text,slice.Track);
                            ReportTranscript(job);
                            CommitOriginal(job,"und");Interlocked.Increment(ref completed);
                            if(!transcripts.Writer.TryWrite(job)){
                                Interlocked.Increment(ref translationDropped);
                                Console.Error.WriteLine($"Speech segment {job.Number}: translation queue full; segment not submitted.");
                            }
                        }catch(Exception ex) when(!Token.IsCancellationRequested&&
                            (ex is HttpRequestException or OperationCanceledException or IOException)){
                            Console.Error.WriteLine("Whisper turn failed ("+ex.GetType().Name+"); continuing with the next turn.");
                            RecordGap("whisper_provider_failure");
                            try{await asr.CancelSegmentAsync(id,CancellationToken.None);}catch{}
                        }
                    }
                }finally{Array.Clear(pcm);}
            }
            await pipeline.StartListeningAsync(Token);
            try{
                uint expected=0;
                await foreach(var f in isolated.ReadAllAsync(Token)){
                    if(f.Offset!=expected){
                        await pipeline.CancelListeningAsync(Token);
                        await pipeline.StartListeningAsync(Token);
                        captured=null;
                        Console.Error.WriteLine("Whisper resumed after a PCM coverage gap; partial utterance reset.");
                    }
                    expected=checked(f.Offset+f.Frames);
                    if(f.Pcm.Length!=(int)f.Frames*2)throw new InvalidDataException("Separator frame geometry.");
                    audioEnd=expected;
                    await pipeline.PushAudioAsync(new PcmAudioChunk{Buffer=f.Pcm,BytesRecorded=f.Pcm.Length,Format=format,
                        CapturedAt=sourceStart.AddSeconds(f.Offset/(double)SurfaceWire.AudioRate),Source="roots-wasapi"},Token);
                    if(captured is { } segment){
                        captured=null;
                        await TranscribeAsync(segment,audioEnd);
                    }
                }
            }finally{await pipeline.CancelListeningAsync(CancellationToken.None);}
        }


        // Optional speaker inference runs on its own queue and cannot
        // interrupt ordinary translation. Batch 250 ms to reduce pipe overhead.
        private async Task DiscoverAsync(SpeakerWorker worker,SpeakerTracks tracks,SpeakerNeuralReadings? neural){
            const int batchFrames=SurfaceWire.AudioRate/4;
            var batch=new byte[(batchFrames+SurfaceWire.MaxAudioFrames)*2];
            int used=0,quietFrames=0;
            uint expected=0,first=0,baseOffset=0,preRollFirst=0;
            long lastReport=0,streamGeneration=0;
            int assumedSlot=0;
            string? assumedTrack=null;
            bool active=false,needsReset=false;
            byte[]? preRoll=null;
            void ClearPreRoll(){
                if(preRoll!=null)Array.Clear(preRoll);
                preRoll=null;
            }
            void Observe(IReadOnlyList<SpeakerRegion> results){
                foreach(var region in results){
                    try{
                        string? track=tracks.Observe(region,sourceStart.AddSeconds((baseOffset+region.First*3)/(double)SurfaceWire.AudioRate));
                        long channel=region.Slot>0?streamGeneration*16+region.Slot:0;
                        long regionFirst=baseOffset+region.First*3,regionEnd=baseOffset+region.End*3;
                        speakerTimeline.Add(regionFirst,regionEnd,track,channel);
                        bool confirmed=tracks.IsConfirmed(region.Slot,track);
                        neural?.Observe(regionFirst,regionEnd,channel,confirmed?track:null,
                            region.Pcm,confirmed&&tracks.GetReady(track)!=null,track==null||confirmed,track);
                        if(region.Slot!=assumedSlot||track!=assumedTrack){
                            assumedSlot=region.Slot;assumedTrack=track;
                            if(options.TraceSpeech)Console.WriteLine($"Speaker turn: channel {assumedSlot}; track {TrackLabel(track)}; {(track==null?"unconfirmed":"matched")}; acoustic changes {region.DirtyFrames}.");
                        }
                        Interlocked.Increment(ref speakerRegions);
                    }finally{Array.Clear(region.Pcm);Array.Clear(region.Embedding);}
                }
            }
            async Task PushAsync(byte[] pcm,uint offset){
                var clock=Stopwatch.StartNew();
                var regions=await worker.PushAsync(pcm,offset-baseOffset,Token);
                Interlocked.Add(ref speakerInferenceMs,clock.ElapsedMilliseconds);
                Interlocked.Add(ref speakerFrames,pcm.Length/2);
                Observe(regions);
                // Native output is bounded by its region flush cadence;
                // this watermark tracks processed input, not asserted identity.
                Interlocked.Exchange(ref speakerProcessedThrough,offset+pcm.Length/2L);
                if(options.TraceSpeech&&speakerFrames-lastReport>=5L*SurfaceWire.AudioRate){
                    lastReport=speakerFrames;
                    Console.WriteLine($"Speaker discovery: analyzed {speakerFrames/(double)SurfaceWire.AudioRate:0.00}s; pending {speakerAudio.BufferedFrames/(double)SurfaceWire.AudioRate:0.00}s; inference {speakerInferenceMs} ms; regions {speakerRegions}.");
                }
            }
            async Task SendAsync(){
                if(used==0)return;
                var pcm=batch.AsSpan(0,used).ToArray();
                int frames=used/2;
                used=0;
                try{
                    bool signal=SpeakerActivity.HasSignal(pcm);
                    if(!active&&!signal){
                        // Keep only the most recent quiet batch, not a growing
                        // history. No neural calls while the source is idle.
                        ClearPreRoll();preRoll=pcm;preRollFirst=first;
                        Interlocked.Exchange(ref speakerProcessedThrough,first+frames);
                        return;
                    }
                    if(!active){
                        if(needsReset){await worker.ResetAsync(Token);tracks.ResetStream(discardSamples:false);}
                        baseOffset=preRoll!=null?preRollFirst:first;
                        streamGeneration++;assumedSlot=0;assumedTrack=null;
                        // The initial stream is also reset when starting at a
                        // nonzero source offset; native sample zero is relative.
                        active=true;needsReset=false;quietFrames=0;
                        if(preRoll!=null){
                            await PushAsync(preRoll,preRollFirst);
                            ClearPreRoll();
                        }
                        if(options.TraceSpeech)Console.WriteLine("Speaker discovery: audio activity resumed.");
                    }
                    await PushAsync(pcm,first);
                    quietFrames=signal?0:quietFrames+frames;
                    if(quietFrames>=SpeakerActivity.QuietHoldFrames){
                        var clock=Stopwatch.StartNew();
                        Observe(await worker.ParkAsync(Token));
                        Interlocked.Add(ref speakerInferenceMs,clock.ElapsedMilliseconds);
                        active=false;needsReset=true;quietFrames=0;
                        ClearPreRoll();
                        if(options.TraceSpeech)Console.WriteLine("Speaker discovery: idle; neural inference parked until audio activity.");
                    }
                }finally{
                    if(!ReferenceEquals(preRoll,pcm))Array.Clear(pcm);
                }
            }
            try{
                await foreach(var frame in speakerAudio.ReadAllAsync(Token)){
                    if(frame.Offset!=expected){
                        used=0;ClearPreRoll();tracks.ResetStream();
                        active=false;needsReset=true;quietFrames=0;
                        Console.WriteLine("Speaker discovery resumed at the next retained audio interval.");
                    }
                    expected=checked(frame.Offset+frame.Frames);
                    if(used==0)first=frame.Offset;
                    if(frame.Pcm.Length!=(int)frame.Frames*2||used+frame.Pcm.Length>batch.Length)
                        throw new InvalidDataException("Speaker input geometry.");
                    Buffer.BlockCopy(frame.Pcm,0,batch,used,frame.Pcm.Length);
                    used+=frame.Pcm.Length;
                    if(used>=batchFrames*2)await SendAsync();
                }
                if(!Token.IsCancellationRequested){
                    await SendAsync();
                    if(active)Observe(await worker.FinishAsync(Token));
                }
            }catch(OperationCanceledException) when(Token.IsCancellationRequested){}
            catch(Exception ex) when(!Token.IsCancellationRequested){
                Interlocked.Exchange(ref speakerDisabled,1);
                Console.Error.WriteLine("Voice discovery unavailable for this session ("+ex.GetType().Name+"); ordinary translation continues with the configured voice.");
            }finally{
                ClearPreRoll();Array.Clear(batch);
                speakerAudio.Complete();speakerAudio.DiscardPending();
                await worker.DisposeAsync();
            }
        }

        private static string TrackLabel(string? track)=>track==null?"unknown":track[..Math.Min(track.Length,8)];
        private void ReportTranscript(TranscriptJob job){
            Console.WriteLine($"Speech segment {job.Number}: ASR {(job.End-job.Start).TotalMilliseconds:0} ms; {job.Text.Length} chars.");
            if(options.TraceSpeech&&options.Discover)Console.WriteLine($"Speech segment {job.Number}: source speaker {TrackLabel(job.TrackId)}.");
            if(options.TraceSpeech)Console.WriteLine($"Speech trace {job.Number} source: {JsonSerializer.Serialize(job.Text)}");
        }
        private string Id(TranscriptJob j)=>$"local:experience:speech:{run}:segment:{j.Number}";
        private void Commit(TranscriptJob j,string role,string text,string lang){
            if(tree==null)return;
            Token.ThrowIfCancellationRequested();
            if(!control.TryCommit(policyEpoch,()=>tree.Observe([new Observation("record.experience."+role,Id(j),text,lang,j.End.ToUnixTimeMilliseconds())])))
                throw new OperationCanceledException("Experience policy changed.",Token);
        }
        private void CommitOriginal(TranscriptJob j,string language){
            if(tree==null)return;
            Token.ThrowIfCancellationRequested();
            long end=j.End.ToUnixTimeMilliseconds();string id=Id(j);
            Observation Row(string role,string text,string lang="")=>new("record.experience."+role,id,text,lang,end);
            var rows=new[]{Row("body",j.Text,language),Row("kind","speech.segment"),Row("process",processName),
                Row("parent",$"local:experience:speech:{run}"),Row("origin","windows.wasapi.six-stars-whisper"),
                Row("interval",JsonSerializer.Serialize(new{version=1,startUtcMs=j.Start.ToUnixTimeMilliseconds(),endUtcMs=end,state="observed"})),
                Row("evidence",JsonSerializer.Serialize(new{version=1,processId=options.Pid,sourceScope=options.Pid==null?"system-playback":"process-tree",method=options.Raw?"raw-playback-mix":"inworld-estimated-dialogue",timing="capture-sample-interval",confidence=(double?)null}))};
            if(!control.TryCommit(policyEpoch,()=>tree.Observe(rows)))throw new OperationCanceledException("Experience policy changed.",Token);
        }
        private async Task TranslateAsync(ILanguageDetectionService detector,SurfaceTranslationSocket translation){
            await foreach(var j in transcripts.Reader.ReadAllAsync(Token)){
                string? source=null;
                try{
                    var d=await detector.DetectAsync(j.Text,Token);
                    if(d.Reliable&&d.Language!="und"&&SurfaceWire.LanguageValid(d.Language))source=d.Language;
                }catch(OperationCanceledException){throw;}catch(Exception){Console.Error.WriteLine("Speech language detection unavailable; use automatic source selection.");}
                if(source!=null)Commit(j,"language",source,"");
                if(source==options.Target||!j.Text.Any(char.IsLetter)){
                    Console.WriteLine($"Speech segment {j.Number}: no translation needed (source {source??"auto"}).");continue;
                }
                string translated;
                try{
                    using var deadline=CancellationTokenSource.CreateLinkedTokenSource(Token);
                    deadline.CancelAfter(TimeSpan.FromSeconds(12));
                    var result=await translation.RequestAsync(new SurfaceTextPacket(SurfaceWire.Observe,1,0,0,1,1,64,0,0,options.Target,j.Text),source,deadline.Token);
                    if(result.Kind!=SurfaceWire.Translated){
                        Console.WriteLine($"Speech segment {j.Number}: translation returned kind {result.Kind}; no voice queued.");continue;
                    }
                    translated=result.Text;
                    if(string.IsNullOrWhiteSpace(translated)||translated.Contains('\0'))continue;
                }catch(OperationCanceledException) when(Token.IsCancellationRequested){throw;}
                catch(Exception){Console.Error.WriteLine("Speech translation unavailable for one segment; original transcript retained.");continue;}
                Commit(j,"translation",translated,options.Target);
                Console.WriteLine($"Speech segment {j.Number}: translation {source??"auto"} -> {options.Target}; {translated.Length} chars.");
                if(options.TraceSpeech)Console.WriteLine($"Speech trace {j.Number} translation: {JsonSerializer.Serialize(translated)}");
                if(options.Interpret&&(Volatile.Read(ref speechDisabled)!=0||!voices.Writer.TryWrite(new(j,translated)))){
                    Interlocked.Increment(ref dropped);
                    Console.Error.WriteLine($"Speech segment {j.Number}: presentation unavailable or queue full; no voice queued.");
                }
            }
        }
        private async Task SpeakAsync(ForgeVoiceRenderer renderer,InterpretationOutput output,SpeakerTracks? tracks,SpeakerNeuralReadings? neural,CancellationToken voiceToken){
            VoicePreset? astral=neural==null?null:VoicePreset.TryNeuralPreset("astral");
            VoicePreset? elusiaa=neural==null?null:VoicePreset.TryNeuralPreset("elusiaa");
            try{
                await foreach(var job in voices.Reader.ReadAllAsync(voiceToken)){
                    // Accepted phrases remain ordered and are never cancelled merely
                    // because their source timestamp is old. Only stop/device failure
                    // or a genuine provider stall may interrupt a render.
                    using var deadline=CancellationTokenSource.CreateLinkedTokenSource(voiceToken);
                    deadline.CancelAfter(SpeechSetup.SpeechProviderStallMs);
                    // Snapshot the selection once at the phrase boundary.
                    // A pending Forge never delays already translated text.
                    string? track=job.Source.TrackId;
                    string reason=track!=null?"speaker turn binding":"no matched speaker evidence";
                    if(tracks!=null&&track==null){
                        long firstSourceFrame=Math.Max(0,(long)Math.Round((job.Source.Start-sourceStart).TotalSeconds*SurfaceWire.AudioRate));
                        long endSourceFrame=(long)Math.Round((job.Source.End-sourceStart).TotalSeconds*SurfaceWire.AudioRate);
                        var match=speakerTimeline.Explain(firstSourceFrame,endSourceFrame);
                        track=match.Track;reason=match.Reason;
                    }
                    var discovered=tracks?.GetReady(track);
                    long readingFirst=Math.Max(0,(long)Math.Round((job.Source.Start-sourceStart).TotalSeconds*SurfaceWire.AudioRate));
                    long readingEnd=(long)Math.Round((job.Source.End-sourceStart).TotalSeconds*SurfaceWire.AudioRate);
                    VoiceReading? reading=null;
                    if(discovered==null&&neural!=null){
                        // Only a matching in-flight reading gets a short
                        // render grace. Never wait for voice design or delay ASR.
                        reading=await neural.GetForRenderAsync(track,readingFirst,readingEnd,voiceToken);
                        discovered=tracks?.GetReady(track); // Forge may have completed during the grace
                    }
                    VoicePreset preset=VoicePreset.Select(discovered,reading,astral,elusiaa,options.Voice!);
                    if(options.TraceSpeech&&tracks!=null){
                        string selection=discovered!=null?$"discovered synthetic Star {TrackLabel(track)}":
                            reading is { } r?$"neural fallback {r.Presentation} ({r.Score:0.00})":
                            $"fallback preset ({(track==null?reason:"track "+TrackLabel(track)+" not ready")})";
                        Console.WriteLine($"Speech segment {job.Source.Number}: voice {selection} ({preset.Actor}/{preset.VoiceId}).");
                    }
                    var req=new ForgeServiceRequest{
                        Operation=ForgeOperations.VoiceRender,Actor=ForgeActorReference.ForStar(preset.Actor),
                        Input=new Dictionary<string,string>{{"text",job.Text},{"language",options.Target}}
                    };
                    var timer=Stopwatch.StartNew();long frames=0,first=-1,deviceWaitMs=0;
                    uint nextOrdinal=0;
                    bool ended=false;
                    Exception? outputFailure=null;
                    try{
                        await renderer.WithPreset(preset).RenderAsync(req,epoch,job.Source.Number,p=>{
                            deadline.CancelAfter(SpeechSetup.SpeechProviderStallMs);
                            if(p.Kind==SurfaceWire.Pcm&&first<0)first=timer.ElapsedMilliseconds;
                            long before=timer.ElapsedMilliseconds;
                            try{output.Submit(p,deadline.Token);}
                            catch(Exception ex){outputFailure=ex;throw;}
                            deviceWaitMs+=timer.ElapsedMilliseconds-before;
                            if(p.Kind==SurfaceWire.Pcm){frames+=p.Frames;nextOrdinal=p.Ordinal+1;}
                            else if(p.Kind==SurfaceWire.End)ended=true;
                            deadline.CancelAfter(SpeechSetup.SpeechProviderStallMs);
                        },deadline.Token);
                    }catch(Exception ex) when(!voiceToken.IsCancellationRequested&&output.Failure==null&&
                        (outputFailure==null||outputFailure is OperationCanceledException)&&
                        (ex is IOException or HttpRequestException or OperationCanceledException or TimeoutException)){
                        // Close only the incomplete phrase. The output queue
                        // keeps every accepted PCM frame and later phrases.
                        if(nextOrdinal>0&&!ended)
                            output.Submit(new(SurfaceWire.End,epoch,job.Source.Number,nextOrdinal,0,0,0,[]),voiceToken);
                        Interlocked.Increment(ref dropped);
                        Interlocked.Exchange(ref lastRenderBoundary,output.SubmittedFrames);
                        Console.Error.WriteLine($"Speech segment {job.Source.Number}: TTS stalled or failed ({ex.GetType().Name}); preserving accepted audio and continuing.");
                        continue;
                    }
                    Interlocked.Exchange(ref lastRenderBoundary,output.SubmittedFrames);
                    Interlocked.Increment(ref rendered);
                    double durationMs=frames*1000.0/SurfaceWire.AudioRate;
                    // Aggregate performance only, not captured text or audio.
                    Console.WriteLine($"Speech render {job.Source.Number}: {job.Text.Length} chars; first PCM {first} ms; queued PCM {durationMs:0} ms; generation {timer.ElapsedMilliseconds} ms; device backpressure {deviceWaitMs} ms; device received {output.DeliveredFrames*1000.0/SurfaceWire.AudioRate:0}/{output.SubmittedFrames*1000.0/SurfaceWire.AudioRate:0} ms cumulative.");
                }
            }catch(Exception ex) when(!Token.IsCancellationRequested){
                Interlocked.Exchange(ref speechDisabled,1);
                var deviceFailure=output.Failure;
                output.Disable();
                // Preserve the actual asynchronous device error instead of
                // reporting its cancellation of the waiting speech worker.
                if(!options.Record){
                    if(deviceFailure!=null)throw deviceFailure;
                    throw;
                }
                while(voices.Reader.TryRead(out _))Interlocked.Increment(ref dropped);
                Console.Error.WriteLine("Speech presentation disabled ("+(deviceFailure?.Message??ex.GetType().Name)+"); private transcription and translation continue.");
                await Task.Delay(Timeout.Infinite,Token);
            }
        }
    }
}
