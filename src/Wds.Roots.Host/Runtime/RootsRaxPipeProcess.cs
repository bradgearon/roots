using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Threading.Channels;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host.Runtime;

// The same native owner and line protocol used by roots.exe run.
// No HTTP model server, Python adapter, or console presentation parser.
internal sealed class RootsRaxPipeProcess:IAsyncDisposable
{
    const int DefaultContext=8192;
    readonly int context;
    bool historyProbe,actionStop;
    const string Selection="gpu@auto+elastic+workers";
    readonly Process child;
    readonly ChildProcessJob job;
    readonly Action<string> log;
    readonly Action<string> output;
    readonly Channel<string> records=Channel.CreateUnbounded<string>(
        new UnboundedChannelOptions{SingleReader=true,SingleWriter=true});
    readonly Task stdout,stderr;
    sealed record Turn(string role,string content);
    readonly List<Turn> history=[];
    static readonly JsonSerializerOptions HistoryJson=new(){Encoder=System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping};
    readonly string attention;
    int lastContextTokens;
    bool generating,broken;
    string? nativeFailure;
    int disposed;

    RootsRaxPipeProcess(Process child,ChildProcessJob job,Action<string> log,Action<string> output,string attention,int context)
    {
        this.child=child;this.job=job;this.log=log;this.output=output;this.attention=attention;this.context=context;
        stdout=DrainStdoutAsync();stderr=DrainStderrAsync();
    }

    static string HostName=>OperatingSystem.IsWindows()?"roots-rax-host.exe":"roots-rax-host";
    internal static bool IsHost(string? path)=>!string.IsNullOrWhiteSpace(path)&&
        Path.GetFileName(path).Equals(HostName,StringComparison.OrdinalIgnoreCase);
    static string? configuredHost;
    static string[] runtimeArguments=[];
    static string? configuredMemo;
    static string configuredAttention="stock";
    // Owner-process command line only; never accept arbitrary model-generated
    // switches or transport options. The native host validates all values.
    internal static void ConfigureCommandLine(string[] args)
    {
        var output=new List<string>();
        var valueFlags=new HashSet<string>(StringComparer.Ordinal){
            "--attention","--routed-prefill-width","--mesh-tma-mma","--segment-memo-mib",
            "--operation-memo-mib","--partial-memo-mib","--prompt-memo-mib","--persist-dir","--persist-archive","--reuse-archive","--rax-host"
        };
        var switches=new HashSet<string>(StringComparer.Ordinal){
            "--async-operation-restore","--no-async-operation-restore","--kv-index","--kv-canonical",
            "--mesh-tma","--mesh-trace","--mesh-residency","--no-mesh-residency","--accept-cache-upgrade"
        };
        for(int i=0;i<args.Length;i++){
            string raw=args[i];int eq=raw.IndexOf('=');string key=eq<0?raw:raw[..eq];
            if(valueFlags.Contains(key)){
                string value=eq>=0?raw[(eq+1)..]:++i<args.Length?args[i]:throw new ArgumentException("Missing value for "+key);
                if(string.IsNullOrWhiteSpace(value))throw new ArgumentException("Missing value for "+key);
                if(key=="--rax-host"){configuredHost=value;continue;}
                if(key=="--attention")configuredAttention=value;
                if(key=="--operation-memo-mib")configuredMemo=value;
                output.Add(key);output.Add(value);
            }else if(switches.Contains(key)){
                if(eq>=0)throw new ArgumentException("Flag takes no value: "+key);
                output.Add(key);
            }
        }
        runtimeArguments=output.ToArray();
    }
    internal static string ResolveHost(string? rootsExecutable=null)
    {
        string name=HostName;
        string? configured=configuredHost;
        if(!string.IsNullOrWhiteSpace(configured)){
            string path=Path.GetFullPath(configured);
            if(!File.Exists(path)||!Path.GetFileName(path).Equals(name,StringComparison.OrdinalIgnoreCase))
                throw new FileNotFoundException("--rax-host must identify the native RAX host.",path);
            return path;
        }
        // The resolved Roots build and its native host must stay together.
        string sibling=Path.Combine(Path.GetDirectoryName(Path.GetFullPath(rootsExecutable??RootsRuntimeExecutable.Resolve()))!,name);
        if(File.Exists(sibling))return sibling;
        throw new FileNotFoundException("Build roots-rax-host alongside roots.exe or set --rax-host.",sibling);
    }

    // Owner-local setting only. Remote requests and the model cannot change native capacity.
    internal static int ReadContextCapacity(string path)
    {
        if(!File.Exists(path))return DefaultContext;
        if(new FileInfo(path).Length>4096)throw new InvalidDataException("Lotus programming settings extent.");
        using var document=JsonDocument.Parse(File.ReadAllBytes(path));
        if(!document.RootElement.TryGetProperty("contextCapacity",out var value))return DefaultContext;
        if(!value.TryGetInt32(out int context)||context is <2048 or >32768)
            throw new InvalidDataException("Set contextCapacity to a supported integer between 2048 and 32768.");
        return context;
    }

    internal static string? ReadAttentionPolicy(string path)
    {
        if(!File.Exists(path))return null;
        if(new FileInfo(path).Length>4096)throw new InvalidDataException("Lotus programming settings extent.");
        using var document=JsonDocument.Parse(File.ReadAllBytes(path));
        if(!document.RootElement.TryGetProperty("attentionPolicy",out var value))return null;
        string? policy=value.ValueKind==JsonValueKind.String?value.GetString():null;
        if(policy is not ("stock" or "recursive" or "mesh"))
            throw new InvalidDataException("attentionPolicy must be stock, recursive or mesh.");
        return policy;
    }

    internal static async Task<RootsRaxPipeProcess> StartAsync(string executable,string model,
        Action<string> log,Action<string> output,CancellationToken ct,int context=DefaultContext,string? attentionPolicy=null)
    {
        if(context is <2048 or >32768)throw new ArgumentOutOfRangeException(nameof(context));
        ct.ThrowIfCancellationRequested();
        if(!IsHost(executable)||!File.Exists(executable))
            throw new FileNotFoundException("Native RAX host missing.",executable);
        if(!File.Exists(model)||!ProgrammingModel.SupportedPath(model))
            throw new FileNotFoundException("Local GGUF or RootsMap model missing or unsupported.",model);
        var start=new ProcessStartInfo(executable){
            WorkingDirectory=Directory.GetCurrentDirectory(),
            UseShellExecute=false,CreateNoWindow=true,
            RedirectStandardInput=true,RedirectStandardOutput=true,RedirectStandardError=true,
            StandardInputEncoding=new UTF8Encoding(false),
            StandardOutputEncoding=Encoding.UTF8,StandardErrorEncoding=Encoding.UTF8
        };
        // Match roots.exe run --elastic-kv --context 8192 defaults.
<<<<<<< HEAD
        foreach(string arg in new[]{Path.GetFullPath(model),"30",context.ToString(CultureInfo.InvariantCulture),"20","24",Selection})start.ArgumentList.Add(arg);
        start.Environment["ROOTS_RAX_KV_VMM"]="1";
        // Lotus defaults to mesh, unless the owner explicitly selects a
        // different policy. Do not force an incompatible numerical archive.
        start.Environment.Remove("ROOTS_RAX_SKIP_CHAT_PROBE");
        string? Env(string name)=>start.Environment.TryGetValue(name,out var value)?value:null;
        string? inherited=Env("ROOTS_RAX_ATTENTION");
        string attention=attentionPolicy??(string.IsNullOrEmpty(inherited)?"mesh":inherited);
        start.Environment["ROOTS_RAX_ATTENTION"]=attention;
        if(attention is not ("stock" or "recursive" or "mesh"))
            throw new ArgumentException("Attention policy must be stock, recursive or mesh.");
        log("Lotus attention selection: "+attention+" · source="+(attentionPolicy!=null?"owner-settings":!string.IsNullOrEmpty(inherited)?"inherited":"lotus-default"));
        // Match the current native CLI: never manufacture a fixed memo
        // budget. The native owner resolves archive geometry and RAM
        // headroom. Preserve explicit settings, including zero opt-outs.
        string? memoBudget=Env("ROOTS_RAX_OPERATION_MEMO_MIB");
=======
        foreach(string arg in new[]{Path.GetFullPath(model),"30","8192","20","24",Selection})start.ArgumentList.Add(arg);
        start.ArgumentList.Add("--elastic-kv");
        foreach(var argument in runtimeArguments)start.ArgumentList.Add(argument);
        string attention=configuredAttention;
        string? memoBudget=configuredMemo;
>>>>>>> 24b4682ab200a43be762cfabf10fc8d36224621b
        log("Native pipe launch: "+executable+" "+string.Join(" ",start.ArgumentList));
        log("Working directory: "+start.WorkingDirectory+" · stdin/stdout protocol, no model HTTP listener.");
        log("Model cache config: "+Path.GetFullPath(model)+".conf · resolved by native host; not overridden by Lotus.");
        log("Interactive CLI parity: roots run --model \""+model+"\" --interactive --elastic-kv --context "+context+" --attention "+attention);
        log("Effective native policy: attention="+attention+" elastic_kv=1 operation_memo_mib="+
            (memoBudget??"native-default")+
            " memo_policy="+(memoBudget==null?"native-owned":"explicit-environment")+
            " adaptive_setting="+(Env("ROOTS_RAX_OPERATION_MEMO_ADAPTIVE")??"native-default")+
            " fixed_setting="+(Env("ROOTS_RAX_OPERATION_MEMO_FIXED")??"native-default")+
            " partial_memo_mib="+(Env("ROOTS_RAX_PARTIAL_MEMO_MIB")??"native-default")+
            " prompt_memo_mib="+(Env("ROOTS_RAX_PROMPT_MEMO_MIB")??"native-default")+
            " cross_layer_predict="+(Env("ROOTS_RAX_CROSS_LAYER_PREDICT")??"native-default")+
            " native_fusion="+(Env("ROOTS_RAX_NATIVE_FUSION")??"native-default")+
            " native_cache="+(Env("ROOTS_RAX_NATIVE_CACHE")??"native-default")+
            " archive_override="+(!string.IsNullOrEmpty(Env("ROOTS_RAX_PERSIST_ARCHIVE"))?"yes":"no"));
        var process=new Process{StartInfo=start};
        var owner=ChildProcessJob.Create();
        RootsRaxPipeProcess? session=null;
        try{
            if(!process.Start())throw new IOException("Could not start native RAX host.");
            owner.Attach(process);
            session=new(process,owner,log,output,attention,context);
            log("Native RAX PID "+process.Id+" · awaiting rax_api_ready.");
            var watch=Stopwatch.StartNew();
            var line=await session.ReceiveAsync(TimeSpan.FromMinutes(5),ct);
            if(!line.StartsWith("rax_api_ready ",StringComparison.Ordinal))
                throw new IOException("Native startup protocol: "+Summary(line));
            var status=Fields(line);
            log(Summary(line));
            // rax_api_ready announces a resident model, not a guarantee
            // that the current GPU free-memory sample meets the reserve.
            // roots.exe accepts this same pressure state: the native host
            // reconciles its elastic pool before the first real command.
            // Do not shut down a successfully loaded model/cache here.
            string readiness=Get(status,"status");
            if(readiness=="pressure")
                log("Native model and cache loaded under GPU pressure · free "+
                    Get(status,"gpu_free_bytes")+" bytes, reserve "+Get(status,"floor_bytes")+
                    " bytes · native runtime will reconcile the pool before the first request; no reload.");
            else if(readiness!="ready")
                throw new IOException("Unexpected native readiness state: "+readiness);
            if(Get(status,"version")!="1"||Get(status,"token_streaming")!="yes"||
                Get(status,"automatic_prediction_budget")!="yes"||
                Get(status,"chat_template_supported")!="yes"||Get(status,"chat_history")!="yes")
                throw new IOException("Native host lacks streaming/chat protocol capabilities. Rebuild roots-rax-host.");
            if(Number(status,"context_capacity")!=context)
                throw new IOException("Native host did not allocate the requested "+context+" context.");
            session.historyProbe=status.GetValueOrDefault("history_probe")=="yes";
            session.actionStop=status.GetValueOrDefault("lotus_action_stop")=="yes";
            log("Protocol action stop: "+(session.actionStop?"enabled":"native EOS compatibility mode"));
            log("Exact native history admission: "+(session.historyProbe?"enabled":"unavailable; conservative compatibility mode"));
            if(Get(status,"kv_owner")!="rax_vmm")
                throw new IOException("Elastic RAX KV unavailable: "+Get(status,"model_route")+" / "+Get(status,"kv_owner"));
            if(Get(status,"rax_attention_policy")!=attention)
                throw new IOException("Native attention policy differs from the interactive CLI configuration.");
            if(Get(status,"live_chat_kv")!="yes")
                throw new IOException("Native live-chat KV reuse is unavailable for this programming model.");
            if(Get(status,"model_route")=="paged_routed"){
                long bytes=Number(status,"operation_memo_bytes");
                bool explicitlyRequested=!string.IsNullOrEmpty(memoBudget)&&memoBudget!="0";
                if((explicitlyRequested||bytes>0)&&(Get(status,"operation_memo_qualified")!="yes"||bytes<=0))
                    throw new IOException("Requested RAX operation memo was not qualified.");
                log($"Native memo allocation: {bytes/1048576.0:F1} MiB · slots/projection {Get(status,"operation_memo_slots_per_tensor")} · restored {Get(status,"persistent_operation_records_restored")} · pressure limited {Get(status,"operation_memo_pressure_limited")}");
                if(bytes==0&&memoBudget!="0")log("Native owner did not enable an operation memo; inspect native configuration.");
            }
            log($"Ready in {watch.Elapsed.TotalSeconds:F1}s · native pipe · {context} context · {Get(status,"model_route")}"+
                (readiness=="pressure"?" · elastic pressure reconciliation pending":""));
            return session;
        }catch(Exception e){
            log("Native model startup failed: "+e.Message);
            if(session!=null){session.broken=true;await session.DisposeAsync();}
            else{
                try{if(!process.HasExited)process.Kill(entireProcessTree:true);}catch(InvalidOperationException){}
                finally{owner.Dispose();process.Dispose();}
            }
            throw;
        }
    }

    async Task DrainStdoutAsync()
    {
        Exception? failure=null;
        try{
            while(await child.StandardOutput.ReadLineAsync().ConfigureAwait(false) is {} line){
                if(line.StartsWith("rax_api_ready ",StringComparison.Ordinal)||
                    line.StartsWith("rax_api_result ",StringComparison.Ordinal)||
                    line.StartsWith("rax_api_delta ",StringComparison.Ordinal)||
                    line.StartsWith("rax_api_error ",StringComparison.Ordinal)||
                    line.StartsWith("rax_api_replanned ",StringComparison.Ordinal)||
                    line.StartsWith("rax_api_status ",StringComparison.Ordinal)||
                    line.StartsWith("rax_api_history_probe ",StringComparison.Ordinal)||
                    line.StartsWith("rax_api_progress ",StringComparison.Ordinal)){
                    if(Volatile.Read(ref disposed)==0)records.Writer.TryWrite(line);
                }else if(line.Length>0)Log("[stdout] "+line);
            }
        }catch(Exception e){failure=e;}
        finally{records.Writer.TryComplete(failure);}
    }

    async Task DrainStderrAsync()
    {
        try{
            while(await child.StandardError.ReadLineAsync().ConfigureAwait(false) is {} line){
                if(line.StartsWith("roots-rax-host:",StringComparison.Ordinal))
                    Volatile.Write(ref nativeFailure,line.Length>2000?line[..2000]:line);
                Log("[stderr] "+line);
            }
        }catch(IOException){}catch(ObjectDisposedException){}
    }

    void Log(string value){try{log(value);}catch(IOException){}catch(ObjectDisposedException){}}

    async Task<string> ReceiveAsync(TimeSpan idle,CancellationToken ct)
    {
        using var deadline=CancellationTokenSource.CreateLinkedTokenSource(ct);
        deadline.CancelAfter(idle);
        try{return await records.Reader.ReadAsync(deadline.Token);}
        catch(OperationCanceledException) when(!ct.IsCancellationRequested){
            throw new TimeoutException("Native RAX pipe stopped producing protocol records. Inspect runtime log.");
        }catch(ChannelClosedException e){
            try{await child.WaitForExitAsync(ct).WaitAsync(TimeSpan.FromSeconds(2),ct);}
            catch(TimeoutException){}
            try{await stderr.WaitAsync(TimeSpan.FromSeconds(2),ct);}catch(TimeoutException){}
            string code=child.HasExited?$"{child.ExitCode} (0x{unchecked((uint)child.ExitCode):X8})":"stdout closed";
            string? failure=Volatile.Read(ref nativeFailure);
            throw new IOException("Native RAX host stopped: "+code+(failure==null?"":" · "+failure),e);
        }
    }

    internal Task<(string Text,PoeticMetrics Metrics)> GenerateAsync(string prompt,int limit,CancellationToken ct)
        =>GenerateTurnAsync(prompt,prompt,limit,ct);
    internal async Task<(string Text,PoeticMetrics Metrics)> GenerateTurnAsync(string full,string delta,int limit,CancellationToken ct)
    {
        if(limit!=DevelopmentGenerationPolicy.UntilNaturalStop)throw new ArgumentException("Natural-stop generation required.");
        if(broken||generating||Volatile.Read(ref disposed)!=0)throw new InvalidOperationException("Native pipe is unavailable.");
        generating=true;
        try{
            // Canonical tokenization is owned by the native template. The
            // probe neither evaluates tokens nor mutates the live session.
            // Never allow native history eviction to silently drop the task.
            byte[] Encode()=>JsonSerializer.SerializeToUtf8Bytes(history,HistoryJson);
            int? admittedTokens=null;
            async Task<bool> Fits(byte[] bytes)
            {
                if(bytes.Length>65536)return false;
                if(!historyProbe)return true;
                await child.StandardInput.WriteLineAsync(("history_probe "+Convert.ToHexString(bytes).ToLowerInvariant()).AsMemory(),ct);
                await child.StandardInput.FlushAsync(ct);
                var line=await ReceiveAsync(TimeSpan.FromSeconds(15),ct);
                if(!line.StartsWith("rax_api_history_probe ",StringComparison.Ordinal))
                    throw new IOException("Unexpected native history admission: "+Summary(line));
                var fields=Fields(line);
                Log("History admission: "+Get(fields,"tokens")+"/"+context+" tokens · fits="+Get(fields,"fits"));
                bool fits=Get(fields,"fits")=="yes";
                admittedTokens=fits?checked((int)Number(fields,"tokens")):null;
                return fits;
            }
            bool legacyRebase=!historyProbe&&history.Count>0&&lastContextTokens+Encoding.UTF8.GetByteCount(delta)+1024>=context;
            history.Add(new("user",history.Count==0?full:delta));
            byte[] payload=Encode();
            if(legacyRebase||!await Fits(payload)){
                // The full snapshot carries current plan, file contracts
                // and pending work. Preserve the first complete exchange
                // when it fits; older history is not an exact KV suffix.
                // Native owns any numerical reuse after this boundary.
                var anchor=history.Take(history.Count>=3?2:0).ToArray();
                history.Clear();history.AddRange(anchor);history.Add(new("user",full));
                payload=Encode();
                if(!await Fits(payload)){
                    history.Clear();history.Add(new("user",full));payload=Encode();
                    if(!await Fits(payload))
                        throw new DevelopmentGenerationException("Current phase snapshot does not fit native context; narrow the task or increase context.");
                }
                Log("History compacted at "+(legacyRebase?"legacy estimate":historyProbe?"native token/wire boundary":"wire boundary")+"; authoritative phase snapshot retained; resident model/memo unchanged.");
            }
            Log($"Turn input: {Encoding.UTF8.GetByteCount(history[^1].content)} UTF-8 bytes · {history.Count} history messages.");
            var watch=Stopwatch.StartNew();
            output("\n\n── Native generation ──\n");
            await child.StandardInput.WriteLineAsync(((actionStop?"stream_history_action 0 ":"stream_history 0 ")+Convert.ToHexString(payload).ToLowerInvariant()).AsMemory(),ct);
            await child.StandardInput.FlushAsync(ct);
            using var streamed=new MemoryStream();
            var decoder=Encoding.UTF8.GetDecoder();
            var pending=new StringBuilder();
            long nextFlush=0;
            bool first=true;
            void Publish(bool force=false){
                if(pending.Length>0&&(force||watch.ElapsedMilliseconds>=nextFlush)){
                    output(pending.ToString());pending.Clear();nextFlush=watch.ElapsedMilliseconds+80;
                }
            }
            for(;;){
                var line=await ReceiveAsync(TimeSpan.FromMinutes(3),ct);
                if(line.StartsWith("rax_api_delta ",StringComparison.Ordinal)){
                    byte[] bytes=Unhex(Get(Fields(line),"content_hex"));
                    if(first){first=false;Log($"First token after {watch.Elapsed.TotalMilliseconds:F0} ms.");}
                    streamed.Write(bytes);
                    char[] chars=new char[bytes.Length+2];
                    int n=decoder.GetChars(bytes,0,bytes.Length,chars,0,false);
                    pending.Append(chars,0,n);Publish();continue;
                }
                if(line.StartsWith("rax_api_replanned ",StringComparison.Ordinal)||
                    line.StartsWith("rax_api_progress ",StringComparison.Ordinal)){Log(Summary(line));continue;}
                if(line.StartsWith("rax_api_error ",StringComparison.Ordinal)){
                    Publish(true);Log(Summary(line));
                    string code=Get(Fields(line),"code");
                    // Only a real command rejected by the native memory
                    // policy is a pressure failure. No synthetic requests,
                    // new model load, or cache reset for startup pressure.
                    if(code=="vram_pressure")
                        throw new DevelopmentGenerationException("Native RAX could not meet its GPU memory reserve after pool reconciliation. Release competing GPU allocations and retry.");
                    throw new DevelopmentGenerationException("Native RAX rejected request: "+code);
                }
                if(!line.StartsWith("rax_api_result ",StringComparison.Ordinal))
                    throw new IOException("Unexpected native RAX record: "+Summary(line));
                var result=Fields(line);
                char[] tail=new char[4];int tailCount=decoder.GetChars([],0,0,tail,0,true);pending.Append(tail,0,tailCount);Publish(true);
                byte[] final=Unhex(Get(result,"content_hex"));
                if(!streamed.ToArray().AsSpan().SequenceEqual(final))
                    throw new IOException("Native streamed content differs from final result; no file action accepted.");
                Log(Summary(line));
                if(Get(result,"rax_attention_policy")!=attention)
                    throw new IOException("Native completion changed the selected attention policy.");
                if(attention=="mesh"&&Number(result,"rax_kv_mesh_nodes")==0)
                    Log("Mesh warning: policy=mesh but no mesh nodes executed; inspect native attention fallback counters.");
                if(Get(result,"stopped")!="yes")
                    throw new DevelopmentGenerationException("Native RAX did not reach natural stop; increase context or narrow the task.");
                int promptTokens=checked((int)Number(result,"prompt_tokens"));
                if(admittedTokens is int expected&&promptTokens!=expected)
                    throw new IOException("Native history changed after exact admission; refusing action.");
                int generated=checked((int)Number(result,"generated"));
                int reused=checked((int)Number(result,"prefill_tokens_reused"));
                if(promptTokens<=0||generated<0||promptTokens+generated>context||reused<0||reused>promptTokens)
                    throw new IOException("Invalid native completion token accounting.");
                string text=Encoding.UTF8.GetString(final);
                if(string.IsNullOrWhiteSpace(text))throw new DevelopmentGenerationException("Native RAX produced no action.");
                history.Add(new("assistant",text));
                lastContextTokens=promptTokens+generated;
                long Counter(string name)=>result.ContainsKey(name)?Number(result,name):0;
                long slots=Counter("expert_slots"),memoSlots=Counter("expert_memo_slots");
                double gpuHit=slots>memoSlots?100.0*Counter("expert_gpu_slots")/(slots-memoSlots):0;
                Log($"CLI metrics: {Real(result,"tokens_per_second"):F1} tok/s · new prefill {promptTokens-reused} tokens / {Real(result,"prefill_ms"):F0} ms · GPU expert hits {gpuHit:F1}% · operation memo {Counter("operation_memo_hits")}/{Counter("operation_memo_lookups")} · attention {attention}");
                Log($"KV/cache metrics: live_chat={Counter("live_chat_reused")} · restored_op_hits={Counter("restored_operation_hits")} · prior_turn_op_hits={Counter("prior_turn_hits")} · memo_overwrites={Counter("operation_overwrites")} · prefill={promptTokens-reused} new tokens · total_ms={watch.Elapsed.TotalMilliseconds:F0}");
                if(history.Count>2&&reused==0)Log("KV reuse warning: native prefix was not retained (template change, context compaction or resource replan).");
                output($"\n\n[{Real(result,"tokens_per_second"):F1} tok/s · {generated} tokens · KV reused {reused}/{promptTokens} · mesh nodes {Number(result,"rax_kv_mesh_nodes")}]\n");
                return(text,new PoeticMetrics(reused,promptTokens,generated,Real(result,"prefill_ms"),Real(result,"decode_ms")));
            }
        }catch{broken=true;throw;}
        finally{generating=false;}
    }

    internal static Dictionary<string,string> Fields(string line)
    {
        var values=new Dictionary<string,string>(StringComparer.Ordinal);
        foreach(string field in line.Split(' ',StringSplitOptions.RemoveEmptyEntries).Skip(1)){
            int split=field.IndexOf('=');
            if(split>0)values[field[..split]]=field[(split+1)..];
        }
        return values;
    }
    static string Get(Dictionary<string,string> data,string name)=>data.GetValueOrDefault(name,"");
    static long Number(Dictionary<string,string> data,string name)=>long.TryParse(Get(data,name),NumberStyles.Integer,CultureInfo.InvariantCulture,out long v)?v:
        throw new IOException("Missing or invalid native counter: "+name);
    static double Real(Dictionary<string,string> data,string name)=>double.TryParse(Get(data,name),NumberStyles.Float,CultureInfo.InvariantCulture,out double v)&&double.IsFinite(v)?v:0;
    static byte[] Unhex(string hex)=>hex=="-"?[]:Convert.FromHexString(hex);
    static string Summary(string line)=>string.Join(" ",line.Split(' ',StringSplitOptions.RemoveEmptyEntries)
        .Where(s=>!s.StartsWith("content_hex=",StringComparison.Ordinal)&&!s.StartsWith("tokens=",StringComparison.Ordinal)&&!s.StartsWith("prompt_hex=",StringComparison.Ordinal)));

    public async ValueTask DisposeAsync()
    {
        if(Interlocked.Exchange(ref disposed,1)!=0)return;
        try{
            if(!child.HasExited){
                if(!broken&&!generating){
                    using var quit=new CancellationTokenSource(TimeSpan.FromSeconds(2));
                    try{await child.StandardInput.WriteLineAsync("quit".AsMemory(),quit.Token);await child.StandardInput.FlushAsync(quit.Token);}
                    catch(IOException){}catch(OperationCanceledException){}
                }
                try{child.StandardInput.Close();}catch(IOException){}
                try{await child.WaitForExitAsync().WaitAsync(TimeSpan.FromSeconds(broken?2:15));}
                catch(TimeoutException){if(!child.HasExited)child.Kill(entireProcessTree:true);}
            }
        }finally{
            job.Dispose();
            try{await Task.WhenAll(stdout,stderr).WaitAsync(TimeSpan.FromSeconds(5));}catch(TimeoutException){}
            finally{child.Dispose();}
        }
    }
}
