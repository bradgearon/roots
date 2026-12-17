using System.Diagnostics;
using System.Globalization;
using System.Net.Http.Json;
using System.Security.Cryptography;
using System.Text.Json;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host.Runtime;

// One Roots-owned resident model, not a separately provisioned llama-server.
// The current serve command owns the HTTP adapter and the native RAX model worker.
internal sealed class RootsServeProcess : IAsyncDisposable
{
    readonly ManagedModelProcess process;
    readonly HttpClient http;
    RootsServeProcess(ManagedModelProcess process,HttpClient http){this.process=process;this.http=http;}

    internal static ProcessStartInfo StartInfo(string executable,string repository,string model,int port,int context,
        string promptMode,string? alias=null,string? key=null)
    {
        if(!RootsRuntimeExecutable.IsRoots(executable)||!File.Exists(executable))
            throw new FileNotFoundException("Roots runtime executable missing.",executable);
        if(!File.Exists(model))throw new FileNotFoundException("Local model missing.",model);
        var start=new ProcessStartInfo(executable){WorkingDirectory=repository};
        foreach(string argument in new[]{"serve","--model",model,"--port",port.ToString(CultureInfo.InvariantCulture),
            "--context",context.ToString(CultureInfo.InvariantCulture),"--prompt-mode",promptMode,
            "--gpu-layers","99","--elastic-kv","--verbose","--auth",key==null?"none":"key"})
            start.ArgumentList.Add(argument);
        start.Environment["PYTHONUNBUFFERED"]="1";
        start.Environment["ROOTS_NO_PROGRESS"]="1";
        start.Environment.Remove("ROOTS_RESIDENT_API_KEY");
        start.Environment.Remove("ROOTS_MODEL_ALIAS");
        if(key!=null)start.Environment["ROOTS_RESIDENT_API_KEY"]=key;
        if(alias!=null)start.Environment["ROOTS_MODEL_ALIAS"]=alias;
        return start;
    }

    internal static async Task<RootsServeProcess> StartProgrammingAsync(string executable,string model,
        Action<string> log,CancellationToken ct)
    {
        const int port=18084;
        RuntimePort.EnsureAvailable(port);
        string key=Convert.ToHexString(RandomNumberGenerator.GetBytes(32));
        var start=StartInfo(executable,Directory.GetCurrentDirectory(),model,port,8192,"chat",key:key);
        log("Launching executable: "+start.FileName+" "+string.Join(" ",start.ArgumentList));
        log("Working directory: "+start.WorkingDirectory);
        var process=ManagedModelProcess.Start(start,log,"Roots Programming Lotus");
        log("Roots CLI started · PID "+process.ProcessId+" · waiting for loopback API on "+port);
        var http=new HttpClient(new HttpClientHandler{UseProxy=false,AllowAutoRedirect=false}){
            BaseAddress=new Uri($"http://127.0.0.1:{port}/"),Timeout=Timeout.InfiniteTimeSpan};
        http.DefaultRequestHeaders.Authorization=new System.Net.Http.Headers.AuthenticationHeaderValue("Bearer",key);
        var elapsed=Stopwatch.StartNew();
        long nextReport=0;
        string previousProbe="";
        void Report(string detail){
            if(detail!=previousProbe||elapsed.ElapsedMilliseconds>=nextReport){
                log("Readiness "+elapsed.Elapsed.TotalSeconds.ToString("F1",CultureInfo.InvariantCulture)+"s: "+detail);
                previousProbe=detail;nextReport=elapsed.ElapsedMilliseconds+5000;
            }
        }
        try{
            await process.WaitUntilReadyAsync(async token=>{
                using var probe=CancellationTokenSource.CreateLinkedTokenSource(token);
                probe.CancelAfter(TimeSpan.FromSeconds(20));
                try{
                    using var response=await http.GetAsync("health",probe.Token);
                    if(!response.IsSuccessStatusCode){Report("HTTP "+(int)response.StatusCode);return false;}
                    using var doc=JsonDocument.Parse(await response.Content.ReadAsStringAsync(probe.Token));
                    bool ready=doc.RootElement.TryGetProperty("backend",out var backend)&&backend.GetString()=="rax"&&
                        doc.RootElement.TryGetProperty("status",out var status)&&status.GetString()=="ready";
                    Report(ready?"native model ready":"health response not ready: "+doc.RootElement.GetRawText());
                    return ready;
                }catch(HttpRequestException e){Report("waiting for HTTP: "+e.HttpRequestError);return false;}
                catch(OperationCanceledException) when(!token.IsCancellationRequested){Report("HTTP probe timed out; native process still running");return false;}
            },TimeSpan.FromMinutes(5),ct);
            return new(process,http);
        }catch(Exception e){log("Model startup stopped: "+e);http.Dispose();await process.DisposeAsync();throw;}
    }

    internal async Task<(string Text,PoeticMetrics Metrics)> GenerateAsync(string prompt,int limit,CancellationToken ct)
    {
        if(limit!=DevelopmentGenerationPolicy.UntilNaturalStop)
            throw new ArgumentException("Programming Lotus requires natural-stop generation.");
        await process.ThrowIfExitedAsync();
        using var request=new HttpRequestMessage(HttpMethod.Post,"completion"){
            Content=JsonContent.Create(new{prompt,prompt_mode="chat",n_predict=-1,temperature=0,stream=true})};
        using var response=await http.SendAsync(request,HttpCompletionOption.ResponseHeadersRead,ct);
        if(!response.IsSuccessStatusCode)throw new IOException("Roots completion HTTP "+(int)response.StatusCode+": "+await response.Content.ReadAsStringAsync(ct));
        using var reader=new StreamReader(await response.Content.ReadAsStreamAsync(ct));
        var content=new System.Text.StringBuilder();
        JsonElement result=default;
        bool done=false;
        while(await reader.ReadLineAsync(ct) is {} line){
            if(!line.StartsWith("data: ",StringComparison.Ordinal))continue;
            string payload=line[6..];
            if(payload=="[DONE]"){done=true;break;}
            using var doc=JsonDocument.Parse(payload);
            var frame=doc.RootElement;
            if(frame.TryGetProperty("error",out var error))throw new IOException("Roots completion: "+error.GetString());
            if(frame.TryGetProperty("content",out var delta))content.Append(delta.GetString());
            if(frame.TryGetProperty("stop",out var stop)&&stop.ValueKind==JsonValueKind.True)result=frame.Clone();
        }
        if(!done||result.ValueKind==JsonValueKind.Undefined||
            !result.TryGetProperty("stopped_on_eos",out var eos)||eos.ValueKind!=JsonValueKind.True)
            throw new DevelopmentGenerationException("Roots did not report a complete natural stop. Increase context or narrow the task.");
        string text=content.ToString();
        if(string.IsNullOrWhiteSpace(text))throw new DevelopmentGenerationException("Roots produced an empty response.");
        int Number(string name)=>result.TryGetProperty(name,out var value)&&value.TryGetInt32(out int n)?n:0;
        double Timing(string name)=>result.TryGetProperty("telemetry",out var data)&&data.TryGetProperty(name,out var value)&&value.TryGetDouble(out double n)?n:0;
        return(text,new PoeticMetrics(0,Number("tokens_evaluated"),Number("tokens_predicted"),Timing("prefill_ms"),Timing("decode_ms")));
    }

    public async ValueTask DisposeAsync(){http.Dispose();await process.DisposeAsync();}
}
