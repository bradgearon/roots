using System.Diagnostics;
using System.Text.Json;
using Wds.Roots.Host;
using Wds.Roots.Host.Runtime;
using Wds.Roots.Api.Lotus;

RootsRaxPipeProcess.ConfigureCommandLine(args);

if (args.Length > 0 && args[0] is ("--optimized-model" or "--model-plan")) return await OptimizedModelHost.RunAsync(args);

if (args.Contains("--lotus-node")) return await LotusNodeHost.RunAsync(args);

if (args.Contains("--intelligence")) return await IntelligenceHost.RunAsync(args);
// Voice Forge is available by default; explicit opt-out remains available.
if (args.Contains("--no-voice-forge")) Environment.SetEnvironmentVariable("ROOTS_VOICE_FORGE_ENABLED", "0");

var root = Directory.GetCurrentDirectory();
using var quit = new CancellationTokenSource();
using var shutdownControl = new ConsoleShutdown(quit, "Roots host", TimeSpan.FromSeconds(22));
if(args.Contains("--tray-owned")){
    // The desktop tray owns this host. EOF also cancels if the tray crashes.
    _=Task.Run(async ()=>{
        try{
            await Console.In.ReadLineAsync();
            if(!quit.IsCancellationRequested){shutdownControl.BeginShutdown();await quit.CancelAsync();}
        }catch(ObjectDisposedException){}
    });
}
using var http = new HttpClient { Timeout = Timeout.InfiniteTimeSpan };
using var readiness = new HttpClient(new HttpClientHandler { AllowAutoRedirect = false, UseProxy = false })
{
    Timeout = TimeSpan.FromSeconds(20), MaxResponseContentBufferSize = 256 * 1024
};
bool external = args.Contains("--external-model");
bool lan = !args.Contains("--local-only");
string aiRoot = AiRuntimeRoot.Resolve();
using var supervisor = new ServiceSupervisor(root, aiRoot, http);
ManagedModelProcess? engine = null;
ManagedModelProcess? raxEngine = null;
DesktopRootsHost? roots = null;
LocalTranslationGateway? gateway = null;
ExternalNodeWorker? node = null;
HostInstanceLease? lease = null;
int exitCode = 0;
AstroProfile astroProfile = new("plamo-3-translate",null,"external-or-unknown","unknown",null,null,false);

try
{
    string local = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
    if (string.IsNullOrWhiteSpace(local)) local = Path.GetTempPath();
    lease = HostInstanceLease.Acquire(Path.Combine(local, "Roots", "desktop-host.lock"));
    if(args.Contains("--node")){
        if(!lan)throw new ArgumentException("--node cannot be combined with --local-only.");
        node=new ExternalNodeWorker(root,Path.Combine(local,"Roots"),quit.Token);
    }

    // Reject existing listeners before provisioning or allocating another model.
    // Never adopt or kill another application merely because it uses this port.
    if (!external) RuntimePort.EnsureAvailable(8081);
    RuntimePort.EnsureAvailable(8224, includeIPv6: true);
    if (lan) RuntimePort.EnsureAvailable(8223, allAddresses: true);

    // The admin API must be reachable independently of translation model
    // provisioning, native health probes and optional model workers.
    roots = DesktopRootsHost.TryOpen(root,lan);
    if (roots != null) Console.WriteLine($"Roots Tree DLL owner: host PID {Environment.ProcessId}.");
    astroProfile=astroProfile with {BackendSlots=1,ContextSize=8192};
    gateway = new LocalTranslationGateway(8223, PLaMoReadiness.BaseUrl + "/v1/completions", lan, roots, astroProfile);
    await gateway.StartAsync(quit.Token);
    Console.WriteLine("Roots local administration ready: "+LotusNodeInstance.AdminBase);

    try{
    if (!external)
    {
        string executable=RootsRuntimeExecutable.Resolve(root);
        await supervisor.StartAsync(quit.Token,modelOnly:true);
        var manifest = JsonSerializer.Deserialize(
            await File.ReadAllTextAsync(Path.Combine(root, "config", "runtime.json"), quit.Token),
            RuntimeJson.Default.RuntimeConfig) ?? throw new InvalidDataException("Invalid runtime manifest.");
        var enabledModels = manifest.Models.Where(m => m.Enabled && m.Path.StartsWith("models/llm/", StringComparison.OrdinalIgnoreCase)).ToArray();
        if(enabledModels.Length!=1)throw new InvalidDataException("Enable exactly one translation model in config/runtime.json.");
        string model=EnginePackInstaller.Under(aiRoot,enabledModels[0].Path);
        // Native Roots currently owns one request stream. Do not pretend
        // that the legacy multi-slot llama-server settings still apply.
        int context=8192;
        if(int.TryParse(Environment.GetEnvironmentVariable("ROOTS_PLAMO_CONTEXT_PER_SLOT"),out int configured)&&configured>=1024&&configured<=131072)
            context=configured;
        if(int.TryParse(Environment.GetEnvironmentVariable("ROOTS_PLAMO_PARALLEL"),out int parallel)&&parallel>1)
            Console.WriteLine("Roots translation uses one resident owner; requests are serialized.");
        var start=RootsServeProcess.StartInfo(executable,root,model,8081,context,"raw",PLaMoReadiness.ModelAlias);
        start.Environment[AiRuntimeRoot.EnvironmentVariable]=aiRoot;
        astroProfile=new AstroProfile(enabledModels[0].Id,null,"roots-rax","unverified",null,null,false) with {ContextSize=context};
        Console.WriteLine($"Starting Roots translation: {model}");
        engine=ManagedModelProcess.Start(start,line=>{
            Console.WriteLine("[Roots translation] "+line);
            RootsDailyLog.Write("PLaMo",line);
        },"Roots translation");
        await engine.WaitUntilReadyAsync(async token=>{
            try{
                using var response=await readiness.GetAsync(PLaMoReadiness.BaseUrl+"/health",token);
                if(!response.IsSuccessStatusCode)return false;
                using var doc=JsonDocument.Parse(await response.Content.ReadAsStringAsync(token));
                return doc.RootElement.TryGetProperty("backend",out var backend)&&backend.GetString()=="rax"&&
                    doc.RootElement.TryGetProperty("status",out var status)&&status.GetString()=="ready";
            }catch(HttpRequestException){return false;}
            catch(TaskCanceledException) when(!token.IsCancellationRequested){return false;}
        },TimeSpan.FromMinutes(5),quit.Token);
    }
    else
    {
        Console.WriteLine($"Checking the external PLaMo server at {PLaMoReadiness.BaseUrl}; its process remains externally managed.");
        await PLaMoReadiness.WaitForExternalAsync(readiness, TimeSpan.FromMinutes(3), quit.Token);
    }

    Console.WriteLine(external ? "PLaMo ready; model alias verified." : "PLaMo ready.");
    // Ask the actual model server, rather than assuming client workers
    // correspond to model slots. Older builds may omit this property.
    try{
        using var props=await readiness.GetAsync(PLaMoReadiness.BaseUrl+"/props",quit.Token);
        if(props.IsSuccessStatusCode){
            using var json=JsonDocument.Parse(await props.Content.ReadAsStringAsync(quit.Token));
            if(json.RootElement.TryGetProperty("total_slots",out var slots)){
                if(slots.ValueKind==JsonValueKind.Number&&slots.TryGetInt32(out int actual)&&actual is >0 and <=256)astroProfile=astroProfile with{BackendSlots=actual};
                Console.WriteLine("PLaMo inference slots: "+slots.GetRawText());
            }
            else Console.WriteLine("PLaMo inference slot count not reported by server.");
        }
    }catch(Exception ex) when(!quit.IsCancellationRequested){
        Console.WriteLine("PLaMo inference slot diagnostics unavailable: "+ex.GetType().Name);
    }
    raxEngine = await RaxModelApi.StartConfiguredAsync(root, readiness, quit.Token);
    }catch(Exception error) when(!quit.IsCancellationRequested){
        // Keep the local programming/control API alive even if translation
        // cannot load. Its independent inference endpoint reports failure.
        Console.Error.WriteLine("Roots model startup failed; desktop administration remains available: "+error.Message);
        RootsDailyLog.Write("Host","Model startup failed",error);
        if(engine!=null){await engine.DisposeAsync();engine=null;}
        if(raxEngine!=null){await raxEngine.DisposeAsync();raxEngine=null;}
    }
    Task shutdown = Task.Delay(Timeout.Infinite, quit.Token);
    var ownedExitTasks = new List<Task> { shutdown };
    if (engine != null) ownedExitTasks.Add(engine.ExitTask);
    if (raxEngine != null) ownedExitTasks.Add(raxEngine.ExitTask);
    if (ownedExitTasks.Count > 1)
    {
        // An opted-in model service must not leave the host reporting
        // readiness after its owned child has exited.
        await Task.WhenAny(ownedExitTasks);
        if (!quit.IsCancellationRequested)
        {
            try{
                if (engine != null) await engine.ThrowIfExitedAsync();
                if (raxEngine != null) await raxEngine.ThrowIfExitedAsync();
            }catch(Exception error){
                Console.Error.WriteLine("Roots model exited; desktop administration remains available: "+error.Message);
                RootsDailyLog.Write("Host","Model exited",error);
            }
        }
    }
    await shutdown;
}
catch (OperationCanceledException) when (quit.IsCancellationRequested) { }
catch (Exception error)
{
    shutdownControl.BeginShutdown();
    exitCode = 1;
    Console.Error.WriteLine("Roots startup/runtime failed: " + error.Message);
    RootsDailyLog.Write("Host", "Startup/runtime failed", error);
    Console.Error.WriteLine("Details: " + RootsDailyLog.CurrentPath);
}
finally
{
    shutdownControl.BeginShutdown();
    try
    {
        // Close the owned model immediately, not AFTER a persistent client or
        // blocked inference request finishes draining the gateway.
        var stopping = quit.CancelAsync();
        var modelStop = engine == null ? Task.CompletedTask : engine.DisposeAsync().AsTask();
        var raxStop = raxEngine == null ? Task.CompletedTask : raxEngine.DisposeAsync().AsTask();
        var gatewayStop = gateway == null ? Task.CompletedTask : Task.Run(async () => await gateway.DisposeAsync());
        var nodeStop = node == null ? Task.CompletedTask : node.DisposeAsync().AsTask();
        try { await Task.WhenAll(stopping, modelStop, raxStop, gatewayStop,nodeStop).WaitAsync(TimeSpan.FromSeconds(12)); }
        catch (Exception e)
        {
            exitCode = 1;
            Console.Error.WriteLine("Roots compute shutdown: " + e.GetType().Name);
        }
        // The gateway must stop accepting Tree operations before releasing
        // the database. A host-owned receive has its own cancellation token.
        if (roots != null)
        {
            try
            {
                await Task.Run(async () => await roots.DisposeAsync()).WaitAsync(TimeSpan.FromSeconds(8));
                Console.WriteLine($"Roots host Tree handles disposed (PID {Environment.ProcessId}).");
            }
            catch (Exception e)
            {
                exitCode = 1;
                Console.Error.WriteLine("Roots Tree shutdown: " + e.GetType().Name);
            }
        }
    }
    finally
    {
        lease?.Dispose();
    }
    Console.WriteLine($"Roots host exiting (PID {Environment.ProcessId}; exit code {exitCode}).");
}
return exitCode;
