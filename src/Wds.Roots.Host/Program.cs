using System.Diagnostics;
using System.Text.Json;
using Wds.Roots.Host;
using Wds.Roots.Host.Runtime;

if (args.Length > 0 && args[0] is ("--optimized-model" or "--model-plan")) return await OptimizedModelHost.RunAsync(args);

if (args.Contains("--lotus-node")) return await LotusNodeHost.RunAsync(args);

if (args.Contains("--intelligence")) return await IntelligenceHost.RunAsync(args);
// Voice Forge is available by default; explicit opt-out remains available.
if (args.Contains("--no-voice-forge")) Environment.SetEnvironmentVariable("ROOTS_VOICE_FORGE_ENABLED", "0");

var root = Directory.GetCurrentDirectory();
using var quit = new CancellationTokenSource();
using var shutdownControl = new ConsoleShutdown(quit, "Roots host", TimeSpan.FromSeconds(22));
using var http = new HttpClient { Timeout = Timeout.InfiniteTimeSpan };
using var readiness = new HttpClient(new HttpClientHandler { AllowAutoRedirect = false, UseProxy = false })
{
    Timeout = TimeSpan.FromSeconds(3), MaxResponseContentBufferSize = 64 * 1024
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

    if (!external)
    {
        await supervisor.StartAsync(quit.Token);
        var manifest = JsonSerializer.Deserialize(
            await File.ReadAllTextAsync(Path.Combine(root, "config", "runtime.json"), quit.Token),
            RuntimeJson.Default.RuntimeConfig) ?? throw new InvalidDataException("Invalid runtime manifest.");
        var enabledModels = manifest.Models.Where(m => m.Enabled && m.Path.StartsWith("models/llm/", StringComparison.OrdinalIgnoreCase)).ToArray();
        if (enabledModels.Length != 1) throw new InvalidDataException("Enable exactly one LLM model in config/runtime.json.");
        string model = EnginePackInstaller.Under(aiRoot, enabledModels[0].Path);
        // Provisioning selects the pinned backend and publishes its active directory.
        // Keep the original dynamic directory as the fallback for existing stacks.
        string dir = AiRuntimeRoot.ResolveEngineDirectory("llm", "engines/llm/llama-cpp-dynamic-win-x64");
        string exe = Path.Combine(dir, "llama-server.exe");
        if (!File.Exists(exe)) throw new FileNotFoundException("llama-server not found", exe);
        if (!File.Exists(model)) throw new FileNotFoundException("PLaMo model not found", model);
        // Reuse the provisioner's verified receipt; do not hash the model again on startup.
        string? digest=null;
        if (!manifest.UseExistingStack && manifest.ProvisionAiRuntime && manifest.RequireHashes)
        {
            try {
                var receipt=JsonSerializer.Deserialize(await File.ReadAllTextAsync(model+".wds-ai.json",quit.Token),RuntimeJson.Default.ModelReceipt);
                var stamp=new FileInfo(model);
                if(receipt!=null&&receipt.Id==enabledModels[0].Id&&receipt.Version==enabledModels[0].Version&&
                    receipt.Url==enabledModels[0].Url&&receipt.Sha256 is {Length:64}&&receipt.Sha256.All(Uri.IsHexDigit)&&
                    receipt.FileLength==stamp.Length&&receipt.LastWriteUtcTicks==stamp.LastWriteTimeUtc.Ticks)
                    digest=receipt.Sha256.ToLowerInvariant();
            }catch(Exception e) when(e is IOException or JsonException or UnauthorizedAccessException){}
        }
        string? engineFingerprint=null;
        if(digest!=null)
        {
            try{
                var receipt=JsonSerializer.Deserialize(await File.ReadAllTextAsync(Path.Combine(dir,".wds-ai-engine.json"),quit.Token),RuntimeJson.Default.EnginePackReceipt);
                if(receipt!=null&&receipt.Version=="b11960"&&receipt.Sha256 is {Length:64}&&receipt.Sha256.All(Uri.IsHexDigit))
                    engineFingerprint=receipt.Version+":"+receipt.Sha256.ToLowerInvariant();
            }catch(Exception e) when(e is IOException or JsonException or UnauthorizedAccessException){}
        }
        astroProfile=new(enabledModels[0].Id,digest,supervisor.SelectedBackend,
            engineFingerprint??"unverified",null,null,digest!=null&&engineFingerprint!=null);
        // Optional configured services, or another application, may have bound
        // the model port during provisioning. Check again before spawning.
        RuntimePort.EnsureAvailable(8081);
        var start = new ProcessStartInfo(exe) { WorkingDirectory = dir };
        // Batch localization can opt into additional slots without changing
        // the ordinary pinned translation launch or sharing context too thinly.
        string? parallelSetting = Environment.GetEnvironmentVariable("ROOTS_PLAMO_PARALLEL");
        int parallel = 0;
        int contextPerSlot = 8192;
        string? contextSetting = Environment.GetEnvironmentVariable("ROOTS_PLAMO_CONTEXT_PER_SLOT");
        if (!string.IsNullOrWhiteSpace(parallelSetting) &&
            (!int.TryParse(parallelSetting, out parallel) || parallel < 1 || parallel > 64))
            throw new ArgumentException("ROOTS_PLAMO_PARALLEL must be between 1 and 64.");
        if (!string.IsNullOrWhiteSpace(contextSetting) &&
            (!int.TryParse(contextSetting, out contextPerSlot) || contextPerSlot < 1024 || contextPerSlot > 131072))
            throw new ArgumentException("ROOTS_PLAMO_CONTEXT_PER_SLOT must be between 1024 and 131072.");
        if (parallel == 0 && !string.IsNullOrWhiteSpace(contextSetting))
            throw new ArgumentException("Set ROOTS_PLAMO_PARALLEL when specifying per-slot context.");
        int totalContext = parallel == 0 ? 8192 : checked(parallel * contextPerSlot);
        astroProfile=astroProfile with {ContextSize=totalContext};
        foreach (var arg in new[] { "-m", model, "--host", "127.0.0.1", "--port", "8081", "--ctx-size", totalContext.ToString(System.Globalization.CultureInfo.InvariantCulture), "--jinja", "--no-prefill-assistant", "--alias", PLaMoReadiness.ModelAlias, "-ngl", supervisor.SelectedBackend == "cpu" ? "0" : "99" })
            start.ArgumentList.Add(arg);
        if (parallel > 0)
        {
            start.ArgumentList.Add("--parallel");
            start.ArgumentList.Add(parallel.ToString(System.Globalization.CultureInfo.InvariantCulture));
            start.ArgumentList.Add("--cont-batching");
            // b11960 auto-slot mode uses a shared KV pool. In batch mode give
            // each slot a separate reservation so one long request cannot
            // consume the context needed by other translations.
            start.ArgumentList.Add("--no-kv-unified");
            start.ArgumentList.Add("--no-context-shift");
            Console.WriteLine($"PLaMo batch mode: {parallel} isolated slots, {contextPerSlot} context per slot ({totalContext} total).");
        }
        // Keep llama.cpp errors and warnings, but never emit routine slot
        // timings, token-rate statistics or successful request logs.
        start.ArgumentList.Add("--log-verbosity");
        start.ArgumentList.Add("2");
        start.Environment[AiRuntimeRoot.EnvironmentVariable] = aiRoot;
        Console.WriteLine($"Starting PLaMo: {exe}");
        Console.WriteLine($"PLaMo model: {model}");
        Console.WriteLine($"PLaMo log: {RootsDailyLog.CurrentPath}");
        var residency = new ModelResidencyManager();
        var residencySettings = new ModelResidencySettings { PreferDirectIoOnSsd = supervisor.SelectedBackend == "cuda" };
        var loadPlan = await residency.PrepareAsync(exe, string.Join(" ",start.ArgumentList), model, null,
            start.Environment.Where(x=>x.Value!=null).ToDictionary(x=>x.Key,x=>x.Value!),residencySettings,false,quit.Token);
        int originalArguments=start.ArgumentList.Count;
        void ApplyLoadPlan(ModelLoadPlan plan)
        {
            ModelResidencyManager.Apply(start,plan,originalArguments);
        }
        async Task StartOwnedAsync(ModelLoadPlan plan)
        {
            quit.Token.ThrowIfCancellationRequested();
            RuntimePort.EnsureAvailable(8081);
            ApplyLoadPlan(plan);
            engine = ManagedModelProcess.Start(start,line=>{
                Console.WriteLine("[PLaMo] "+line);
                RootsDailyLog.Write("PLaMo",line);
            });
            Console.WriteLine($"PLaMo PID {engine.ProcessId}; waiting for {PLaMoReadiness.BaseUrl}…");
            await engine.WaitUntilReadyAsync(async token=>{
                try{
                    using var response=await readiness.GetAsync(PLaMoReadiness.BaseUrl+"/health",token);
                    return response.IsSuccessStatusCode;
                }catch(HttpRequestException){return false;}
                catch(TaskCanceledException) when(!token.IsCancellationRequested){return false;}
            },TimeSpan.FromMinutes(3),quit.Token);
            residency.MarkReady(plan);
        }
        try{await StartOwnedAsync(loadPlan);}
        catch(Exception e) when(loadPlan.AutomaticDirectIo&&!quit.IsCancellationRequested&&
            e is IOException or InvalidOperationException or TimeoutException or System.ComponentModel.Win32Exception){
            if(engine!=null){await engine.DisposeAsync();engine=null;}
            residency.RejectDirect(loadPlan);
            Console.WriteLine("PLaMo direct I/O startup unsuccessful; retrying mapped loading.");
            await StartOwnedAsync(loadPlan.BufferedFallback());
        }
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
    roots = DesktopRootsHost.TryOpen(root,lan);
    if (roots != null) Console.WriteLine($"Roots Tree DLL owner: host PID {Environment.ProcessId}.");
    gateway = new LocalTranslationGateway(8223, PLaMoReadiness.BaseUrl + "/v1/completions", lan, roots, astroProfile);
    await gateway.StartAsync(quit.Token);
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
            if (engine != null) await engine.ThrowIfExitedAsync();
            if (raxEngine != null) await raxEngine.ThrowIfExitedAsync();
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
