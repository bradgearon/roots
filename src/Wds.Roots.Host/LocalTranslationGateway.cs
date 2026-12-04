using System.Security.Cryptography;
using Wds.Roots.Api.Forge;
using Wds.Roots.Api.Forge.Contracts;
using System.Text;
using System.Text.Json;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.Logging;
using Wds.Roots.Api.Translation;
using Wds.Roots.Api.LanguageDetection;

namespace Wds.Roots.Host;

/// <summary>
/// Authenticated local browser API; it calls the dedicated always-hot PLaMo server and never
/// exposes the raw model endpoint or the LAN mobile bridge to arbitrary web pages.
/// </summary>
internal sealed class LocalTranslationGateway : IAsyncDisposable
{
    private readonly int _port;
    private readonly bool _lan;
    private readonly DesktopRootsHost? _roots;
    private readonly CancellationTokenSource _stopping = new();
    private CancellationTokenRegistration _stopRegistration;
    private readonly PLaMoLocalTranslationService _translator;
    private WebApplication? _app;
    private BrowserLanGateway? _browser;
    private BrowserMdns? _mobileMdns;
    private Wds.Roots.Host.Runtime.TranslationWhirlwind? _whirlwind;
    private SurfaceVoiceForge? _voiceForge;
    private readonly SurfaceVoiceNeural _voiceNeural=new();
    private readonly AstroProfile _astroProfile;
    private AstroLocalMonitor? _astro;
    private System.Security.Cryptography.X509Certificates.X509Certificate2? _identity;

    public LocalTranslationGateway(int port, string llamaChatEndpoint, bool lan = false, DesktopRootsHost? roots = null, AstroProfile? astroProfile = null)
    {
        _port = port;
        _lan = lan;
        _roots = roots;
        _astroProfile=astroProfile??new("plamo-3-translate",null,"unknown","unknown",null,null,false);
        _translator = new PLaMoLocalTranslationService(llamaChatEndpoint);
    }

    public async Task StartAsync(CancellationToken cancellationToken = default)
    {
        string secret = ReadOrCreateToken();
        if (_lan) _identity = DesktopTlsIdentity.Load(Path.GetDirectoryName(TokenPath())!);
        var builder = WebApplication.CreateBuilder(new WebApplicationOptions { Args = Array.Empty<string>() });
        // This is an interactive launcher, not a request profiler. Keep the
        // explicit endpoint/startup messages and framework warnings/errors.
        builder.Logging.SetMinimumLevel(LogLevel.Warning);
        builder.Logging.AddFilter("Microsoft.AspNetCore", LogLevel.Warning);
        builder.Logging.AddFilter("Microsoft.Hosting.Lifetime", LogLevel.Warning);
        builder.Services.Configure<Microsoft.Extensions.Hosting.HostOptions>(options => options.ShutdownTimeout = TimeSpan.FromSeconds(4));
        builder.WebHost.ConfigureKestrel(options =>
        {
            if (_lan) options.ListenAnyIP(_port, listener => listener.UseHttps(_identity!));
            // Browser extension and local development retain HTTP on loopback only.
            options.ListenLocalhost(_port + 1);
            options.Limits.MaxRequestBodySize = 32 * 1024;
            options.AddServerHeader = false;
        });
        var app = builder.Build();
        _app = app;
        _stopRegistration = cancellationToken.Register(() => _stopping.Cancel());
        app.Lifetime.ApplicationStopping.Register(() => _stopping.Cancel());
        app.Use(async (context, next) =>
        {
            // LAN port accepts only the existing authenticated mobile socket and health.
            if (context.Connection.LocalPort == _port &&
                context.Request.Path != "/api/translation/v1/socket" &&
                context.Request.Path != "/api/translation/v1/health")
            { context.Response.StatusCode = 404; return; }
            if(_lan&&context.Connection.LocalPort==_port){
                var remote=context.Connection.RemoteIpAddress;var local=context.Connection.LocalIpAddress;
                if(remote==null||local==null||!System.Net.IPAddress.IsLoopback(BrowserLanProtocol.Normalize(remote))&&!BrowserLanProtocol.OnLink(remote,local))
                {context.Response.StatusCode=403;return;}
            }
            // Link all HTTP operations to host shutdown, not merely the
            // client's willingness to disconnect.
            using var request = CancellationTokenSource.CreateLinkedTokenSource(context.RequestAborted, _stopping.Token);
            context.RequestAborted = request.Token;
            await next(context);
        });
        // A single authenticated extension WebSocket remains open across many
        // translations. HTTP stays available for old extension versions/tests.
        app.UseWebSockets(new WebSocketOptions
        {
            KeepAliveInterval = TimeSpan.FromSeconds(20)
        });

        // Persistent local Lotus; keep the current v2 wire and PLaMo provider.
        _astro=new AstroLocalMonitor(_astroProfile,Path.Combine(Path.GetDirectoryName(TokenPath())!,"Astro"));
        // Keep at least four concurrent operations for the existing renderer;
        // an independently reported backend slot count bounds the budget
        // when it is >=4. Unknown or smaller slot counts are not GPU leases.
        int operationBudget=Math.Clamp(_astroProfile.BackendSlots??16,4,16);
        var translationLotus = new Wds.Roots.Api.Lotus.LocalTranslationLotus(_translator,operationBudget,_astro.Index);
        var standard=translationLotus.Standard;
        var computeRuntime=new AstroComputeRuntime(translationLotus,_astro,_stopping.Token);
        _roots?.AttachAstro(_astro,computeRuntime);
        if(_lan&&_identity!=null){
            string pin=BrowserLanProtocol.Pin(_identity);
            _roots?.AttachCognitivePairing(()=>CognitivePairingKeys(secret,pin));
        }
        IResult LotusStatus(HttpContext context)
        {
            context.Response.Headers.CacheControl = "no-store";
            if (context.Connection.LocalPort != _port + 1 ||
                !System.Net.IPAddress.IsLoopback(context.Connection.RemoteIpAddress ?? System.Net.IPAddress.None) ||
                !IsAuthorized(context.Request.Headers["X-SixStars-Token"].ToString(), secret))
                return Results.Unauthorized();
            return Results.Json(new { ok = true, lotus = translationLotus.Status(), astro = new { profile=_astro.Profile, hardware=_astro.Hardware,
                performance=_astro.Index.Snapshot, retained=_astro.HistoryEnabled, operationCapacity=translationLotus.Capacity }, remoteEnabled = computeRuntime.Capacity().Policy.Enabled });
        }
        app.MapGet("/api/lotus/v1/local",LotusStatus);
        // Same loopback/token guard. The authenticated browser bridge can
        // route this alias alongside existing Tree commands.
        app.MapGet("/api/tree/v1/lotus/local",LotusStatus);
        var liveTranslation=_roots?.LiveTranslation(computeRuntime)??translationLotus;
        SurfaceRoutes.Map(app,secret,liveTranslation,liveTranslation,FastTextLanguageDetectionService.Shared);

        _voiceForge = SurfaceVoiceForge.TryCreate(secret);
        // Local authenticated provider lane. Browser pages and LAN peers cannot observe voices.
        bool AuthorizeVoice(HttpContext ctx) =>
            ctx.Connection.LocalPort == _port + 1 &&
            System.Net.IPAddress.IsLoopback(ctx.Connection.RemoteIpAddress ?? System.Net.IPAddress.None) &&
            !ctx.Request.Headers.ContainsKey("Origin") &&
            IsAuthorized(ctx.Request.Headers["X-SixStars-Token"].ToString(), secret);

        app.MapGet("/api/surface/v1/neural", async (HttpContext ctx) =>
        {
            if(!AuthorizeVoice(ctx)||!ctx.WebSockets.IsWebSocketRequest){ctx.Response.StatusCode=403;return;}
            await _voiceNeural.RunAsync(ctx);
        });

        app.MapPost("/api/surface/v1/voice/observe", async (HttpContext ctx) =>
        {
            if (!AuthorizeVoice(ctx)) return Results.StatusCode(403);
            if (_voiceForge == null) return Results.StatusCode(503);
            // Only this explicitly authorized route allows a bounded PCM sample.
            var size = ctx.Features.Get<Microsoft.AspNetCore.Http.Features.IHttpMaxRequestBodySizeFeature>();
            if (size == null || size.IsReadOnly) return Results.StatusCode(503);
            size.MaxRequestBodySize = 700_000;
            try
            {
                var request = await ctx.Request.ReadFromJsonAsync<SurfaceVoiceForge.Observation>(
                    cancellationToken: ctx.RequestAborted);
                if (request == null) return Results.BadRequest();
                var status = _voiceForge.Submit(request);
                return status == null ? Results.StatusCode(429) : Results.Json(status, statusCode: 202);
            }
            catch (JsonException) { return Results.BadRequest(); }
            catch (ArgumentException) { return Results.BadRequest(); }
            catch (BadHttpRequestException e) { return Results.StatusCode(e.StatusCode); }
        });

        app.MapGet("/api/surface/v1/voice/{key}", (HttpContext ctx, string key) =>
        {
            if (!AuthorizeVoice(ctx)) return Results.StatusCode(403);
            if (_voiceForge == null) return Results.StatusCode(503);
            try
            {
                var status = _voiceForge.Get(key);
                return status == null ? Results.NotFound() : Results.Json(status);
            }
            catch (ArgumentException) { return Results.BadRequest(); }
        });

        var browserTranslation=_roots?.LiveTranslation(computeRuntime,TranslationFrontend.Browser)??standard;
        var androidTranslation=_roots?.LiveTranslation(computeRuntime,TranslationFrontend.Android)??standard;
        LocalTranslationSocket.Map(app,browserTranslation,androidTranslation,secret,FastTextLanguageDetectionService.Shared,_lan,_stopping.Token,ctx=>_whirlwind?.Binding(ctx));


        app.MapPost("/api/forge/v1/invoke", async (HttpContext context) =>
        {
            if (!IsAuthorized(context.Request.Headers["X-SixStars-Token"].ToString(), secret)) return Results.Unauthorized();
            try {
                var request = await context.Request.ReadFromJsonAsync<ForgeServiceRequest>(cancellationToken: context.RequestAborted);
                if (request == null) return Results.BadRequest(new { error = "request_required" });
                return Results.Json(await new TranslationForge(standard, FastTextLanguageDetectionService.Shared).InvokeAsync(request, context.RequestAborted));
            } catch (ArgumentException) { return Results.BadRequest(new { error = "invalid_forge_request" }); }
              catch (JsonException) { return Results.BadRequest(new { error = "invalid_json" }); }
              catch (OperationCanceledException) { return Results.StatusCode(499); }
              catch (Exception) { return Results.StatusCode(503); }
        });

        app.MapGet("/api/translation/v1/health", () => Results.Json(new
        {
            ok = true, capability = "translate", languageDetection = FastTextLanguageDetectionService.ModelName, model = PLaMoLocalTranslationService.ModelName,
            backend = "dedicated PLaMo llama.cpp server on 8081", authentication = "required-for-inference"
        }));

        app.MapPost("/api/translation/v1/detect", async (HttpContext context) =>
        {
            if (!IsAuthorized(context.Request.Headers["X-SixStars-Token"].ToString(), secret))
                return Results.Unauthorized();
            try
            {
                var request = await context.Request.ReadFromJsonAsync<TranslationRequest>(cancellationToken: context.RequestAborted);
                if (request == null) return Results.BadRequest(new { error = "request_required" });
                return Results.Json(await FastTextLanguageDetectionService.Shared.DetectAsync(request.Text, context.RequestAborted));
            }
            catch (JsonException) { return Results.BadRequest(new { error = "invalid_json" }); }
            catch (ArgumentException) { return Results.BadRequest(new { error = "invalid_request" }); }
            catch (OperationCanceledException) { return Results.StatusCode(499); }
            catch (Exception) { return Results.Json(new { error = "detection_unavailable" }, statusCode: 503); }
        });

        app.MapPost("/api/translation/v1/translate", async (HttpContext context) =>
        {
            // No CORS or ambient credentials: a Chrome extension worker supplies a local
            // random token. The content script and the visited website never see it.
            if (!IsAuthorized(context.Request.Headers["X-SixStars-Token"].ToString(), secret))
                return Results.Unauthorized();

            TranslationRequest? request;
            try
            {
                request = await context.Request.ReadFromJsonAsync<TranslationRequest>(
                    cancellationToken: context.RequestAborted);
            }
            catch (JsonException)
            {
                return Results.BadRequest(new { error = "invalid_json" });
            }
            if (request == null) return Results.BadRequest(new { error = "request_required" });

            try
            {
                var result = await standard.TranslateAsync(request, context.RequestAborted);
                return Results.Json(result, new JsonSerializerOptions(JsonSerializerDefaults.Web));
            }
            catch (ArgumentException ex)
            {
                return Results.BadRequest(new { error = "invalid_translation_request", message = ex.Message });
            }
            catch (OperationCanceledException)
            {
                return Results.StatusCode(499);
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine("Translation failed: " + ex.GetType().Name);
                return Results.Json(new { error = "translation_unavailable" }, statusCode: 503);
            }
        });

        DesktopRootsHost.Map(app, secret, _port + 1, _roots);
        await app.StartAsync(cancellationToken);
        if (_lan)
        {
            _browser = new BrowserLanGateway(secret, _identity!, _port + 1, _roots != null);
            try { await _browser.StartAsync(cancellationToken); }
            catch (Exception e) when (!cancellationToken.IsCancellationRequested)
            {
                Console.Error.WriteLine("Roots browser LAN unavailable: " + e.GetType().Name);
                await _browser.DisposeAsync(); _browser = null;
            }
        }
        if(_lan&&_browser==null){
            try{_mobileMdns=new BrowserMdns(BrowserLanProtocol.HostName(secret));}
            catch(System.Net.Sockets.SocketException){Console.Error.WriteLine("Roots LAN discovery unavailable.");}
        }
        if(_lan&&_port==8223)
        {
            try{_whirlwind=Wds.Roots.Host.Runtime.TranslationWhirlwind.Start(Directory.GetCurrentDirectory(),
                Path.GetDirectoryName(TokenPath())!,secret,_identity!,_stopping.Token);}
            catch(Exception e) when(e is IOException or UnauthorizedAccessException or System.ComponentModel.Win32Exception)
            {Console.Error.WriteLine("Whirlwind translation setup unavailable: "+e.GetType().Name);}
        }
        if(_voiceForge!=null)_voiceNeural.WarmIfProvisioned();
        Console.WriteLine("LOCAL TRANSLATION WebSocket ws://127.0.0.1:" + (_port + 1) + "/api/translation/v1/socket");
        Console.WriteLine("LOCAL SURFACE parallel translation WebSocket ws://127.0.0.1:" + (_port + 1) + "/api/surface/v2/text");
        Console.WriteLine("LOCAL TRANSLATION HTTP fallback http://127.0.0.1:" + (_port + 1) + "/api/translation/v1/translate");
        Console.WriteLine("LOCAL TRANSLATION token file: " + TokenPath());
        if (_lan)
        {
            Console.WriteLine("PAIRED COMPUTE: use one of these desktop LAN addresses in Android Settings:");
            foreach (var nic in System.Net.NetworkInformation.NetworkInterface.GetAllNetworkInterfaces())
            {
                if (nic.OperationalStatus != System.Net.NetworkInformation.OperationalStatus.Up ||
                    nic.NetworkInterfaceType == System.Net.NetworkInformation.NetworkInterfaceType.Loopback) continue;
                foreach (var ip in nic.GetIPProperties().UnicastAddresses)
                {
                    if (ip.Address.AddressFamily != System.Net.Sockets.AddressFamily.InterNetwork ||
                        System.Net.IPAddress.IsLoopback(ip.Address)) continue;
                    Console.WriteLine("  https://" + ip.Address + ":" + _port + " (" + nic.Name + ")");
                }
            }
            Console.WriteLine("PAIRED COMPUTE TLS WebSocket path: /api/translation/v1/socket");
        }
        Console.WriteLine("PAIRED COMPUTE log: " + Wds.Roots.Host.Runtime.RootsDailyLog.CurrentPath);
    }

    internal static bool IsAuthorized(string provided, string secret)
    {
        if (provided.Length != 64 || provided.Length != secret.Length) return false;
        return CryptographicOperations.FixedTimeEquals(
            Encoding.ASCII.GetBytes(provided), Encoding.ASCII.GetBytes(secret));
    }

    static string[] CognitivePairingKeys(string secret,string pin)
    {
        // Only local, owner-created credentials. Never accept a key path
        // or a claimed authorization scope from the network.
        var keys=new List<string>{secret.ToLowerInvariant()+":"+pin};
        try{
            string dir=IntelligenceProtocol.DataDirectory();
            string tokenPath=Path.Combine(dir,"intelligence-token.txt"),pinPath=Path.Combine(dir,"compute-tls-sha256.txt");
            if(File.Exists(tokenPath)&&File.Exists(pinPath)&&new FileInfo(tokenPath).Length<=128&&new FileInfo(pinPath).Length<=128){
                string token=File.ReadAllText(tokenPath).Trim().ToLowerInvariant(),fingerprint=File.ReadAllText(pinPath).Trim().ToLowerInvariant();
                if(BrowserLanProtocol.Hex(token)&&BrowserLanProtocol.Hex(fingerprint))keys.Add(token+":"+fingerprint);
            }
        }catch(Exception e) when(e is IOException or UnauthorizedAccessException){}
        return keys.ToArray();
    }

    private static string TokenPath()
    {
        string parent = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        if (string.IsNullOrWhiteSpace(parent)) parent = AppContext.BaseDirectory;
        return Path.Combine(parent, "Roots", "translation-token.txt");
    }

    private static string ReadOrCreateToken()
    {
        string path = TokenPath();
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        if (File.Exists(path))
        {
            string value = File.ReadAllText(path).Trim();
            if (value.Length == 64 && value.All(Uri.IsHexDigit)) return value;
            throw new InvalidOperationException("Translation token file is invalid: " + path);
        }
        string token = Convert.ToHexString(RandomNumberGenerator.GetBytes(32)).ToLowerInvariant();
        using (var stream = new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.None))
        using (var writer = new StreamWriter(stream, new UTF8Encoding(false)))
            writer.Write(token);
        return token;
    }

    public async ValueTask DisposeAsync()
    {
        _stopping.Cancel();
        _stopRegistration.Dispose();
        try
        {
            if(_whirlwind!=null){await _whirlwind.DisposeAsync();_whirlwind=null;}
            if (_browser != null) { await _browser.DisposeAsync(); _browser = null; }
            if(_mobileMdns!=null){await _mobileMdns.DisposeAsync();_mobileMdns=null;}
            if (_app != null)
            {
                using var deadline = new CancellationTokenSource(TimeSpan.FromSeconds(5));
                try { await _app.StopAsync(deadline.Token); } catch (OperationCanceledException) { }
                await _app.DisposeAsync().AsTask().WaitAsync(TimeSpan.FromSeconds(5));
                _app = null;
            }
        }
        finally
        {
            if (_voiceForge != null) await _voiceForge.DisposeAsync();
            await _voiceNeural.DisposeAsync();
            if(_astro!=null)await _astro.DisposeAsync();
            _identity?.Dispose();
            _translator.Dispose();
            _stopping.Dispose();
        }
    }
}
