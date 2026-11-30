using System.Diagnostics;
using System.Text.Json;
using Wds.Roots.Tree;
using Wds.Roots.Host.Runtime;

namespace Wds.Roots.Launcher;

internal sealed class DesktopController : IAsyncDisposable
{
    internal sealed record Preferences(bool Surface = false, bool Speech = false, string[]? SurfaceArguments = null, string[]? SpeechArguments = null);
    private readonly SemaphoreSlim gate = new(1, 1);
    private readonly string root = LauncherProtocol.Root;
    private readonly string preferencePath = Path.Combine(LauncherProtocol.Home, "preferences.json");
    private readonly ExperienceCaptureControl experience = new(Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Roots", "Experience"));
    private Preferences prefs;
    private ManagedWorker? host, surface, speech;
    private string? surfaceMode;
    private string[] surfaceArgs = ["--capture", "--translate", "en"];
    private string[] speechArgs = ["--target", "en", "--interpret", "--no-record"];
    private bool surfaceFailed, speechFailed, closed, experienceWasEnabled;
    private int hostFailures;
    private DateTimeOffset retryAt;
    private string detail = "";
    internal DesktopController()
    {
        Directory.CreateDirectory(LauncherProtocol.Home);
        try { prefs = JsonSerializer.Deserialize<Preferences>(File.ReadAllText(preferencePath)) ?? new(); }
        catch (Exception e) when (e is IOException or JsonException) { prefs = new(); }
        // Revalidate saved settings rather than accepting arbitrary arguments from disk.
        try { if (prefs.SurfaceArguments is { Length: > 0 }) surfaceArgs = ValidateModule("surface", prefs.SurfaceArguments); }
        catch (ArgumentException) { prefs = prefs with { Surface = false, SurfaceArguments = null }; }
        try { if (prefs.SpeechArguments is { Length: > 0 }) speechArgs = ValidateModule("speech", prefs.SpeechArguments); }
        catch (ArgumentException) { prefs = prefs with { Speech = false, SpeechArguments = null }; }
        experienceWasEnabled = experience.Read().Enabled;
    }
    private void Save(Preferences value)
    {
        string temp = preferencePath + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try { File.WriteAllText(temp, JsonSerializer.Serialize(value)); File.Move(temp, preferencePath, true); prefs = value; }
        finally { if (File.Exists(temp)) File.Delete(temp); }
    }
    private ProcessStartInfo WorkerStart(string project, string framework, IEnumerable<string> args)
    {
        var output = new[] { Path.Combine(root, "src", project, "bin", "Release", framework),
            Path.Combine(root, "src", project, "bin", "x64", "Release", framework) }
            .FirstOrDefault(p => File.Exists(Path.Combine(p, project + ".dll")))
            ?? throw new FileNotFoundException(project + " is not built. Run the corresponding build/install command.");
        string exe = Path.Combine(output, project + ".exe");
        var start = new ProcessStartInfo(File.Exists(exe) ? exe : "dotnet") { WorkingDirectory = root };
        if (!File.Exists(exe)) start.ArgumentList.Add(Path.Combine(output, project + ".dll"));
        foreach (string arg in args) start.ArgumentList.Add(arg);
        string tree = Path.Combine(root, "build", "desktop-tree", "Release", "roots_tree.dll");
        if (!start.Environment.ContainsKey("ROOTS_TREE_LIBRARY") && File.Exists(tree)) start.Environment["ROOTS_TREE_LIBRARY"] = tree;
        if (project == "Wds.Roots.Experience")
        {
            string agent = Path.Combine(root, "build", "desktop-surface", "Release", "roots-surface.exe");
            if (!File.Exists(agent)) throw new FileNotFoundException("Run build-surface.cmd first.");
            start.Environment["ROOTS_SURFACE_AGENT"] = agent;
        }
        return start;
    }
    private void Report(string message)
    {
        detail = message; RootsDailyLog.Write("Launcher", message);
    }
    private void StartHost()
    {
        if (closed || host != null || hostFailures >= 3 || DateTimeOffset.UtcNow < retryAt) return;
        try
        {
            var args = new List<string> { "--voice-forge" };
            args.Add(File.Exists(Path.Combine(LauncherProtocol.Home, "local-only.flag")) ? "--local-only" : "--lan");
            host = new ManagedWorker("Host", WorkerStart("Wds.Roots.Host", "net9.0", args), true);
            Report("Starting Roots in Forge mode.");
        }
        catch (Exception e)
        {
            hostFailures++; retryAt = DateTimeOffset.UtcNow.AddSeconds(5);
            Report("Host startup failed: " + e.Message);
        }
    }
    internal async Task TickAsync()
    {
        await gate.WaitAsync();
        try
        {
            if (closed) return;
            if (host is { Alive: false })
            {
                Report("Roots host exited (" + host.ExitCode + ").");
                await StopModules();
                await host.DisposeAsync(); host = null;
                hostFailures++; retryAt = DateTimeOffset.UtcNow.AddSeconds(5);
            }
            StartHost();
            if (host?.IsReady == true) await ReconcileModules();
        }
        finally { gate.Release(); }
    }
    private async Task StopSurface()
    {
        if (surface != null) { await surface.DisposeAsync(); surface = null; }
        surfaceMode = null;
    }
    private async Task StopSpeech()
    {
        if (speech != null) { await speech.DisposeAsync(); speech = null; }
    }
    private async Task StopModules() => await Task.WhenAll(StopSurface(), StopSpeech());
    private async Task ReconcileModules()
    {
        bool enabled = experience.Read().Enabled;
        if (enabled != experienceWasEnabled) { surfaceFailed = false; experienceWasEnabled = enabled; }
        string? wanted = prefs.Surface ? "translation" : enabled ? "experience" : null;
        if (surface is { Alive: false })
        {
            Report("Surface exited (" + surface.ExitCode + "). Toggle it off/on to retry; run build-surface.cmd if missing.");
            await StopSurface(); surfaceFailed = true;
        }
        if (surfaceMode != wanted && surface != null) { await StopSurface(); surfaceFailed = false; }
        if (wanted != null && surface == null && !surfaceFailed)
        {
            try
            {
                surface = new ManagedWorker("Surface", WorkerStart("Wds.Roots.Experience", "net9.0",
                    wanted == "translation" ? surfaceArgs : ["--capture"]), false);
                surfaceMode = wanted;
            }
            catch (Exception e) { surfaceFailed = true; Report("Surface: " + e.Message); }
        }
        if (speech is { Alive: false })
        {
            Report("Speech exited (" + speech.ExitCode + "). Check Six Stars ASR/TTS and build-speech.cmd; toggle speech to retry.");
            await StopSpeech(); speechFailed = true;
        }
        if (!prefs.Speech && speech != null) await StopSpeech();
        if (prefs.Speech && speech == null && !speechFailed)
        {
            try { speech = new ManagedWorker("Speech", WorkerStart("Wds.Roots.Speech", "net9.0-windows", speechArgs), true); }
            catch (Exception e) { speechFailed = true; Report("Speech: " + e.Message); }
        }
    }
    private DesktopStatus Snapshot()
    {
        var state = experience.Status();
        return new(host?.IsReady == true ? "Ready (Forge)" : host?.Alive == true ? "Starting" : hostFailures >= 3 ? "Stopped — retry required" : "Stopped",
            LauncherProtocol.StartupEnabled(), prefs.Surface, prefs.Speech, state.Enabled,
            surfaceMode == "translation" && surface?.Alive == true ? state.TranslationActive ? "Running" : "Starting" : prefs.Surface ? surfaceFailed ? "Failed" : "Waiting" : "Off",
            speech?.Alive == true ? speech.IsReady ? "Running" : "Starting" : prefs.Speech ? speechFailed ? "Failed" : "Waiting" : "Off",
            state.CaptureActive ? "Recording" : state.Enabled ? "Enabled — waiting for watcher" : "Off", detail);
    }
    // Accept only the existing module's safe switch/value vocabulary. Never
    // persist transient PIDs, enrollment, arbitrary paths, or trace data.
    internal static string[] ValidateModule(string module, string[] args)
    {
        if (args.Length > 24 || args.Any(a => a == null || a.Length > 128 || a.Any(char.IsControl))) throw new ArgumentException("Invalid module arguments.");
        var result = new List<string>();
        bool target = false;
        for (int i = 0; i < args.Length; i++)
        {
            string a = args[i];
            if (module == "surface" && a == "--capture") continue;
            if (module == "speech" && a is "--interpret" or "--no-record" or "--discover-voices" or "--all-audio") { result.Add(a); continue; }
            if (module == "surface" && a is "--software-overlay" or "--record-overlay" or "--overlay-probe") { result.Add(a); continue; }
            if ((module == "surface" && a is "--translate" or "--ocr-lang") ||
                (module == "speech" && a is "--target" or "--voice" or "--voice-id"))
            {
                if (++i >= args.Length || args[i].StartsWith("--")) throw new ArgumentException("Missing module option value.");
                if (a is "--translate" or "--target")
                {
                    if (args[i].Length is < 2 or > 3 || !args[i].All(c => c is >= 'a' and <= 'z') || args[i] == "und")
                        throw new ArgumentException("Use a two/three-letter lowercase translation target.");
                    target = true;
                }
                if (a == "--ocr-lang" && args[i] is not ("ja" or "en")) throw new ArgumentException("OCR source must be ja or en.");
                result.Add(a); result.Add(args[i]); continue;
            }
            throw new ArgumentException("Use the foreground module console script for advanced or recording arguments.");
        }
        if (module == "surface") { result.Insert(0, "--capture"); if (!target) result.AddRange(["--translate", "en"]); }
        else { if (!target) result.AddRange(["--target", "en"]); if (!result.Contains("--interpret")) result.Add("--interpret"); if (!result.Contains("--no-record")) result.Add("--no-record"); }
        return result.ToArray();
    }
    internal async Task<Reply> ExecuteAsync(Command command, CancellationToken token)
    {
        Task? readiness = null;
        await gate.WaitAsync(token);
        try
        {
            if (closed) return new(false, "Roots is shutting down.");
            switch (command.Name)
            {
                case "status": return new(true, Status: Snapshot());
                case "ensure":
                case "start":
                    if (host is { Alive: false }) { await StopModules(); await host.DisposeAsync(); host = null; }
                    if (host == null) { hostFailures = 0; retryAt = default; StartHost(); }
                    if (host == null) return new(false, detail, Snapshot());
                    if (command.Name == "ensure") readiness = host.Ready;
                    break;
                case "startup-on": LauncherProtocol.SetStartup(true); break;
                case "startup-off": LauncherProtocol.SetStartup(false); break;
                case "surface-on":
                    if (command.Args is { Length: > 0 }) { surfaceArgs = ValidateModule("surface", command.Args); await StopSurface(); }
                    Save(prefs with { Surface = true, SurfaceArguments = surfaceArgs }); surfaceFailed = false; break;
                case "surface-off": Save(prefs with { Surface = false }); await StopSurface(); surfaceFailed = false; break;
                case "speech-on":
                    if (command.Args is { Length: > 0 }) { speechArgs = ValidateModule("speech", command.Args); await StopSpeech(); }
                    Save(prefs with { Speech = true, SpeechArguments = speechArgs }); speechFailed = false; break;
                case "speech-off": Save(prefs with { Speech = false }); await StopSpeech(); speechFailed = false; break;
                case "experience-on": experience.SetEnabled(true); surfaceFailed = false; break;
                case "experience-off": experience.SetEnabled(false); break;
                default: return new(false, "Unknown Roots launcher command.");
            }
            StartHost();
            if (host?.IsReady == true) await ReconcileModules();
            if (readiness == null) return new(true, Status: Snapshot());
        }
        catch (Exception e) when (e is not OperationCanceledException) { return new(false, e.Message); }
        finally { gate.Release(); }
        try { await readiness!.WaitAsync(token); return new(true, "Roots Forge is ready."); }
        catch (Exception e) when (e is not OperationCanceledException) { return new(false, e.Message); }
    }
    public async ValueTask DisposeAsync()
    {
        await gate.WaitAsync();
        try
        {
            closed = true; await StopModules();
            if (host != null) { await host.DisposeAsync(); host = null; }
        }
        finally { gate.Release(); }
    }
}
