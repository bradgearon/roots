using System.Diagnostics;
using System.Text.Json;
using Wds.Roots.Api.Models;

namespace Wds.Roots.Host.Runtime;

// Explicit local RCT host route. Do not redirect the pinned PLaMo or
// intelligence HTTP services to a console-only executable.
internal static class OptimizedModelHost
{
    internal static async Task<int> RunAsync(string[] args)
    {
        using var quit = new CancellationTokenSource();
        ConsoleCancelEventHandler cancel = (_, e) => { e.Cancel = true; quit.Cancel(); };
        Console.CancelKeyPress += cancel;
        try
        {
            if (args.Length < 2 || args[0] != "--optimized-model")
                throw new ArgumentException("Use --optimized-model CONFIG [--prepare-only | --prompt TEXT].");
            bool prepareOnly = false;
            string? prompt = null;
            for (int i = 2; i < args.Length; i++)
            {
                if (args[i] == "--prepare-only" && !prepareOnly) prepareOnly = true;
                else if (args[i] == "--prompt" && prompt is null && i + 1 < args.Length) prompt = args[++i];
                else throw new ArgumentException("Unsupported optimized model option: " + args[i]);
            }
            if (prepareOnly && prompt is not null) throw new ArgumentException("Prepare-only cannot generate.");
            string config = Path.GetFullPath(args[1]);
            var request = JsonSerializer.Deserialize<ModelOptimizationRequest>(
                await File.ReadAllTextAsync(config, quit.Token),
                new JsonSerializerOptions { PropertyNameCaseInsensitive = true })
                ?? throw new InvalidDataException("Missing optimized model configuration.");
            // Resolve configuration paths once, relative to its own directory.
            string root = Path.GetDirectoryName(config)!;
            string Resolve(string path) => Path.GetFullPath(path, root);
            request = request with { Engine = Resolve(request.Engine), Package = Resolve(request.Package),
                Cache = Resolve(request.Cache), Map = string.IsNullOrWhiteSpace(request.Map) ||
                    request.Map.Equals("auto", StringComparison.OrdinalIgnoreCase) ? null : Resolve(request.Map) };
            var model = await ModelResidencyManager.PrepareCompressedAsync(request, quit.Token);
            Console.WriteLine($"ROOTS OPTIMIZED MODEL: profile={model.Profile}; reused={model.Reused}");
            if (prepareOnly) return 0;
            // This explicit console route inherits stdin/stdout for interactive
            // generation. The public API can also build a single-prompt start.
            using var job = ChildProcessJob.Create();
            using var process = new Process { StartInfo = model.CreateStartInfo(prompt) };
            if (!process.Start()) throw new InvalidOperationException("Could not launch optimized model.");
            try
            {
                job.Attach(process);
                await process.WaitForExitAsync(quit.Token);
                return process.ExitCode;
            }
            finally
            {
                if (!process.HasExited)
                {
                    try { process.Kill(entireProcessTree: true); }
                    catch (InvalidOperationException) { }
                    await process.WaitForExitAsync();
                }
            }
        }
        catch (OperationCanceledException) when (quit.IsCancellationRequested) { return 130; }
        catch (Exception error) { Console.Error.WriteLine("Roots optimized model: " + error.Message); return 1; }
        finally { Console.CancelKeyPress -= cancel; }
    }
}
