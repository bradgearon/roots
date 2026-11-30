using System.Diagnostics;
using Wds.Roots.Host.Runtime;

namespace Wds.Roots.Launcher;

// Only new, launcher-owned processes are attached. On a crash, closing the
// Windows job also closes descendants (native capture and model workers).
internal sealed class ManagedWorker : IAsyncDisposable
{
    private readonly ChildProcessJob job = ChildProcessJob.Create();
    private readonly Process process;
    private readonly TaskCompletionSource ready = new(TaskCreationOptions.RunContinuationsAsynchronously);
    private readonly string role;
    private int disposed;
    internal Task Ready => ready.Task;
    internal bool Alive => Volatile.Read(ref disposed) == 0 && !process.HasExited;
    internal bool IsReady => Alive && Ready.IsCompletedSuccessfully;
    internal int ExitCode => process.HasExited ? process.ExitCode : 0;
    internal ManagedWorker(string role, ProcessStartInfo start, bool waitForHost)
    {
        this.role = role;
        start.UseShellExecute = false; start.CreateNoWindow = true;
        start.RedirectStandardInput = true; start.RedirectStandardOutput = true; start.RedirectStandardError = true;
        start.Environment["ROOTS_MANAGED_WORKER"] = "1";
        process = new Process { StartInfo = start, EnableRaisingEvents = true };
        process.Exited += (_, _) => ready.TrySetException(new InvalidOperationException(role + " exited before readiness."));
        process.OutputDataReceived += (_, e) =>
        {
            if ((role == "Host" && e.Data == "ROOTS_LAUNCHER_READY") ||
                (role == "Speech" && e.Data == "Roots speech capture active.")) ready.TrySetResult();
            // Never persist speech/screen content or trace output in launcher logs.
        };
        process.ErrorDataReceived += (_, _) => { };
        bool started = false;
        try
        {
            started = process.Start();
            if (!started) throw new InvalidOperationException("Could not start " + role);
            job.Attach(process);
            process.BeginOutputReadLine(); process.BeginErrorReadLine();
            if (!waitForHost) ready.TrySetResult();
            if (process.HasExited) ready.TrySetException(new InvalidOperationException(role + " exited."));
        }
        catch
        {
            if (started) try { if (!process.HasExited) process.Kill(true); } catch { }
            job.Dispose(); process.Dispose(); throw;
        }
    }
    public async ValueTask DisposeAsync()
    {
        if (Interlocked.Exchange(ref disposed, 1) != 0) return;
        try
        {
            if (!process.HasExited)
            {
                try { await process.StandardInput.WriteLineAsync("stop"); await process.StandardInput.FlushAsync(); process.StandardInput.Close(); }
                catch (IOException) { } catch (InvalidOperationException) { }
                try { await process.WaitForExitAsync().WaitAsync(TimeSpan.FromSeconds(role == "Host" ? 24 : 8)); }
                catch (TimeoutException) { if (!process.HasExited) process.Kill(true); }
            }
        }
        catch (Exception e) { RootsDailyLog.Write("Launcher", role + " cleanup: " + e.GetType().Name); }
        finally { job.Dispose(); process.Dispose(); }
    }
}
