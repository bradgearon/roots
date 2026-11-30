namespace Wds.Roots.Host.Runtime;

// The resident launcher owns the redirected input pipe. A stop message or
// loss of the parent requests orderly teardown, not a machine-wide kill.
internal static class ManagedShutdown
{
    internal const string Variable = "ROOTS_MANAGED_WORKER";
    internal static bool Active => Environment.GetEnvironmentVariable(Variable) == "1";
    internal static void Watch(CancellationTokenSource stop, Action? begin = null)
    {
        if (!Active || !Console.IsInputRedirected) return;
        _ = Task.Run(async () =>
        {
            try
            {
                while (await Console.In.ReadLineAsync() is string line)
                    if (line == "stop") break;
                begin?.Invoke();
                await stop.CancelAsync();
            }
            catch (ObjectDisposedException) { }
            catch (IOException) { try { begin?.Invoke(); await stop.CancelAsync(); } catch (ObjectDisposedException) { } }
        });
    }
}
