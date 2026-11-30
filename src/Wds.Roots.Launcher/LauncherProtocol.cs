using System.IO.Pipes;
using System.Security.Cryptography;
using System.Security.Principal;
using System.Text;
using System.Text.Json;
using Microsoft.Win32;

namespace Wds.Roots.Launcher;

internal sealed record Command(string Name, string[]? Args = null);
internal sealed record DesktopStatus(string Host, bool Startup, bool Surface, bool Speech, bool Experience,
    string SurfaceState, string SpeechState, string ExperienceState, string Detail);
internal sealed record Reply(bool Ok, string Message = "", DesktopStatus? Status = null);

internal static class LauncherProtocol
{
    // One per user and interactive session; the pipe itself also enforces the
    // current Windows user's SID. No listener on a TCP port, no payload relay.
    internal static string Identity { get; } = MakeIdentity();
    private static string MakeIdentity()
    {
        using var user = WindowsIdentity.GetCurrent();
        using var process = System.Diagnostics.Process.GetCurrentProcess();
        return Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(user.User!.Value + ":" + process.SessionId)))[..24];
    }
    internal static string Name => "Wds.Roots.Desktop." + Identity;
    internal static string Home => Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Roots", "Desktop");
    internal static string Executable => Environment.ProcessPath ?? throw new InvalidOperationException("Roots executable not found.");
    internal static string Root
    {
        get
        {
            for (DirectoryInfo? directory = new(AppContext.BaseDirectory); directory != null; directory = directory.Parent)
                if (File.Exists(Path.Combine(directory.FullName, "config", "runtime.json"))) return directory.FullName;
            throw new DirectoryNotFoundException("Roots runtime manifest not found. Run install-desktop.cmd from the checkout.");
        }
    }
    internal static async Task<Reply> SendAsync(Command command, CancellationToken token, int connectMs = 1500)
    {
        using var pipe = new NamedPipeClientStream(".", Name, PipeDirection.InOut,
            PipeOptions.Asynchronous | PipeOptions.CurrentUserOnly);
        await pipe.ConnectAsync(connectMs, token);
        using var reader = new StreamReader(pipe, Encoding.UTF8, false, 4096, true);
        using var writer = new StreamWriter(pipe, new UTF8Encoding(false), 4096, true) { AutoFlush = true };
        await writer.WriteLineAsync(JsonSerializer.Serialize(command).AsMemory(), token);
        string? response = await reader.ReadLineAsync(token);
        return JsonSerializer.Deserialize<Reply>(response ?? throw new IOException("Roots launcher disconnected."))
            ?? throw new IOException("Invalid Roots launcher response.");
    }
    internal static async Task<Reply> SendOrStartAsync(Command command, CancellationToken token)
    {
        try { return await SendAsync(command, token, 200); }
        catch (TimeoutException) { }
        using var launched = System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo(Executable)
        { UseShellExecute = false, ArgumentList = { "--tray" } });
        return await SendAsync(command, token, 15000);
    }
    internal static bool StartupEnabled()
    {
        using var key = Registry.CurrentUser.OpenSubKey(@"Software\Microsoft\Windows\CurrentVersion\Run");
        return string.Equals(key?.GetValue("Wds.Roots") as string, StartupCommand, StringComparison.OrdinalIgnoreCase);
    }
    internal static string StartupCommand => "\"" + Executable + "\" --tray";
    internal static void SetStartup(bool enabled)
    {
        using var key = Registry.CurrentUser.CreateSubKey(@"Software\Microsoft\Windows\CurrentVersion\Run");
        if (enabled) key.SetValue("Wds.Roots", StartupCommand);
        else key.DeleteValue("Wds.Roots", false);
    }
}
