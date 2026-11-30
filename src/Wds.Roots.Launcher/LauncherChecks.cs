using System.IO.Pipes;
using System.Text.Json;
using Wds.Roots.Tree;

namespace Wds.Roots.Launcher;

// Runs without a model, runtime download, registry change, or capture device.
internal static class LauncherChecks
{
    private static void Require(bool condition, string message)
    { if (!condition) throw new InvalidOperationException(message); }
    internal static async Task RunAsync()
    {
        string temp = Path.Combine(Path.GetTempPath(), "roots-launcher-check-" + Guid.NewGuid().ToString("N"));
        try
        {
            var policy = new ExperienceCaptureControl(temp);
            Require(!policy.Read().Enabled, "Fresh Experience capture must be off.");
            var enabled = policy.SetEnabled(true);
            Require(new ExperienceCaptureControl(temp).Read() == enabled, "Experience preference must persist.");
            policy.SetEnabled(false);
            Require(!policy.TryCommit(enabled.Epoch, () => throw new Exception("Stale capture committed.")), "Paused capture must reject old epoch.");
            var defaults = new DesktopController.Preferences();
            Require(!defaults.Surface && !defaults.Speech, "Fresh desktop modules must be off.");
            string[] surface = DesktopController.ValidateModule("surface", ["--capture", "--translate", "ja"]);
            string[] speech = DesktopController.ValidateModule("speech", ["--target", "en", "--discover-voices"]);
            Require(surface.SequenceEqual(["--capture", "--translate", "ja"]), "Surface profile changed.");
            Require(speech.Contains("--interpret") && speech.Contains("--no-record"), "Managed speech must not record.");
            try { DesktopController.ValidateModule("speech", ["--record"]); throw new InvalidOperationException("Recording allowed by managed defaults."); }
            catch (ArgumentException) { }
            var persisted = new DesktopController.Preferences(true, true, surface, speech);
            var read = JsonSerializer.Deserialize<DesktopController.Preferences>(JsonSerializer.Serialize(persisted))!;
            Require(read.Surface && read.Speech && read.SurfaceArguments!.SequenceEqual(surface) &&
                read.SpeechArguments!.SequenceEqual(speech), "Module preferences did not round trip.");
            using var icon = Program.LoadIcon();
            Require(icon.Width > 0 && icon.Height > 0, "Roots icon is invalid.");
            string name = "Wds.Roots.Launcher.Check." + Guid.NewGuid().ToString("N");
            using var deadline = new CancellationTokenSource(TimeSpan.FromSeconds(10));
            using var server = new NamedPipeServerStream(name, PipeDirection.InOut, 1, PipeTransmissionMode.Byte,
                PipeOptions.Asynchronous | PipeOptions.CurrentUserOnly);
            using var client = new NamedPipeClientStream(".", name, PipeDirection.InOut,
                PipeOptions.Asynchronous | PipeOptions.CurrentUserOnly);
            var accept = server.WaitForConnectionAsync(deadline.Token);
            await client.ConnectAsync(deadline.Token);
            await accept;
            using var writer = new StreamWriter(client, leaveOpen: true) { AutoFlush = true };
            using var reader = new StreamReader(server, leaveOpen: true);
            await writer.WriteLineAsync(JsonSerializer.Serialize(new Command("status")).AsMemory(), deadline.Token);
            var command = JsonSerializer.Deserialize<Command>((await reader.ReadLineAsync(deadline.Token))!);
            Require(command?.Name == "status", "Launcher command round trip failed.");
        }
        finally { if (Directory.Exists(temp)) Directory.Delete(temp, true); }
    }
}
