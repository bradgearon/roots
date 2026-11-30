using System.Diagnostics;
using System.IO.Pipes;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Drawing;
using System.Windows.Forms;
using Wds.Roots.Host.Runtime;

namespace Wds.Roots.Launcher;

internal static class Program
{
    [STAThread]
    private static int Main(string[] args)
    {
        ApplicationConfiguration.Initialize();
        try
        {
            if (args is ["--tray"])
            {
                Directory.CreateDirectory(LauncherProtocol.Home);
                FileStream owner;
                try { owner = new FileStream(Path.Combine(LauncherProtocol.Home, "launcher-" + LauncherProtocol.Identity + ".lock"),
                    FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None); }
                catch (IOException) { return 0; }
                using (owner) using (var tray = new TrayContext()) Application.Run(tray);
                return 0;
            }
            if (args is ["--self-test"]) { LauncherChecks.RunAsync().GetAwaiter().GetResult(); return 0; }
            if (args is ["--ui"])
            {
                using var uiLease = new Mutex(false, @"Local\Wds.Roots.Ui." + LauncherProtocol.Identity);
                bool owned;
                try { owned = uiLease.WaitOne(0); } catch (AbandonedMutexException) { owned = true; }
                if (!owned) return 0;
                // The tray launches this role normally; direct execution also
                // starts the service without recursively opening another UI.
                using var uiDeadline = new CancellationTokenSource(TimeSpan.FromSeconds(20));
                try { LauncherProtocol.SendOrStartAsync(new("start"), uiDeadline.Token).GetAwaiter().GetResult(); }
                catch (Exception e) { RootsDailyLog.Write("Launcher", e.Message); }
                using var window = new RootsWindow();
                try { Application.Run(window); }
                finally { uiLease.ReleaseMutex(); }
                return 0;
            }
            Command command = args.Length == 0 ? new("open") : args[0] switch
            {
                "--ensure" => new("ensure"),
                "--surface" => new("surface-on", args[1..]),
                "--speech" => new("speech-on", args[1..]),
                "--surface-off" => new("surface-off"),
                "--speech-off" => new("speech-off"),
                "--experience-on" => new("experience-on"),
                "--experience-off" => new("experience-off"),
                "--quit" => new("quit"),
                _ => throw new ArgumentException("Unsupported Roots launch option.")
            };
            using var deadline = new CancellationTokenSource(TimeSpan.FromMinutes(30));
            Reply reply;
            if (command.Name == "quit")
            {
                try { reply = LauncherProtocol.SendAsync(command, deadline.Token).GetAwaiter().GetResult(); }
                catch (TimeoutException) { return 0; }
            }
            else reply = LauncherProtocol.SendOrStartAsync(command, deadline.Token).GetAwaiter().GetResult();
            if (!reply.Ok) throw new InvalidOperationException(reply.Message);
            return 0;
        }
        catch (Exception e)
        {
            RootsDailyLog.Write("Launcher", e.Message);
            if (args.Length == 0 || args[0] is not ("--ensure" or "--self-test")) MessageBox.Show(e.Message, "Roots", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
    internal static Icon LoadIcon()
    {
        using var stream = typeof(Program).Assembly.GetManifestResourceStream("Roots.ico")!;
        using var icon = new Icon(stream); return (Icon)icon.Clone();
    }
}

internal sealed class TrayContext : ApplicationContext
{
    private readonly DesktopController controller = new();
    private readonly CancellationTokenSource stop = new();
    private readonly NotifyIcon tray;
    private readonly Icon icon = Program.LoadIcon();
    private readonly System.Windows.Forms.Timer tick = new() { Interval = 1000 };
    private readonly ToolStripMenuItem surface = new("Surface translation"), speech = new("Speech interpretation"),
        experience = new("Experience recording"), startup = new("Start Roots at sign-in");
    private readonly ToolStripMenuItem status = new("Starting Roots…") { Enabled = false };
    private DesktopStatus? state;
    private Process? ui;
    private bool busy, exiting;
    private readonly Control dispatcher = new();
    internal TrayContext()
    {
        _ = dispatcher.Handle; // explicit STA dispatch target, including pipe requests
        var menu = new ContextMenuStrip();
        menu.Items.Add("Open Roots", null, (_, _) => OpenUi());
        menu.Items.Add(status); menu.Items.Add(new ToolStripSeparator());
        menu.Items.AddRange([surface, speech, experience, startup]);
        menu.Items.Add(new ToolStripSeparator());
        menu.Items.Add("Retry Roots service", null, async (_, _) => await RunCommand(new("start")));
        menu.Items.Add("Exit Roots", null, async (_, _) => await ShutdownAsync());
        surface.Click += async (_, _) => await RunCommand(new(state?.Surface == true ? "surface-off" : "surface-on"));
        speech.Click += async (_, _) => await RunCommand(new(state?.Speech == true ? "speech-off" : "speech-on"));
        experience.Click += async (_, _) => await RunCommand(new(state?.Experience == true ? "experience-off" : "experience-on"));
        startup.Click += async (_, _) => await RunCommand(new(state?.Startup == true ? "startup-off" : "startup-on"));
        tray = new NotifyIcon { Icon = icon, Text = "Roots — starting", ContextMenuStrip = menu, Visible = true };
        tray.MouseClick += (_, e) => { if (e.Button == MouseButtons.Left) OpenUi(); };
        tick.Tick += async (_, _) => await RefreshAsync();
        tick.Start();
        _ = Task.Run(ListenAsync);
        _ = RefreshAsync();
        Application.ApplicationExit += OnApplicationExit;
    }
    private void OnApplicationExit(object? sender, EventArgs e)
    {
        tray.Visible = false; stop.Cancel();
        // The OS job handles also enforce cleanup if sign-out prevents the
        // asynchronous path from finishing.
    }
    private void Apply(DesktopStatus s)
    {
        state = s; status.Text = s.Host; surface.Checked = s.Surface; speech.Checked = s.Speech;
        experience.Checked = s.Experience; startup.Checked = s.Startup;
        tray.Text = "Roots — " + s.Host;
    }
    private async Task RefreshAsync()
    {
        if (busy || exiting) return;
        busy = true;
        try
        {
            await controller.TickAsync();
            var result = await controller.ExecuteAsync(new("status"), stop.Token);
            if (result.Status != null && !exiting) Apply(result.Status);
        }
        catch (OperationCanceledException) { }
        catch (Exception e) { RootsDailyLog.Write("Launcher", e.Message); }
        finally { busy = false; }
    }
    private async Task RunCommand(Command command)
    {
        if (exiting) return;
        try
        {
            var reply = await controller.ExecuteAsync(command, stop.Token);
            if (reply.Status != null && !exiting) Apply(reply.Status);
            if (!reply.Ok) tray.ShowBalloonTip(4000, "Roots", reply.Message, ToolTipIcon.Error);
        }
        catch (OperationCanceledException) { }
        catch (Exception e) { if (!exiting) tray.ShowBalloonTip(4000, "Roots", e.Message, ToolTipIcon.Error); }
    }
    private void OpenUi()
    {
        try
        {
            if (ui is { HasExited: false })
            {
                ui.Refresh(); nint handle = ui.MainWindowHandle;
                if (handle != 0) { ShowWindow(handle, 9); SetForegroundWindow(handle); }
                return;
            }
            ui?.Dispose();
            ui = Process.Start(new ProcessStartInfo(LauncherProtocol.Executable) { UseShellExecute = false, ArgumentList = { "--ui" } });
        }
        catch (Exception e) { tray.ShowBalloonTip(4000, "Roots", e.Message, ToolTipIcon.Error); }
    }
    [DllImport("user32.dll")] private static extern bool ShowWindow(nint hwnd, int command);
    [DllImport("user32.dll")] private static extern bool SetForegroundWindow(nint hwnd);
    private async Task ListenAsync()
    {
        while (!stop.IsCancellationRequested)
        {
            var pipe = new NamedPipeServerStream(LauncherProtocol.Name, PipeDirection.InOut, 8,
                PipeTransmissionMode.Byte, PipeOptions.Asynchronous | PipeOptions.CurrentUserOnly);
            try { await pipe.WaitForConnectionAsync(stop.Token); }
            catch (OperationCanceledException) { pipe.Dispose(); break; }
            catch (Exception e) { pipe.Dispose(); RootsDailyLog.Write("Launcher", e.Message); break; }
            _ = HandleAsync(pipe);
        }
    }
    private async Task HandleAsync(NamedPipeServerStream pipe)
    {
        using (pipe)
        {
            try
            {
                using var deadline = CancellationTokenSource.CreateLinkedTokenSource(stop.Token);
                deadline.CancelAfter(TimeSpan.FromMinutes(30));
                using var reader = new StreamReader(pipe, Encoding.UTF8, false, 4096, true);
                using var writer = new StreamWriter(pipe, new UTF8Encoding(false), 4096, true) { AutoFlush = true };
                string? line = await reader.ReadLineAsync(deadline.Token);
                var command = line is { Length: <= 8192 } ? JsonSerializer.Deserialize<Command>(line) : null;
                Reply reply;
                if (command == null) reply = new(false, "Invalid request.");
                else if (command.Name == "open")
                {
                    dispatcher.BeginInvoke((Action)OpenUi);
                    reply = await controller.ExecuteAsync(new("start"), deadline.Token);
                }
                else if (command.Name == "quit")
                {
                    await writer.WriteLineAsync(JsonSerializer.Serialize(new Reply(true)));
                    dispatcher.BeginInvoke((Action)(async () => await ShutdownAsync())); return;
                }
                else reply = await controller.ExecuteAsync(command, deadline.Token);
                await writer.WriteLineAsync(JsonSerializer.Serialize(reply).AsMemory(), deadline.Token);
            }
            catch (Exception e) when (e is IOException or OperationCanceledException or JsonException or InvalidOperationException) { }
        }
    }
    private async Task ShutdownAsync()
    {
        if (exiting) return;
        exiting = true; tick.Stop(); stop.Cancel(); tray.Visible = false;
        try { await controller.DisposeAsync(); }
        finally { ExitThread(); }
    }
    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            Application.ApplicationExit -= OnApplicationExit;
            stop.Cancel(); tick.Dispose(); tray.Visible = false; tray.ContextMenuStrip?.Dispose();
            tray.Dispose(); icon.Dispose(); ui?.Dispose(); dispatcher.Dispose();
        }
        base.Dispose(disposing);
    }
}
