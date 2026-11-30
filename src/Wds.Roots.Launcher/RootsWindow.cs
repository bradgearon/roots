using System.Diagnostics;
using System.Drawing;
using System.Windows.Forms;

namespace Wds.Roots.Launcher;

// Standalone interface; it never owns a model, capture device, or Tree handle.
internal sealed class RootsWindow : Form
{
    private readonly Icon brand = Program.LoadIcon();
    private readonly Label host = new() { AutoSize = true, Text = "Connecting to Roots…" };
    private readonly Label details = new() { AutoSize = true, MaximumSize = new Size(500, 0) };
    private readonly CheckBox startup = new() { AutoSize = true, Text = "Start Roots when I sign in to Windows" };
    private readonly CheckBox surface = new() { AutoSize = true, Text = "Surface translation" };
    private readonly CheckBox speech = new() { AutoSize = true, Text = "Speech interpretation" };
    private readonly CheckBox experience = new() { AutoSize = true, Text = "Experience recording" };
    private readonly System.Windows.Forms.Timer timer = new() { Interval = 1500 };
    private bool updating;
    private readonly SemaphoreSlim requests = new(1, 1);
    internal RootsWindow()
    {
        Text = "Roots Desktop"; Icon = brand; StartPosition = FormStartPosition.CenterScreen;
        ClientSize = new Size(570, 350); MinimumSize = new Size(520, 350);
        var flow = new FlowLayoutPanel { Dock = DockStyle.Fill, FlowDirection = FlowDirection.TopDown,
            WrapContents = false, AutoScroll = true, Padding = new Padding(22) };
        var title = new Label { Text = "Roots", Font = new Font(Font.FontFamily, 22, FontStyle.Bold), AutoSize = true };
        flow.Controls.Add(title); flow.Controls.Add(host);
        flow.Controls.Add(new Label { AutoSize = true, Text = "Background service and independent desktop modules" });
        flow.Controls.Add(startup); flow.Controls.Add(surface); flow.Controls.Add(speech); flow.Controls.Add(experience);
        flow.Controls.Add(new Label { AutoSize = true, Text = "Closing this window leaves Roots running in the tray." });
        flow.Controls.Add(details);
        var actions = new FlowLayoutPanel { AutoSize = true, WrapContents = false };
        var start = new Button { Text = "Start / retry Roots", AutoSize = true };
        start.Click += async (_, _) => await Send(new("start"), true);
        var logs = new Button { Text = "Open logs", AutoSize = true };
        logs.Click += (_, _) => { string path = Wds.Roots.Host.Runtime.RootsDailyLog.DirectoryPath; Directory.CreateDirectory(path);
            using var p = Process.Start(new ProcessStartInfo(path) { UseShellExecute = true }); };
        actions.Controls.Add(start); actions.Controls.Add(logs); flow.Controls.Add(actions);
        Controls.Add(flow);
        startup.CheckedChanged += async (_, _) => { if (!updating) await Send(new(startup.Checked ? "startup-on" : "startup-off")); };
        surface.CheckedChanged += async (_, _) => { if (!updating) await Send(new(surface.Checked ? "surface-on" : "surface-off")); };
        speech.CheckedChanged += async (_, _) => { if (!updating) await Send(new(speech.Checked ? "speech-on" : "speech-off")); };
        experience.CheckedChanged += async (_, _) => { if (!updating) await Send(new(experience.Checked ? "experience-on" : "experience-off")); };
        timer.Tick += async (_, _) => await Send(new("status"));
        Shown += async (_, _) => { await Send(new("status")); timer.Start(); };
        FormClosed += (_, _) => { timer.Stop(); timer.Dispose(); brand.Dispose(); };
    }
    private async Task Send(Command command, bool start = false)
    {
        if (IsDisposed) return;
        if (command.Name == "status") { if (!requests.Wait(0)) return; }
        else await requests.WaitAsync();
        if (IsDisposed) { requests.Release(); return; }
        try
        {
            using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(40));
            Reply r = start ? await LauncherProtocol.SendOrStartAsync(command, timeout.Token)
                : await LauncherProtocol.SendAsync(command, timeout.Token);
            if (IsDisposed) return;
            if (r.Status is { } s)
            {
                updating = true;
                try
                {
                    host.Text = "Service: " + s.Host;
                    startup.Checked = s.Startup; surface.Checked = s.Surface; speech.Checked = s.Speech; experience.Checked = s.Experience;
                    details.Text = $"Surface: {s.SurfaceState}   |   Speech: {s.SpeechState}\nExperience: {s.ExperienceState}\n{s.Detail}";
                }
                finally { updating = false; }
            }
            if (!r.Ok) details.Text = r.Message;
        }
        catch (Exception e) { if (!IsDisposed) { host.Text = "Roots service unavailable"; details.Text = e.Message; } }
        finally { requests.Release(); }
    }
}
