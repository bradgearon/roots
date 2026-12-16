using System.Diagnostics;

namespace Wds.Roots.Lotus;

// A resident desktop entry point. Windows are optional; the tray owns the host
// lifetime and no model is started by opening another Lotus window.
internal sealed class RootsTrayContext:ApplicationContext
{
    readonly NotifyIcon tray;
    readonly ToolStripMenuItem status=new("Starting Roots…"){Enabled=false};
    readonly System.Windows.Forms.Timer timer=new(){Interval=1000};
    readonly string[] args;
    readonly string repository=Directory.GetCurrentDirectory();
    Process? host;
    bool quitting;
    DevelopmentLotusWindow? programming;
    CognitiveLotusWindow? cognitive;
    PoeticLotusWindow? poetic;

    internal RootsTrayContext(string[] args)
    {
        this.args=args;
        var menu=new ContextMenuStrip();
        menu.Items.Add(status);menu.Items.Add(new ToolStripSeparator());
        menu.Items.Add("Programming Lotus",null,(_,_)=>OpenProgramming());
        menu.Items.Add("Cognitive Lotus",null,(_,_)=>OpenCognitive());
        menu.Items.Add("Poetic Lotus",null,(_,_)=>OpenPoetic());
        menu.Items.Add("Open logs",null,(_,_)=>OpenLogs());
        menu.Items.Add("Start host",null,(_,_)=>StartHost());
        menu.Items.Add(new ToolStripSeparator());
        menu.Items.Add("Exit Roots",null,async(_,_)=>await QuitAsync());
        tray=new NotifyIcon{Icon=SystemIcons.Application,Text="Roots · starting",ContextMenuStrip=menu,Visible=true};
        tray.DoubleClick+=(_,_)=>OpenProgramming();
        timer.Tick+=(_,_)=>UpdateStatus();
        timer.Start();
        StartHost();
    }

    string LogDirectory=>Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"Roots","logs");
    void OpenLogs()
    {
        Directory.CreateDirectory(LogDirectory);
        Process.Start(new ProcessStartInfo(LogDirectory){UseShellExecute=true});
    }
    void Log(string? text)
    {
        if(text==null)return;
        try{
            lock(this){
                Directory.CreateDirectory(LogDirectory);
                File.AppendAllText(Path.Combine(LogDirectory,"desktop-tray.log"),DateTimeOffset.Now.ToString("O")+" "+text+Environment.NewLine);
            }
        }catch(IOException){}catch(UnauthorizedAccessException){}
    }
    void StartHost()
    {
        if(quitting||host is {HasExited:false})return;
        try{
            host?.Dispose();host=null;
            string dll=Path.Combine(repository,"src","Wds.Roots.Host","bin","Release","net9.0","Wds.Roots.Host.dll");
            if(!File.Exists(dll))throw new FileNotFoundException("Build the Roots desktop host first.",dll);
            var start=new ProcessStartInfo("dotnet"){WorkingDirectory=repository,UseShellExecute=false,CreateNoWindow=true,
                RedirectStandardInput=true,RedirectStandardOutput=true,RedirectStandardError=true};
            start.ArgumentList.Add(dll);start.ArgumentList.Add("--tray-owned");
            foreach(string argument in args)start.ArgumentList.Add(argument);
            var p=new Process{StartInfo=start};
            p.OutputDataReceived+=(_,e)=>Log(e.Data);
            p.ErrorDataReceived+=(_,e)=>Log(e.Data);
            try{
                if(!p.Start())throw new IOException("Could not start Roots.");
                host=p;p.BeginOutputReadLine();p.BeginErrorReadLine();
            }catch{p.Dispose();host=null;throw;}
            UpdateStatus();
        }catch(Exception e){
            status.Text="Host start failed";tray.Text="Roots · start failed";Log(e.ToString());
            tray.ShowBalloonTip(5000,"Roots",e.Message,ToolTipIcon.Error);
        }
    }
    void UpdateStatus()
    {
        if(quitting)return;
        bool running=host is {HasExited:false};
        status.Text=running?"Host running · PID "+host!.Id:"Host stopped";
        tray.Text=running?"Roots · host running":"Roots · host stopped";
    }
    void OpenProgramming()
    {
        if(programming==null||programming.IsDisposed)programming=new DevelopmentLotusWindow();
        programming.Show();programming.WindowState=FormWindowState.Normal;programming.Activate();
    }
    void OpenCognitive()
    {
        if(cognitive==null||cognitive.IsDisposed)cognitive=new CognitiveLotusWindow();
        cognitive.Show();cognitive.WindowState=FormWindowState.Normal;cognitive.Activate();
    }
    void OpenPoetic()
    {
        if(poetic==null||poetic.IsDisposed)poetic=new PoeticLotusWindow();
        poetic.Show();poetic.WindowState=FormWindowState.Normal;poetic.Activate();
    }
    async Task QuitAsync()
    {
        if(quitting)return;
        quitting=true;timer.Stop();status.Text="Stopping Roots…";
        try{
            programming?.Close();cognitive?.Close();poetic?.Close();
            if(host is {HasExited:false}){
                try{await host.StandardInput.WriteLineAsync("stop");host.StandardInput.Close();}
                catch(IOException){}
                try{await host.WaitForExitAsync().WaitAsync(TimeSpan.FromSeconds(25));}
                catch(TimeoutException){if(!host.HasExited)host.Kill(entireProcessTree:true);}
            }
        }catch(Exception e){Log(e.ToString());}
        finally{ExitThread();}
    }
    protected override void ExitThreadCore()
    {
        timer.Dispose();tray.Visible=false;tray.ContextMenuStrip?.Dispose();tray.Dispose();
        host?.Dispose();base.ExitThreadCore();
    }
}
