// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using Wds.Roots.Tree;
using Wds.Roots.Host.Runtime;
using Wds.Roots.Api.Surface;

if (!OperatingSystem.IsWindows()) { Console.Error.WriteLine("Surface requires Windows."); return 2; }
var home = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
if (string.IsNullOrWhiteSpace(home)) return 2;
var directory = Path.Combine(home, "Roots", "Experience");
var database = Path.Combine(directory, "experience.db");
var control = new ExperienceCaptureControl(directory);
try
{
    if (args.Length == 0) args = ["--capture"];
    if(args[0] is "--pause" or "--resume"){
        if(args.Length!=1)return Usage();
        control.SetEnabled(args[0]=="--resume");
        var state=control.Status();
        if(state.WatcherRunning&&!state.SupportsPause)
            Console.WriteLine("Setting saved. Restart the older Surface watcher with Ctrl+C to apply it.");
        else if(!state.Enabled&&state.WorkerActive&&!state.TranslationActive)
            Console.WriteLine("Experience recording off. Observation-only reader is stopping.");
        else
            Console.WriteLine(CaptureStatusText(state));
        return 0;
    }
    if(args[0]=="--status"&&args.Length==1)Console.WriteLine(CaptureStatusText(control.Status()));
    if (args[0] is "--status" or "--search" or "--backup")
    {
        if ((args[0] is "--status" or "--backup") && args.Length != 1 || args[0] == "--search" && args.Length != 2) return Usage();
        if (!File.Exists(database)) { Console.WriteLine("No private Experience Tree yet."); return 0; }
        if(args[0]=="--backup"){
            long revision=ExperienceSnapshots.Backup(database);
            Console.WriteLine($"Consistent Experience backup (revision {revision}): {ExperienceSnapshots.BackupPath(database)}");
            return 0;
        }
        using var tree = new NativeTree(database);
        Console.WriteLine($"Private Experience Tree: {tree.Count()} fragments.");
        if(args[0]=="--status"){
            var diagnostic=Path.Combine(directory,"surface-diagnostics.txt");
            if(File.Exists(diagnostic))Console.WriteLine(SafeConsole(File.ReadAllText(diagnostic)));
            Console.WriteLine("Database: "+database);
            foreach(var file in new[]{"experience.backup.db","experience.weights.gguf","experience.content.gguf"}){
                var path=Path.Combine(directory,file);
                Console.WriteLine((File.Exists(path)?"Available: ":"Not generated: ")+path);
            }
        }
        if (args[0] == "--search")
        {
            foreach (var record in tree.RecordsByTime(args[1], limit: 50).GroupBy(x => x.MasterSequence))
            {
                var body = record.FirstOrDefault(x => x.Fragment.Source == "record.experience.body")?.Fragment;
                var app = record.FirstOrDefault(x => x.Fragment.Source == "record.experience.process")?.Fragment.Body;
                if (body != null)
                    Console.WriteLine($"{DateTimeOffset.FromUnixTimeMilliseconds(body.ObservedMs).ToLocalTime():g} [{app}] {SafeConsole(body.Body)}");
            }
        }
        return 0;
    }
    if (args[0] != "--capture" || (!ManagedShutdown.Active && (Console.IsInputRedirected || Console.IsOutputRedirected))) return Usage();
    var excluded = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
    bool noOcr = false, diagnostics = false, softwareOverlay = false, overlayProbe = false, overlayDebug = false, recordOverlay = false;
    string? targetLanguage=null, ocrLanguage=null;
    for (int i = 1; i < args.Length; i++)
    {
        if (args[i] == "--translate" && i+1<args.Length && SurfaceWire.LanguageValid(args[i+1].ToLowerInvariant()))
            targetLanguage=args[++i].ToLowerInvariant();
        else if (args[i] == "--ocr-lang" && i+1<args.Length && args[i+1].ToLowerInvariant() is ("ja" or "en"))
            ocrLanguage=args[++i].ToLowerInvariant();
        else if (args[i] == "--overlay-probe") overlayProbe=true;
        else if (args[i] is "--overlay-debug" or "--debug") {overlayDebug=true;diagnostics=true;}
        else if (args[i] == "--record-overlay") recordOverlay=true;
        else if (args[i] == "--software-overlay") softwareOverlay=true;
        else if (args[i] == "--diagnostics") diagnostics = true;
        else if (args[i] == "--no-ocr") noOcr = true;
        else if (args[i] == "--ocr") noOcr = false;
        else if (args[i] == "--exclude" && i + 1 < args.Length && SurfaceObservation.ValidProcess(args[i + 1]))
            excluded.Add(args[++i]);
        else return Usage();
    }
    if (excluded.Count > 64 || (targetLanguage!=null&&noOcr) || ((softwareOverlay||overlayProbe||overlayDebug||recordOverlay)&&targetLanguage==null)) return Usage();
    string? ocrProfile=ocrLanguage==null?Environment.GetEnvironmentVariable("ROOTS_OCR_LANG"):ocrLanguage=="ja"?"jpn+eng":"eng";
    if(string.IsNullOrWhiteSpace(ocrProfile)&&targetLanguage!=null)ocrProfile="jpn+eng";
    Console.WriteLine("Roots follows eligible foreground windows automatically. Experience recording is independent of live translation.");
    Console.WriteLine("No applications are excluded by name unless you explicitly specify an exclusion. Protected surfaces and sensitive controls remain excluded.");
    Console.WriteLine("Screen text can contain confidential information. Stop Surface entirely to stop both recording and live translation.");
    var executable = Environment.GetEnvironmentVariable("ROOTS_SURFACE_AGENT");
    if (string.IsNullOrWhiteSpace(executable) || !Path.IsPathFullyQualified(executable) || !File.Exists(executable))
        throw new InvalidOperationException("Surface agent missing; use launch-surface.cmd.");
    Directory.CreateDirectory(directory);
    // Separate database, separate handle; no DesktopTreeService or Mesh catalog references.
    using var lease = new FileStream(Path.Combine(directory, "capture.lock"), FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None);
    var devicePath = Path.Combine(directory, "device-id.txt");
    if (!File.Exists(devicePath)) File.WriteAllText(devicePath, Guid.NewGuid().ToString("N"), Encoding.ASCII);
    var device = Guid.Parse(File.ReadAllText(devicePath));
    using var cancellation = new CancellationTokenSource();
    using var shutdown = new ConsoleShutdown(cancellation, "Roots Surface", TimeSpan.FromSeconds(5));
    ManagedShutdown.Watch(cancellation, () => shutdown.BeginShutdown());
    using var privateTree = new NativeTree(database);
    // The enclosing finally arms the deadline before the using declarations
    // dispose the database and lease, even if startup fails after Tree open.
    try{
    Console.WriteLine($"Roots Tree DLL owner: Surface receiver PID {Environment.ProcessId}.");
    var initial=control.Read();
    string watcherRun=Guid.NewGuid().ToString("N");
    control.PublishWorker(new(watcherRun,excluded.ToArray(),initial.Epoch==""?Guid.Empty.ToString("N"):initial.Epoch,false,
        ControlVersion:2,ExperienceReady:false));
    Console.WriteLine("Roots Surface — ready. Ctrl+C stops the watcher.");
    Console.WriteLine("Pause or resume Experience recording from the Roots extension or launch-surface.cmd --pause / --resume. This does not stop live translation.");
    Console.WriteLine(noOcr ? "UI Automation static text only." : "UI Automation and window OCR where available.");
    if(targetLanguage!=null)Console.WriteLine("Live visual replacement: "+targetLanguage+" (requires local Roots host on 8224).");
    if(!string.IsNullOrWhiteSpace(ocrProfile))Console.WriteLine("Roots OCR source profile: "+ocrProfile+" (not the translation target).");
    if(overlayProbe)Console.WriteLine("Roots overlay probe enabled: a small marker tests display independently of translation.");
    if(overlayDebug)Console.WriteLine("Roots debug overlay: retained detector boxes, live elements and discovery status.");
    if(targetLanguage!=null)Console.WriteLine("Roots overlay is recordable: display screenshots and recordings may include translations.");
    Console.WriteLine("Only semantic text and activity enter the private Tree. No media file or network upload.");
    Console.WriteLine("Coverage diagnostics are recorded separately. Use --status or --diagnostics to inspect them.");
    var backupTask=Task.Run(()=>MaintainBackups(database,cancellation.Token));
    long sequence=0,textEvents=0,activityEvents=0;
    bool announcedPause=false;
    try{
        while(!cancellation.IsCancellationRequested){
            var policy=control.Read();
            bool translating=targetLanguage!=null;
            if(!policy.Enabled&&!translating){
                if(!announcedPause){Console.WriteLine("Experience recording paused; no live translation requested.");announcedPause=true;}
                await Task.Delay(200,cancellation.Token);continue;
            }
            announcedPause=false;
            // The process and translation cache survive recording changes.
            // Storage gets a distinct run only when the native reader applies
            // a new epoch, never when an old queued observation arrives.
            Guid run=Guid.Empty;
            string appliedEpoch="-";
            string requestedEpoch=policy.Enabled?policy.Epoch:"-";
            var descriptor=new ExperienceCaptureControl.Worker(watcherRun,excluded.ToArray(),
                policy.Epoch==""?Guid.Empty.ToString("N"):policy.Epoch,true,
                ControlVersion:2,TranslationActive:translating,ExperienceReady:false);
            using var childJob=ChildProcessJob.Create();
            using var pass=CancellationTokenSource.CreateLinkedTokenSource(cancellation.Token);
            var start=new ProcessStartInfo(executable){
                UseShellExecute=false,CreateNoWindow=true,RedirectStandardInput=true,
                RedirectStandardOutput=true,RedirectStandardError=true,StandardOutputEncoding=new UTF8Encoding(false,true),
                StandardInputEncoding=new UTF8Encoding(false,true)
            };
            start.ArgumentList.Add("--experience-epoch");start.ArgumentList.Add(requestedEpoch);
            if(noOcr)start.ArgumentList.Add("--no-ocr");
            if(targetLanguage!=null)start.ArgumentList.Add(softwareOverlay?"--software-overlay":"--present");
            if(!string.IsNullOrWhiteSpace(ocrProfile))start.Environment["ROOTS_OCR_LANG"]=ocrProfile;
            if(overlayProbe)start.ArgumentList.Add("--overlay-probe");
            if(overlayDebug)start.ArgumentList.Add("--overlay-debug");
            // All presentation windows are recordable; the old flag is accepted only for compatibility.
            foreach(var name in excluded){start.ArgumentList.Add("--exclude");start.ArgumentList.Add(name);}
            Process? child=null;
            Task? monitor=null;
            SurfaceTextClient? presentation=null;
            try{
                void StartChild(){
                    child=Process.Start(start)??throw new InvalidOperationException("Cannot start Surface agent.");
                    childJob.Attach(child);
                    descriptor=descriptor with {ProcessId=child.Id,ProcessStartTicks=child.StartTime.ToUniversalTime().Ticks};
                    control.PublishWorker(descriptor);
                }
                // Observation-only mode still stops the reader when paused.
                // A translation-enabled watcher is not gated by storage.
                if(translating)StartChild();
                else if(!control.TryCommit(policy.Epoch,StartChild))continue;
                var active=child!;
                var commands=new SurfaceCommandWriter(active.StandardInput);
                if(translating)presentation=new SurfaceTextClient(commands,targetLanguage!,
                    Path.Combine(home,"Roots","translation-token.txt"),pass.Token);
                active.ErrorDataReceived+=(_,e)=>{
                    if(e.Data is { } line&&line.StartsWith("Surface: ",StringComparison.Ordinal)){
                        var message=line.Length<=512?line:line[..512];
                        try{File.WriteAllText(Path.Combine(directory,"surface-diagnostics.txt"),message);}catch(IOException){}
                        if(diagnostics)Console.Error.WriteLine(message);
                    }
                };
                active.BeginErrorReadLine();
                Console.WriteLine($"Surface reader active. Native agent PID {active.Id}. Live translation {(translating?"on":"off")}.");
                monitor=WatchCapturePolicy(control,requestedEpoch,translating,commands,pass);
                while(!pass.IsCancellationRequested){
                    var line=await active.StandardOutput.ReadLineAsync().WaitAsync(pass.Token);
                    if(line==null)break;
                    // Native stdout is ordered: a boundary precedes every
                    // observation of that epoch. No old frame is relabeled.
                    if(line.StartsWith("@experience\t",StringComparison.Ordinal)){
                        var epoch=line[12..];
                        if(epoch!="-"&&!Guid.TryParseExact(epoch,"N",out _))
                            throw new InvalidDataException("Invalid native Experience epoch.");
                        appliedEpoch=epoch;run=Guid.Empty;
                        if(epoch=="-"){
                            descriptor=descriptor with {ExperienceReady=false};
                            control.PublishWorker(descriptor);
                            Console.WriteLine(translating?"Experience recording paused; live translation remains active.":"Experience recording paused.");
                        }else{
                            var nextRun=Guid.NewGuid();
                            // Only authorize the browser/desktop generation if
                            // this acknowledgement is still the saved epoch.
                            if(control.TryCommit(epoch,()=>{
                                descriptor=descriptor with{Run=nextRun.ToString("N"),Epoch=epoch,ExperienceReady=true};
                                control.PublishWorker(descriptor);
                            })){
                                run=nextRun;
                                Console.WriteLine("Experience recording active.");
                            }
                        }
                        continue;
                    }
                    if(presentation?.Consume(line)==true)continue;
                    if(pass.IsCancellationRequested)break;
                    // Paused content is not parsed, queued or persisted.
                    if(appliedEpoch=="-"||run==Guid.Empty)continue;
                    var observation=SurfaceObservation.Parse(line,excluded);
                    if(observation.IsOwnDiagnostic())continue;
                    if(!control.TryCommit(appliedEpoch,()=>{
                        privateTree.Observe(observation.ToRows(device,run,++sequence));
                    })){
                        if(!translating){pass.Cancel();break;}
                        // Stay alive; the next ordered boundary will install
                        // a new run when recording resumes.
                        run=Guid.Empty;continue;
                    }
                    if(observation.Kind is "uia" or "ocr")textEvents++;else activityEvents++;
                    if(diagnostics&&(sequence==1||sequence%100==0))
                        Console.WriteLine($"Surface: {textEvents} text events, {activityEvents} activity intervals committed.");
                }
                if(!pass.IsCancellationRequested){
                    await active.WaitForExitAsync(pass.Token);
                    throw new InvalidOperationException("Surface agent exited: "+active.ExitCode);
                }
            }catch(OperationCanceledException) when(pass.IsCancellationRequested){}
             catch{shutdown.BeginShutdown();throw;}
            finally{
                // Stop accepting new work first. On Windows the non-inherited
                // job handle owns this child and its descendants. Closing the
                // pipe or awaiting a translation must not be a prerequisite
                // for stopping a stuck native reader.
                var cancelling=pass.CancelAsync();
                try{
                    try{
                        if(child!=null&&!child.HasExited)
                            child.Kill(entireProcessTree:true);
                    }catch(InvalidOperationException) when(child?.HasExited==true){}
                    finally{childJob.Dispose();}
                    if(child!=null&&!child.WaitForExit(2000)){
                        shutdown.BeginShutdown();
                        throw new InvalidOperationException("Native Surface reader did not stop.");
                    }
                }finally{
                    try{
                        await cancelling;
                        if(presentation!=null)await presentation.DisposeAsync();
                        if(monitor!=null)await monitor;
                    }finally{
                        if(child!=null){
                            // The process has been asked to exit before its
                            // streams are disposed; a pending pipe writer
                            // cannot keep the native job alive.
                            try{child.StandardInput.Dispose();}catch(IOException){}
                            finally{child.Dispose();}
                        }
                    }
                }
                control.PublishWorker(descriptor with {Active=false,ExperienceReady=false,TranslationActive=false});
            }
        }
    }catch(OperationCanceledException) when(cancellation.IsCancellationRequested){}
    finally{
        shutdown.BeginShutdown();
        await cancellation.CancelAsync();
        // Do not abandon a native SQLite backup on a thread-pool task.
        // Let it release its own SafeHandle; the process watchdog bounds
        // shutdown if native I/O does not finish.
        try{await backupTask;}
        catch(OperationCanceledException) when(cancellation.IsCancellationRequested){}
        privateTree.Dispose();
        Console.WriteLine($"Capture stopped. {textEvents} text events, {activityEvents} activity intervals committed.");
        Console.WriteLine($"Roots Surface Tree handles disposed; receiver exiting (PID {Environment.ProcessId}).");
    }
    return 0;
    }finally{shutdown.BeginShutdown();}
}
catch (Exception e)
{
    // Do not log raw text or pipe payloads on failure.
    Console.Error.WriteLine("Surface failed: " + e.GetType().Name);
    return 1;
}

static string CaptureStatusText(ExperienceCaptureControl.CaptureStatus state)
{
    if(state.WatcherRunning&&!state.SupportsPause)return "Experience watcher needs restart to support pause.";
    if(!state.WatcherRunning)return state.Enabled
        ?"Experience capture off; Surface stopped. Capture will resume on next launch."
        :"Experience capture off; Surface stopped and automatic capture disabled.";
    if(!state.Enabled)return state.TranslationActive
        ?"Experience recording paused; live translation remains active."
        :state.WorkerActive?"Experience recording off; observation-only reader stopping.":"Experience recording paused.";
    return state.CaptureActive?"Experience capture active.":"Experience capture starting.";
}

static async Task WatchCapturePolicy(ExperienceCaptureControl control,string epoch,bool translating,
    SurfaceCommandWriter commands,CancellationTokenSource pass)
{
    try{
        while(!pass.IsCancellationRequested){
            await Task.Delay(150,pass.Token);
            ExperienceCaptureControl.Setting state;
            try{state=control.Read();}
            catch(TimeoutException){state=new(false,"");}
            string next=state.Enabled?state.Epoch:"-";
            if(next==epoch)continue;
            if(!translating){pass.Cancel();return;}
            // Only the native Experience lane changes. Translation's lifetime
            // and socket token are never cancelled by a policy transition.
            await commands.SendAsync("E\t"+next,pass.Token);
            epoch=next;
        }
    }catch(OperationCanceledException) when(pass.IsCancellationRequested){}
    catch(Exception){pass.Cancel();} // a broken control pipe is a reader failure
}

static async Task MaintainBackups(string database,CancellationToken ct)
{
    try{
        // Initial backup after capture has started, then a rolling refresh.
        await Task.Delay(TimeSpan.FromMinutes(1),ct);
        long last=-1;
        while(!ct.IsCancellationRequested){
            try{
                long revision;
                using(var tree=new NativeTree(database))revision=tree.Revision();
                if(revision!=last)last=ExperienceSnapshots.Backup(database);
            }catch(Exception e){Console.Error.WriteLine("Experience backup failed: "+e.GetType().Name);}
            await Task.Delay(TimeSpan.FromMinutes(15),ct);
        }
    }catch(OperationCanceledException) when(ct.IsCancellationRequested){}
}

static string SafeConsole(string s) => string.Concat(s.Select(c => char.IsControl(c) ? ' ' : c));
static int Usage()
{
    Console.WriteLine("launch-surface.cmd [--capture [--no-ocr] [--diagnostics] [--ocr-lang ja|en] [--translate en [--software-overlay] [--overlay-probe] [--overlay-debug|--debug]] [--exclude app.exe]]");
    Console.WriteLine("launch-surface.cmd --status");
    Console.WriteLine("launch-surface.cmd --pause");
    Console.WriteLine("launch-surface.cmd --resume");
    Console.WriteLine("launch-surface.cmd --backup");
    Console.WriteLine("launch-surface.cmd --search \"text\"");
    return 2;
}

internal sealed record SurfaceObservation(string Kind, ulong Session, uint Pid, ulong Created, ulong Window,
    long StartUtc, long EndUtc, long StartMono, long EndMono, string ProcessName, int[] Bounds, string Text)
{
    internal static bool ValidProcess(string name) =>
        name.Length is > 4 and <= 128 && name.EndsWith(".exe", StringComparison.OrdinalIgnoreCase) &&
        !name.Any(c => char.IsControl(c) || c is '/' or '\\' or ':' or '*' or '?');
    public static SurfaceObservation Parse(string line, IReadOnlySet<string> excluded)
    {
        if (line.Length > 18000) throw new InvalidDataException("Oversized Surface event.");
        var p = line.Split('\t');
        if (p.Length != 12 || p[0] is not ("uia" or "ocr" or "focused" or "idle"))
            throw new InvalidDataException("Unknown Surface event.");
        static long Signed(string s) => long.Parse(s, NumberStyles.None, CultureInfo.InvariantCulture);
        static ulong Unsigned(string s) => ulong.Parse(s, NumberStyles.None, CultureInfo.InvariantCulture);
        static string Decode(string s) => new UTF8Encoding(false, true).GetString(Convert.FromHexString(s));
        var session = Unsigned(p[1]);
        var pid = uint.Parse(p[2], NumberStyles.None, CultureInfo.InvariantCulture);
        var created = Unsigned(p[3]);
        var window = Unsigned(p[4]);
        var start = Signed(p[5]); var end = Signed(p[6]);
        var startMono = Signed(p[7]); var endMono = Signed(p[8]);
        var process = Decode(p[9]); var text = Decode(p[11]);
        var bounds = p[10].Split(',').Select(x => int.Parse(x, CultureInfo.InvariantCulture)).ToArray();
        bool activity = p[0] is "focused" or "idle";
        if (session == 0 || pid == 0 || created == 0 || window == 0 || !ValidProcess(process) || excluded.Contains(process) ||
            start < 0 || end < start || end > DateTimeOffset.UtcNow.AddMinutes(1).ToUnixTimeMilliseconds() ||
            startMono < 0 || endMono < startMono || endMono - startMono > 15_000_000 ||
            bounds.Length != 4 || bounds[2] < bounds[0] || bounds[3] < bounds[1] ||
            string.IsNullOrWhiteSpace(text) || text.Contains('\0') || Encoding.UTF8.GetByteCount(text) > 8192 ||
            (!activity && (start != end || startMono != endMono)))
            throw new InvalidDataException("Invalid Surface event.");
        return new(p[0], session, pid, created, window, start, end, startMono, endMono, process, bounds, text);
    }
    internal bool IsOwnDiagnostic()
    {
        if(Kind is not ("uia" or "ocr"))return false;
        string text=Text.Trim();
        return text.StartsWith("Surface: process ",StringComparison.OrdinalIgnoreCase)||
            text.StartsWith("Surface: overlay ",StringComparison.OrdinalIgnoreCase)||
            text.StartsWith("Surface translation:",StringComparison.OrdinalIgnoreCase)||
            text.StartsWith("Surface: Tesseract ",StringComparison.OrdinalIgnoreCase)||
            text.StartsWith("Surface: Windows OCR ",StringComparison.OrdinalIgnoreCase)||
            text.StartsWith("Surface: OCR backend ",StringComparison.OrdinalIgnoreCase)||
            text.StartsWith("Surface: tracking ",StringComparison.OrdinalIgnoreCase)||
            text.StartsWith("Surface: detector ",StringComparison.OrdinalIgnoreCase)||
            text.StartsWith("Surface: activity ",StringComparison.OrdinalIgnoreCase)||
            text.StartsWith("Surface: discovery ",StringComparison.OrdinalIgnoreCase)||
            text.StartsWith("Roots debug |",StringComparison.OrdinalIgnoreCase)||
            text.StartsWith("Surface: no OCR engine",StringComparison.OrdinalIgnoreCase)||
            text.Contains("events accepted into private Tree",StringComparison.OrdinalIgnoreCase)||
            text.Contains("activity intervals committed.",StringComparison.OrdinalIgnoreCase)||
            text.Contains("safety-query-unavailable",StringComparison.OrdinalIgnoreCase)&&text.Contains("OCR",StringComparison.OrdinalIgnoreCase);
    }
    public IReadOnlyList<Observation> ToRows(Guid device, Guid run, long sequence)
    {
        string root = $"local:experience:{device:N}:{run:N}";
        string id = $"{root}:event:{sequence}";
        string parent = $"{root}:session:{Session}";
        bool activity = Kind is "focused" or "idle";
        var result = new List<Observation>();
        void Add(string role, string value) => result.Add(new("record.experience." + role, id, value, "", EndUtc));
        Add("body", activity ? $"{ProcessName}: {Kind}" : Text);
        Add("kind", activity ? "activity.interval" : "observation");
        Add("process", ProcessName);
        Add("parent", parent);
        // UIA and OCR observations emitted by one foreground read share this
        // stable screen identity, even when wall-clock timestamps collide.
        if (!activity) Add("screen", $"{parent}:screen:{StartMono}");
        Add("origin", activity ? "windows.foreground" : "windows." + Kind);
        Add("interval", JsonSerializer.Serialize(new { version = 1, startUtcMs = StartUtc, endUtcMs = EndUtc,
            startMonotonicUs = StartMono, endMonotonicUs = EndMono, state = activity ? Kind : "observed" }));
        Add("evidence", JsonSerializer.Serialize(new { version = 1, processInstance = $"{Pid}:{Created}",
            windowInstance = $"{Session}:{Window}", boundsPx = Bounds,
            coordinateSpace = Kind == "ocr" ? "capture-frame" : Kind == "uia" ? "desktop" : "none",
            method = Kind, confidence = (double?)null }));
        return result;
    }
}
