// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Diagnostics;
using System.Net.Http.Json;
using System.Text.Json;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Lotus;

internal sealed class PoeticLotusWindow:Form
{
    static readonly JsonSerializerOptions Json=new(JsonSerializerDefaults.Web);
    static string Base=>LotusNodeInstance.AdminBase+"lotus/poetic/";
    readonly TextBox engine=new(){Dock=DockStyle.Fill};
    readonly TextBox model=new(){Dock=DockStyle.Fill};
    readonly TextBox stateProfile=new(){Dock=DockStyle.Fill,MaxLength=128};
    readonly CheckBox pagedValues=new(){Text="Demand-page native K/V (CUDA default; CPU V-only fallback)",Checked=true,AutoSize=true};
    readonly NumericUpDown questPages=new(){Minimum=0,Maximum=256,Value=16,Width=100};
    readonly CheckBox gpu=new(){Text="CUDA GPU inference (uncheck for CPU fallback)",Checked=true,AutoSize=true};
    readonly CheckBox retainPages=new(){Text="Allow this peer to retain verified pages for up to 24 hours (both devices must opt in)",AutoSize=true};
    readonly ComboBox peers=new(){Dock=DockStyle.Fill,DropDownStyle=ComboBoxStyle.DropDownList};
    readonly Label status=new(){AutoSize=true,MaximumSize=new Size(940,0),Text="Refresh to see private Axons."};
    readonly TextBox title=new(){Dock=DockStyle.Fill,MaxLength=160,Text="A light beneath the roots"};
    readonly TextBox notes=new(){Dock=DockStyle.Fill,Multiline=true,ScrollBars=ScrollBars.Vertical,MaxLength=6000};
    readonly NumericUpDown optionalBudget=new(){Minimum=0,Maximum=100,Value=70,Width=100};
    readonly TextBox transcript=new(){Dock=DockStyle.Fill,Multiline=true,ReadOnly=true,ScrollBars=ScrollBars.Both,WordWrap=true};
    readonly TextBox telemetry=new(){Dock=DockStyle.Fill,Multiline=true,ReadOnly=true,ScrollBars=ScrollBars.Vertical,WordWrap=true};
    readonly Button prepare=new(){Text="Prepare this model",AutoSize=true};
    readonly Button arm=new(){Text="Arm as worker (one run)",AutoSize=true};
    readonly Button run=new(){Text="Run two writers",AutoSize=true};
    readonly Button refresh=new(){Text="Refresh status / Axons",AutoSize=true};
    readonly Button stop=new(){Text="Stop / disarm",AutoSize=true};
    readonly Button folder=new(){Text="Open saved runs",AutoSize=true};
    CancellationTokenSource? operation;
    bool running,preparing;
    sealed record Peer(string Pin,string Host)
    {
        public override string ToString()=>Host+" · "+Pin[..Math.Min(12,Pin.Length)];
    }
    sealed record Status(bool Ready,bool Preparing,bool Busy,string? Model,string? Profile,string LocalPin,
        Peer[] Peers,bool Listening,string? ArmedPeer,DateTimeOffset ArmUntil,Guid? ActiveRun,bool? Receiving,
        bool AstroSharing,bool ReciprocalOnly);

    internal PoeticLotusWindow()
    {
        Text="Roots · Poetic Lotus · shared cognitive state experiment";
        Width=1100;Height=850;MinimumSize=new Size(760,640);
        Font=new Font("Segoe UI",10);
        var table=new TableLayoutPanel{Dock=DockStyle.Fill,ColumnCount=1,RowCount=0,Padding=new Padding(12),AutoScroll=true};
        Controls.Add(table);table.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100));
        void Add(Control c,SizeType type=SizeType.AutoSize,float size=0){
            int row=table.RowCount++;table.RowStyles.Add(new RowStyle(type,size));table.Controls.Add(c,0,row);
        }
        Label Caption(string s)=>new(){Text=s,AutoSize=true,MaximumSize=new Size(940,0)};
        Add(Caption("Two devices · one compatible native model · a shared background, then the first writer's changed state."));
        Add(Caption("Locally selected llama-server and model; use compatible deployments for state exchange."));
        Add(PathPicker(engine,"Engine executable|*.exe|All files|*.*"));
        Add(PathPicker(model,"Model files|*.gguf|All files|*.*"));
        Add(Caption("Shared state profile (same deployment label on both devices; assets are not verified)."));Add(stateProfile);
        Add(gpu);Add(pagedValues);
        Add(retainPages);
        Add(Caption("Native Quest pages per attention head (0 = full attention; 2–256 = selective). Default 16."));Add(questPages);
        Add(Caption("Select the other mutually bound private device. On the worker, explicitly arm for the owner's Axon."));
        Add(peers);
        var buttons=new FlowLayoutPanel{AutoSize=true,Dock=DockStyle.Fill,WrapContents=true};
        buttons.Controls.AddRange([refresh,prepare,arm,run,stop,folder]);Add(buttons);Add(status);
        Add(Caption("Title / shared background (immutable once submitted)"));Add(title);
        Add(notes,SizeType.Absolute,116);
        Add(Caption("One note per line. Prefix optional details with '? '. Unmarked notes are required. Optional context character budget % (100 = exact baseline)."));
        Add(optionalBudget);
        Add(Caption("Story · opening and continuation"));
        Add(transcript,SizeType.Percent,58);
        Add(Caption("Stages · measured state bytes, cache reuse, and native inference timings"));
        Add(telemetry,SizeType.Percent,42);
        try{var p=PoeticProvider.Read();engine.Text=p.EnginePath;model.Text=p.ModelPath;stateProfile.Text=p.StateProfile??"";gpu.Checked=p.GpuLayers!=0;questPages.Value=p.QuestPages;pagedValues.Checked=p.PagedValues;retainPages.Checked=p.RetainPages;}catch{}
        refresh.Click+=async(_,_)=>await Guard(RefreshAsync);
        prepare.Click+=async(_,_)=>await Guard(()=>PrepareAsync(false));
        arm.Click+=async(_,_)=>await Guard(()=>PrepareAsync(true));
        run.Click+=async(_,_)=>await Guard(RunAsync);
        stop.Click+=async(_,_)=>await Guard(StopAsync);
        folder.Click+=(_,_)=>{
            var directory=Path.Combine(PoeticProvider.DirectoryPath,"runs");
            PoeticProvider.EnsurePrivate(directory);
            Process.Start(new ProcessStartInfo(directory){UseShellExecute=true});
        };
        Shown+=async(_,_)=>await Guard(RefreshAsync);
        FormClosing+=(_,_)=>operation?.Cancel();
    }

    static Control PathPicker(TextBox input,string filter)
    {
        var row=new TableLayoutPanel{Dock=DockStyle.Fill,AutoSize=true,ColumnCount=2,RowCount=1};
        row.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100));row.ColumnStyles.Add(new ColumnStyle(SizeType.AutoSize));
        var browse=new Button{Text="Browse…",AutoSize=true};row.Controls.Add(input,0,0);row.Controls.Add(browse,1,0);
        browse.Click+=(_,_)=>{using var d=new OpenFileDialog{Filter=filter,CheckFileExists=true};if(d.ShowDialog()==DialogResult.OK)input.Text=d.FileName;};
        return row;
    }
    static HttpClient Client()
    {
        var token=File.ReadAllText(LotusNodeInstance.TokenPath).Trim();
        var client=new HttpClient(new HttpClientHandler{UseProxy=false,AllowAutoRedirect=false}){
            BaseAddress=new Uri(Base),Timeout=Timeout.InfiniteTimeSpan
        };
        client.DefaultRequestHeaders.Add("X-SixStars-Token",token);return client;
    }
    string SelectedPeer()=>peers.SelectedItem is Peer p?p.Pin:throw new InvalidOperationException("Select a bound private Axon.");
    void Append(string text){if(!IsDisposed)telemetry.AppendText(text+Environment.NewLine);}
    async Task Guard(Func<Task> action)
    {
        try{await action();}
        catch(OperationCanceledException){Append("Stopped.");}
        catch(Exception e){if(!IsDisposed)status.Text="Poetic Lotus: "+e.Message;Append(e.GetType().Name+": "+e.Message);}
    }
    void SetBusy(bool busy)
    {
        prepare.Enabled=arm.Enabled=run.Enabled=refresh.Enabled=!busy;
        engine.Enabled=model.Enabled=gpu.Enabled=peers.Enabled=questPages.Enabled=pagedValues.Enabled=retainPages.Enabled=!busy;
        title.Enabled=notes.Enabled=optionalBudget.Enabled=!busy;
    }
    async Task RefreshAsync()
    {
        using var client=Client();using var timeout=new CancellationTokenSource(TimeSpan.FromSeconds(10));
        var s=await client.GetFromJsonAsync<Status>("status",Json,timeout.Token)??throw new IOException("No host status.");
        if(IsDisposed)return;
        var selected=(peers.SelectedItem as Peer)?.Pin;
        peers.Items.Clear();foreach(var p in s.Peers??[])peers.Items.Add(p);
        if(peers.Items.Count>0){int i=Array.FindIndex(s.Peers??[],p=>p.Pin==selected);peers.SelectedIndex=i<0?0:i;}
        status.Text=$"Model: {(s.Ready?s.Model:"not prepared")}  |  Mesh: {(s.Listening?"listening":"off")}  |  Astro: {(s.AstroSharing?"enabled":"off")}\r\n"+
            $"Local identity: {s.LocalPin}\r\n"+
            (s.Profile==null?"":"State profile: "+s.Profile+"\r\n")+
            (s.ArmedPeer==null?"Worker authorization: not armed":$"Worker armed for {s.ArmedPeer} until {s.ArmUntil.LocalDateTime:T}")+
            (s.Busy?$"  |  Active run {s.ActiveRun}":"")+(s.ReciprocalOnly?"  |  Reciprocal-only: experiment unavailable":"");
    }
    async Task PrepareAsync(bool worker)
    {
        if(operation!=null)return;
        string? peer=worker?SelectedPeer():null;
        if(worker&&MessageBox.Show(this,"Allow this selected private device to transfer native inference checkpoints for one run within 15 minutes? "+
            "Only arm for a device you control and trust. Native state can contain private notes. Astro sharing must already be enabled. "+
            (retainPages.Checked?"Both devices may authorize verified page retention for 24 hours.":"No cross-run page retention authorized."),
            "Authorize Poetic worker",MessageBoxButtons.YesNo,MessageBoxIcon.Warning)!=DialogResult.Yes)return;
        new PoeticProvider(engine.Text.Trim(),model.Text.Trim(),gpu.Checked?99:0,(int)questPages.Value,pagedValues.Checked,retainPages.Checked,StateProfile:string.IsNullOrWhiteSpace(stateProfile.Text)?null:stateProfile.Text.Trim()).Save();
        using var ct=new CancellationTokenSource(TimeSpan.FromMinutes(6));operation=ct;preparing=true;SetBusy(true);
        try{
            Append(worker?"Preparing and arming receiver…":"Selecting local engine and model…");
            using var client=Client();using var response=await client.PostAsJsonAsync("prepare",new PoeticPrepare(peer),Json,ct.Token);
            response.EnsureSuccessStatusCode();
            Append(worker?"One-use worker authorization ready. Keep Roots host running.":"Configured. Use the same state profile and compatible model/engine on both devices.");
            await RefreshAsync();
        }finally{operation=null;preparing=false;if(!IsDisposed)SetBusy(false);}
    }
    async Task RunAsync()
    {
        if(operation!=null)return;
        var request=new PoeticRunRequest(Guid.NewGuid(),title.Text.Trim(),notes.Text.Trim(),SelectedPeer(),(int)optionalBudget.Value);request.Validate();
        if(MessageBox.Show(this,"Share the notes and generated opening as native state with the selected private Axon? "+
            "The remote model may recover the text from the token sequence. Both devices must have matching state profiles.",
            "Start Poetic Lotus",MessageBoxButtons.YesNo,MessageBoxIcon.Question)!=DialogResult.Yes)return;
        using var ct=new CancellationTokenSource(TimeSpan.FromMinutes(12));operation=ct;running=true;SetBusy(true);
        transcript.Clear();telemetry.Clear();Append("Run "+request.Run.ToString("N"));
        try{
            using var client=Client();
            using var message=new HttpRequestMessage(HttpMethod.Post,"run"){Content=JsonContent.Create(request,options:Json)};
            using var response=await client.SendAsync(message,HttpCompletionOption.ResponseHeadersRead,ct.Token);
            response.EnsureSuccessStatusCode();
            using var stream=await response.Content.ReadAsStreamAsync(ct.Token);using var reader=new StreamReader(stream);
            string? line;bool ended=false;
            while((line=await reader.ReadLineAsync(ct.Token))!=null){
                var e=JsonSerializer.Deserialize<PoeticEvent>(line,Json)??throw new IOException("Missing event.");
                if(IsDisposed)break;
                Append(e.Stage+" — "+e.Message);
                if(e.Transfer is {} t){
                    Append($"  Revision {t.Revision}: {(pagedValues.Checked?(gpu.Checked?"summary core":"K core"):"full slot")} {t.StateBytes:N0} B; sent {t.PayloadBytes:N0} B; reused {t.ReusedBytes:N0} B; compression saved {t.CompressionSavedBytes:N0} B; framed {t.FramedBytes:N0} B; blocks {t.SentBlocks}/{t.Blocks}; {t.ElapsedMs:N0} ms");
                }
                if(e.PageStats is {} p){
                    Append($"  {(gpu.Checked?"K/V":"V")} pages revision {p.Revision}: {p.ResidentPages:N0}/{p.InventoryPages:N0} resident, {p.RequestedPages:N0} fetched / {p.ReusedPages:N0} reused; {p.RequestedBytes:N0} B fetched, {p.ReusedBytes:N0} B reused, {p.InventoryBytes-p.ResidentBytes:N0} B unhydrated at this stage; page wire {p.WireBytes:N0} B");
                    Append($"  Predictive hydration: {p.PrefetchPages:N0} pages / {p.PrefetchBytes:N0} B; previous authorized runs: {p.RetainedPages:N0} pages / {p.RetainedBytes:N0} B reused");
                }
                if(e.Context is {} c){
                    Append($"  Context: {c.Active} active / {c.Folded} folded; {c.ActiveCharacters:N0} characters; model scores: {c.Scored}");
                    Append("  Note scores: "+string.Join(", ",c.Importance.Select(x=>$"{x.Id+1}:{x.Score}{(x.Active?" active":" folded")}")));
                }
                if(e.Metrics is {} m){
                    Append($"  Native tokens: {m.CachedTokens:N0} cached / {m.PromptTokens:N0} evaluated / {m.GeneratedTokens:N0} generated; prompt {m.PromptMs:N1} ms; generation {m.GenerationMs:N1} ms");
                    if(m.GpuPageUploads>0)Append($"  CUDA pool: {m.GpuPoolBytes:N0} B; {m.GpuPageUploads:N0} uploads, {m.GpuPageHits:N0} hits, {m.GpuPageEvictions:N0} evictions; {m.PredictionHits:N0}/{m.PredictedPages:N0} predicted pages used");
                    if(m.QuestEvents>0)Append($"  Native Quest: {m.QuestSelectedPages:N0}/{m.QuestEligiblePages:N0} head-pages in last sample; cumulative sampled pruning event {m.QuestEvents:N0}");
                }
                if(e.Text is {} text)transcript.AppendText((e.Stage=="OpeningWritten"?"Device A — opening":"Device B — continuation")+"\r\n"+text+"\r\n\r\n");
                ended=e.Stage is "Completed" or "Unqualified" or "Blocked" or "Interrupted";
                status.Text="Run "+request.Run.ToString("N")+" · "+e.Stage;
            }
            if(!ended&&!IsDisposed)Append("Connection ended without a terminal event. Inspect the local checkpoint.");
        }finally{operation=null;running=false;if(!IsDisposed){SetBusy(false);Append("Saved run: "+PoeticJournal.RunDirectory(request.Run));}}
    }
    async Task StopAsync()
    {
        operation?.Cancel();
        using var client=Client();using var ct=new CancellationTokenSource(TimeSpan.FromSeconds(10));
        using var response=await client.PostAsync("stop",null,ct.Token);response.EnsureSuccessStatusCode();
        Append("Stop/disarm requested.");if(!running&&!preparing)await RefreshAsync();
    }
}
