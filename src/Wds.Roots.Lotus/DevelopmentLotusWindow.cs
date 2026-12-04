// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Diagnostics;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Lotus;

internal sealed class DevelopmentLotusWindow:Form
{
    static readonly JsonSerializerOptions Json=new(JsonSerializerDefaults.Web);
    readonly CancellationTokenSource lifetime=new();
    readonly System.Windows.Forms.Timer timer=new(){Interval=2000};
    readonly TextBox workspace=new(){Dock=DockStyle.Fill,PlaceholderText="Project directory"};
    readonly TextBox label=new(){Dock=DockStyle.Fill,PlaceholderText="Workspace name",MaxLength=100};
    readonly TextBox scope=new(){Dock=DockStyle.Fill,Text="src",PlaceholderText="Relative source scopes separated by semicolons"};
    readonly TextBox peer=new(){Dock=DockStyle.Fill,PlaceholderText="Optional bound Android / private peer identity pin",MaxLength=64};
    readonly TextBox validation=new(){Dock=DockStyle.Fill,PlaceholderText="Optional owner-configured validation profile ID",MaxLength=64};
    readonly CheckBox implement=new(){Text="Allow staged implementation",Checked=true,AutoSize=true};
    readonly CheckBox discover=new(){Text="Allow public documentation search",AutoSize=true};
    readonly CheckBox thinking=new(){Text="Enable bounded Spark Low thinking",AutoSize=true};
    readonly CheckBox retainCache=new(){Text="Retain verified understanding KV when interrupted",AutoSize=true};
    readonly CheckBox parallel=new(){Text="Parallel independent private design workers",AutoSize=true};
    readonly TextBox designGrants=new(){Dock=DockStyle.Fill,Multiline=true,ScrollBars=ScrollBars.Vertical,
        PlaceholderText="Optional local-only design worker grants (JSON array)",MaxLength=16000};
    readonly TextBox objective=new(){Dock=DockStyle.Fill,Multiline=true,ScrollBars=ScrollBars.Vertical,MaxLength=4000};
    readonly ComboBox grants=new(){Dock=DockStyle.Fill,DropDownStyle=ComboBoxStyle.DropDownList};
    readonly ListBox runs=new(){Dock=DockStyle.Fill,IntegralHeight=false};
    readonly TextBox output=new(){Dock=DockStyle.Fill,Multiline=true,ReadOnly=true,ScrollBars=ScrollBars.Both,WordWrap=false};
    readonly Label status=new(){AutoSize=true,MaximumSize=new Size(850,0)};
    readonly TextBox spark=new(){Dock=DockStyle.Fill,PlaceholderText="Spark GGUF"};
    readonly TextBox selector=new(){Dock=DockStyle.Fill,PlaceholderText="FunctionGemma GGUF"};
    readonly TextBox engine=new(){Dock=DockStyle.Fill,PlaceholderText="Compatible llama-server.exe"};
    readonly CheckBox gpu=new(){AutoSize=true,Text="GPU",Checked=true};
    bool busy,polling,updating,closed;
    Guid selectedRun,uncertainRun,uncertainGrant;
    string uncertainObjective="";
    sealed record GrantItem(DevelopmentWorkspaceGrant Grant)
    {
        public override string ToString()=>Grant.Label+(Grant.Peer==null?" · local":" · peer "+Grant.Peer[..12]);
    }
    sealed record RunItem(DevelopmentJobView Job)
    {
        public override string ToString()=>Job.Status+" · "+Job.Run.ToString("N")[..8]+" · "+Job.Changes+" files";
    }
    internal DevelopmentLotusWindow()
    {
        Text="Roots · Development Lotuses";Size=new Size(1280,920);MinimumSize=new Size(850,670);Font=new Font("Segoe UI",10);
        var split=new SplitContainer{Dock=DockStyle.Fill,Size=new Size(1200,850),SplitterDistance=350,FixedPanel=FixedPanel.Panel1};
        Controls.Add(split);
        var left=Column();var right=Column();
        split.Panel1.Controls.Add(left);split.Panel2.Controls.Add(right);
        Add(left,Heading("Retained development runs"));Add(left,runs,SizeType.Percent,100);
        Add(left,Bar(Button("Refresh",RefreshAsync),Button("Resume",()=>ControlAsync("resume")),Button("Cancel",()=>ControlAsync("cancel"))));
        Add(left,Button("Open staged workspace",OpenWorkspaceAsync));
        Add(left,Button("Diagnostics",DiagnosticsAsync));
        Add(left,Button("Review / apply changes",ApplyAsync));
        Add(left,Button("Apply receipt",ApplyStatusAsync));
        Add(right,Heading("Local intelligence mapping"));
        Add(right,Picker(engine,"llama-server.exe|llama-server.exe"));
        Add(right,Picker(spark,"GGUF model|*.gguf"));Add(right,Picker(selector,"GGUF model|*.gguf"));
        Add(right,Bar(gpu,Button("Save model mappings",SaveModelsAsync)));
        Add(right,Heading("Create persistent workspace grant"));
        var browse=new Button{Text="Choose directory…",AutoSize=true};
        browse.Click+=(_,_)=>{using var dialog=new FolderBrowserDialog();if(dialog.ShowDialog(this)==DialogResult.OK)workspace.Text=dialog.SelectedPath;};
        Add(right,Bar(browse));Add(right,workspace);Add(right,label);Add(right,scope);
        Add(right,peer);Add(right,validation);Add(right,implement);Add(right,discover);Add(right,thinking);
        Add(right,retainCache);Add(right,parallel);Add(right,designGrants,SizeType.Absolute,65);
        Add(right,Bar(Button("Save grant",SaveGrantAsync),Button("Revoke selected grant",RevokeAsync)));
        Add(right,Heading("Start from workspace grant"));
        Add(right,grants);Add(right,objective,SizeType.Absolute,85);Add(right,Button("Start development",StartAsync));
        Add(right,status);Add(right,output,SizeType.Percent,100);
        runs.SelectedIndexChanged+=(_,_)=>{if(!updating&&runs.SelectedItem is RunItem item){selectedRun=item.Job.Run;_ = Guard(RefreshAsync,true);}};
        timer.Tick+=async(_,_)=>await Guard(RefreshAsync,true);
        Shown+=async(_,_)=>{timer.Start();await Guard(async()=>{await LoadModelsAsync();await RefreshAsync();});};
        FormClosing+=(_,_)=>{closed=true;timer.Stop();lifetime.Cancel();};
        FormClosed+=(_,_)=>timer.Dispose();
    }
    static TableLayoutPanel Column()
    {
        var panel=new TableLayoutPanel{Dock=DockStyle.Fill,ColumnCount=1,AutoScroll=true,Padding=new Padding(10)};
        panel.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100));return panel;
    }
    static void Add(TableLayoutPanel panel,Control c,SizeType type=SizeType.AutoSize,float size=0)
    {int row=panel.RowCount++;panel.RowStyles.Add(new RowStyle(type,size));panel.Controls.Add(c,0,row);}
    static Label Heading(string value)=>new(){AutoSize=true,Text=value};
    static FlowLayoutPanel Bar(params Control[] items)
    {var bar=new FlowLayoutPanel{Dock=DockStyle.Fill,AutoSize=true,WrapContents=true};bar.Controls.AddRange(items);return bar;}
    Button Button(string value,Func<Task> action)
    {var b=new Button{Text=value,AutoSize=true};b.Click+=async(_,_)=>await Guard(action);return b;}
    Control Picker(TextBox box,string filter)
    {
        var row=new TableLayoutPanel{Dock=DockStyle.Fill,ColumnCount=2,AutoSize=true};
        row.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100));row.ColumnStyles.Add(new ColumnStyle(SizeType.AutoSize));
        row.Controls.Add(box,0,0);
        var button=new Button{Text="Browse…",AutoSize=true};
        button.Click+=(_,_)=>{using var dialog=new OpenFileDialog{Filter=filter,CheckFileExists=true};
            if(dialog.ShowDialog(this)==DialogResult.OK)box.Text=dialog.FileName;};
        row.Controls.Add(button,1,0);return row;
    }
    async Task Guard(Func<Task> action,bool poll=false)
    {
        if(closed||busy||polling)return;
        if(poll)polling=true;else busy=true;
        try{await action();}
        catch(OperationCanceledException) when(lifetime.IsCancellationRequested){}
        catch(Exception e){if(!closed)status.Text=e.Message;}
        finally{if(poll)polling=false;else busy=false;}
    }
    static HttpClient Client()
    {
        string token=File.ReadAllText(LotusNodeInstance.TokenPath).Trim();
        var c=new HttpClient(new HttpClientHandler{UseProxy=false,AllowAutoRedirect=false}){
            BaseAddress=new Uri(LotusNodeInstance.AdminBase),Timeout=TimeSpan.FromSeconds(30),MaxResponseContentBufferSize=8*1024*1024};
        c.DefaultRequestHeaders.Add("X-SixStars-Token",token);return c;
    }
    const string Prefix="lotus/development/";
    async Task<T> Get<T>(string path)
    {
        using var c=Client();using var r=await c.GetAsync(path,lifetime.Token);
        if(!r.IsSuccessStatusCode)throw new IOException("Roots host "+(int)r.StatusCode+" · "+path);
        return await r.Content.ReadFromJsonAsync<T>(Json,lifetime.Token)??throw new IOException("Empty host response.");
    }
    async Task<T> Post<T>(string path,object? value)
    {
        using var c=Client();using var r=await c.PostAsJsonAsync(path,value,Json,lifetime.Token);
        if(!r.IsSuccessStatusCode)throw new IOException("Roots host "+(int)r.StatusCode+" · "+path);
        return await r.Content.ReadFromJsonAsync<T>(Json,lifetime.Token)??throw new IOException("Empty host response.");
    }
    async Task LoadModelsAsync()
    {
        var mappings=await Get<IntelligenceMappings>("lotus/cognitive/intelligence-mappings");
        var a=mappings.Resolve(IntelligenceNeeds.DevelopmentSpark);var b=mappings.Resolve(IntelligenceNeeds.DevelopmentSelector);
        spark.Text=a?.ModelPath??"";selector.Text=b?.ModelPath??"";
        engine.Text=a?.EnginePath??b?.EnginePath??"";gpu.Checked=a?.GpuLayers!=0;
    }
    async Task SaveModelsAsync()
    {
        if(!File.Exists(engine.Text)||!File.Exists(spark.Text)||!File.Exists(selector.Text))
            throw new ArgumentException("Choose the engine and both local GGUF files.");
        var mappings=await Get<IntelligenceMappings>("lotus/cognitive/intelligence-mappings");
        mappings.Models["development-spark"]=new(IntelligenceModelMapping.Native,engine.Text,spark.Text,gpu.Checked?99:0,0,
            CacheMode:IntelligenceCacheLayout.Exact);
        mappings.Models["development-selector"]=new(IntelligenceModelMapping.Native,engine.Text,selector.Text,0,0,
            CacheMode:IntelligenceCacheLayout.Exact);
        mappings.Needs[IntelligenceNeeds.DevelopmentSpark]="development-spark";
        mappings.Needs[IntelligenceNeeds.DevelopmentSelector]="development-selector";
        await Post<IntelligenceMappings>("lotus/cognitive/intelligence-mappings",mappings);
        status.Text="Saved local Spark and FunctionGemma model mappings.";
    }
    DevelopmentWorkspaceGrant SelectedGrant()=>((grants.SelectedItem as GrantItem)?.Grant)
        ??throw new InvalidOperationException("Select a workspace grant.");
    async Task SaveGrantAsync()
    {
        var grant=new DevelopmentWorkspaceGrant(Guid.NewGuid(),label.Text.Trim(),workspace.Text.Trim(),
            scope.Text.Split(';',StringSplitOptions.TrimEntries|StringSplitOptions.RemoveEmptyEntries),
            string.IsNullOrWhiteSpace(peer.Text)?null:peer.Text.Trim(),implement.Checked,
            string.IsNullOrWhiteSpace(validation.Text)?null:validation.Text.Trim(),discover.Checked,
            new DevelopmentReasoningOptions(NativeThinking:thinking.Checked),RetainUnderstandingCache:retainCache.Checked,
            OperationGrants:string.IsNullOrWhiteSpace(designGrants.Text)?null:
                JsonSerializer.Deserialize<DevelopmentOperationGrant[]>(designGrants.Text,Json),ParallelDesigns:parallel.Checked);
        grant.Validate();
        if(MessageBox.Show(this,"Authorize this workspace scope for "+(grant.Peer==null?"this desktop":grant.Peer)+
            "? Implementation remains staged until owner approval.","Workspace grant",MessageBoxButtons.YesNo,MessageBoxIcon.Warning)!=DialogResult.Yes)return;
        var saved=await Post<DevelopmentWorkspaceGrant>(Prefix+"grants",grant);
        await RefreshAsync(saved.Id);
    }
    async Task RevokeAsync()
    {
        var g=SelectedGrant();
        if(MessageBox.Show(this,"Revoke "+g.Label+"? An active run using this grant will be stopped.","Revoke",MessageBoxButtons.YesNo)!=DialogResult.Yes)return;
        await Post<JsonElement>(Prefix+"grants/remove",new DevelopmentGrantRemove(g.Id));await RefreshAsync();
    }
    async Task StartAsync()
    {
        var g=SelectedGrant();string text=objective.Text.Trim();
        if(string.IsNullOrWhiteSpace(text))throw new ArgumentException("Enter a development assignment.");
        if(uncertainRun!=Guid.Empty&&(uncertainGrant!=g.Id||uncertainObjective!=text))
            throw new InvalidOperationException("An earlier start is unresolved. Restore its grant and objective before retrying.");
        if(uncertainRun==Guid.Empty){
            uncertainRun=Guid.NewGuid();uncertainGrant=g.Id;uncertainObjective=text;
        }
        var job=await Post<DevelopmentJobView>(Prefix+"jobs",new DevelopmentGrantStart(g.Id,uncertainRun,text));
        if(job.Run!=uncertainRun||job.Grant!=g.Id)throw new IOException("Development start correlation.");
        selectedRun=job.Run;uncertainRun=Guid.Empty;uncertainGrant=Guid.Empty;uncertainObjective="";
        await RefreshAsync();
    }
    Guid SelectedRun()=>selectedRun==Guid.Empty?throw new InvalidOperationException("Select a development run."):selectedRun;
    async Task ControlAsync(string op)
    {
        var run=SelectedRun();await Post<DevelopmentJobView>(Prefix+"jobs/"+run+"/"+op,null);await RefreshAsync();
    }
    Task RefreshAsync()=>RefreshAsync(null);
    async Task RefreshAsync(Guid? chooseGrant)
    {
        if(closed)return;
        Guid? previous=chooseGrant??(grants.SelectedItem as GrantItem)?.Grant.Id;
        var g=await Get<DevelopmentWorkspaceGrant[]>(Prefix+"grants");
        var catalog=await Get<DevelopmentGrantCatalog>(Prefix+"catalog");
        if(closed)return;
        updating=true;
        try{
            var newGrants=g.Select(x=>new GrantItem(x)).ToArray();
            if(!grants.Items.Cast<GrantItem>().Select(x=>x.Grant.Id).SequenceEqual(newGrants.Select(x=>x.Grant.Id))){
                grants.Items.Clear();grants.Items.AddRange(newGrants);
            }
            if(previous.HasValue){for(int i=0;i<grants.Items.Count;i++)if(((GrantItem)grants.Items[i]!).Grant.Id==previous.Value)grants.SelectedIndex=i;}
            if(grants.SelectedIndex<0&&grants.Items.Count>0)grants.SelectedIndex=0;
            var rows=catalog.Runs.Select(x=>new RunItem(x)).ToArray();
            if(!runs.Items.Cast<RunItem>().Select(x=>x.ToString()).SequenceEqual(rows.Select(x=>x.ToString()))){
                runs.Items.Clear();runs.Items.AddRange(rows);
            }
            for(int i=0;i<runs.Items.Count;i++)if(((RunItem)runs.Items[i]!).Job.Run==selectedRun)runs.SelectedIndex=i;
            if(selectedRun==Guid.Empty&&rows.Length>0){selectedRun=rows[0].Job.Run;runs.SelectedIndex=0;}
        }finally{updating=false;}
        if(selectedRun==Guid.Empty)return;
        var view=catalog.Runs.FirstOrDefault(x=>x.Run==selectedRun);
        if(view==null)return;
        status.Text=view.Status+" · "+view.Stage+" · "+view.Detail;
        try{
            var result=await Get<DevelopmentResult>(Prefix+selectedRun);
            if(result.Run!=selectedRun)return;
            var b=new StringBuilder("Run "+result.Run+"\r\n");
            foreach(string op in result.Operations)b.Append(result.Outcomes.ContainsKey(op)?"[done] ":"[ ] ").AppendLine(op);
            foreach(var pair in result.Outcomes)b.AppendLine("\r\n"+pair.Key+"\r\n"+pair.Value);
            foreach(var change in result.Changes)b.AppendLine("\r\n"+change.Path+" · "+(change.Before??"new")+" → "+change.After);
            b.AppendLine("\r\nRecent events");
            foreach(var e in result.Events.TakeLast(30))b.AppendLine(e.Operation+" · "+e.Kind+" · "+e.Detail);
            if(output.Text!=b.ToString())output.Text=b.ToString();
        }catch(IOException) when(view.Status is "Queued" or "Running"){output.Text="Preparing workspace…";}
        catch(IOException) when(view.Status is "Failed" or "Interrupted"){
            output.Text="Run "+view.Run+"\r\n"+view.Status+": "+view.Detail+"\r\nNo current workspace journal. Open Diagnostics for the failure details.";
        }
    }
    async Task DiagnosticsAsync()
    {
        Guid run=SelectedRun();
        var report=await Get<JsonElement>(Prefix+run+"/diagnostics");
        string path=report.GetProperty("path").GetString()??"";
        string detail=report.GetProperty("text").GetString()??"";
        using var dialog=new Form{Text="Development diagnostics · "+run.ToString("N")[..8],
            StartPosition=FormStartPosition.CenterParent,Size=new Size(1000,700),MinimumSize=new Size(600,350)};
        var log=new TextBox{Dock=DockStyle.Fill,Multiline=true,ReadOnly=true,ScrollBars=ScrollBars.Both,WordWrap=false,
            Text=path+"\r\n\r\n"+detail.Replace("\r\n","\n").Replace("\n","\r\n")};
        var buttons=new FlowLayoutPanel{Dock=DockStyle.Bottom,AutoSize=true};
        var copy=new Button{Text="Copy diagnostics",AutoSize=true};copy.Click+=(_,_)=>Clipboard.SetText(log.Text);
        var open=new Button{Text="Open log folder",AutoSize=true,Enabled=Directory.Exists(Path.GetDirectoryName(path))};
        open.Click+=(_,_)=>Process.Start(new ProcessStartInfo(Path.GetDirectoryName(path)!){UseShellExecute=true});
        buttons.Controls.Add(copy);buttons.Controls.Add(open);
        dialog.Controls.Add(log);dialog.Controls.Add(buttons);log.SelectionStart=log.TextLength;log.ScrollToCaret();
        dialog.ShowDialog(this);
    }
    async Task OpenWorkspaceAsync()
    {
        var response=await Get<JsonElement>(Prefix+SelectedRun()+"/workspace");
        string path=response.GetProperty("path").GetString()??throw new IOException("Missing staged path.");
        if(!Directory.Exists(path))throw new IOException("Workspace unavailable.");
        Process.Start(new ProcessStartInfo(path){UseShellExecute=true});
    }
    async Task ApplyAsync()
    {
        Guid run=SelectedRun();var preview=await Get<DevelopmentApplyPreview>(Prefix+run+"/apply-preview");
        if(preview.Run!=run)throw new IOException("Apply preview correlation.");
        var text=new StringBuilder("Destination: "+preview.Workspace+"\r\nRevision: "+preview.Revision+"\r\n");
        text.AppendLine(preview.ValidationPassed?"Configured validation passed.":"No successful validation is established.");
        foreach(var c in preview.Changes)text.AppendLine(c.Path+" · "+(c.Before??"new")+" → "+c.After);
        foreach(string conflict in preview.Conflicts)text.AppendLine("CONFLICT: "+conflict);
        output.Text=text.ToString();
        if(!preview.CanApply){status.Text="Cannot apply this revision. Inspect conflicts and retained state.";return;}
        if(MessageBox.Show(this,"Apply ALL "+preview.Changes.Length+" staged file changes to the original repository? "+
            (preview.ValidationPassed?"Configured validation passed. ":"This revision is not build/test verified. ")+
            "Stop other edits before applying. Review the staged files first.","Approve exact staged revision",
            MessageBoxButtons.YesNo,MessageBoxIcon.Warning)!=DialogResult.Yes)return;
        var receipt=await Post<DevelopmentApplyReceipt>(Prefix+run+"/apply",new DevelopmentApplyRequest(run,preview.Revision));
        status.Text="Apply · "+receipt.Status;output.Text=JsonSerializer.Serialize(receipt,new JsonSerializerOptions(Json){WriteIndented=true});
    }
    async Task ApplyStatusAsync()
    {
        var receipt=await Get<DevelopmentApplyReceipt>(Prefix+SelectedRun()+"/apply-status");
        output.Text=JsonSerializer.Serialize(receipt,new JsonSerializerOptions(Json){WriteIndented=true});status.Text="Apply · "+receipt.Status;
    }
}
