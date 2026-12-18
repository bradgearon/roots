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
    readonly TextBox objective=new(){Dock=DockStyle.Fill,Multiline=true,ScrollBars=ScrollBars.Vertical,MaxLength=4000};
    readonly ComboBox grants=new(){Dock=DockStyle.Fill,DropDownStyle=ComboBoxStyle.DropDownList};
    readonly ListBox runs=new(){Dock=DockStyle.Fill,IntegralHeight=false};
    static readonly Color Canvas=Color.FromArgb(242,246,249),Ink=Color.FromArgb(29,43,56),
        Muted=Color.FromArgb(89,109,126),Accent=Color.FromArgb(0,111,115);
    readonly LotusActivityView output=new(){Dock=DockStyle.Fill};
    readonly LotusActivityView nativeLog=new(){Dock=DockStyle.Fill};
    readonly LotusActivityView generationView=new(){Dock=DockStyle.Fill};
    readonly System.Windows.Forms.Timer generationTimer=new(){Interval=200};
    string? generationPath;
    long generationOffset;
    Decoder generationDecoder=Encoding.UTF8.GetDecoder();
    readonly RichTextBox plan=Pane(),review=Pane();
    readonly ListView changedFiles=new(){Dock=DockStyle.Fill,View=View.Details,FullRowSelect=true,HideSelection=false,BorderStyle=BorderStyle.None};
    readonly TabControl tabs=new(){Dock=DockStyle.Fill};
    readonly TabPage activityTab=new("Activity"),nativeTab=new("Runtime log"),reviewTab=new("Review");
    readonly Label connection=new(){AutoSize=true,ForeColor=Muted};
    readonly Label count=new(){AutoSize=true,ForeColor=Muted};
    readonly CheckBox follow=new(){Text="Follow activity",Checked=true,AutoSize=true};
    readonly List<DevelopmentEvent> displayed=[];
    Guid displayedRun;
    string? etag;
    string lastNative="";
    bool activeJob;
    readonly SemaphoreSlim refreshGate=new(1,1);
    readonly HttpClient http=new(new HttpClientHandler{UseProxy=false,AllowAutoRedirect=false}){
        BaseAddress=new Uri(LotusNodeInstance.AdminBase),Timeout=TimeSpan.FromSeconds(15),MaxResponseContentBufferSize=8*1024*1024};
    readonly Label status=new(){AutoSize=false,Dock=DockStyle.Fill,AutoEllipsis=true,TextAlign=ContentAlignment.MiddleLeft};
    readonly Button startProgramming=new(){Text="New project / request",AutoSize=true,Enabled=false};
    readonly Button continueProgramming=new(){Text="Add to conversation",AutoSize=true,Enabled=false};
    readonly CheckBox publishOnCompletion=new(){Text="Publish to project when complete",Checked=true,AutoSize=true};
    readonly RichTextBox conversation=Pane();
    readonly TabPage conversationTab=new("Conversation");
    DevelopmentJobView? selectedJob;
    DevelopmentWorkspaceGrant? selectedProject;
    Guid? uncertainParent;
    bool uncertainPublish;
    string conversationKey="";
    bool connected;
    bool busy,polling,updating,closed;
    Guid selectedRun,uncertainRun,uncertainGrant;
    string uncertainObjective="";
    sealed record GrantItem(DevelopmentWorkspaceGrant Grant)
    {
        public override string ToString()=>Grant.Label+(Grant.Peer==null?" · local":" · peer "+Grant.Peer[..12]);
    }
    sealed record RunItem(DevelopmentJobView Job)
    {
        public override string ToString()=>Job.Status+" · "+(Job.Session??Job.Run).ToString("N")[..8]+
            (Job.ParentRun!=null?" ↳ "+Job.Run.ToString("N")[..4]:"")+" · "+Job.Changes+" files"+
            (Job.Publication=="Committed"?" · published":"");
    }
    internal DevelopmentLotusWindow()
    {
        Text="Roots · Programming Lotus";Size=new Size(1200,850);MinimumSize=new Size(860,620);
        StartPosition=FormStartPosition.CenterScreen;Font=new Font("Segoe UI",10);BackColor=Canvas;ForeColor=Ink;DoubleBuffered=true;
        var shell=Column(Canvas,16);Controls.Add(shell);
        Add(shell,new Label{Text="Programming Lotus",AutoSize=true,Font=new Font("Segoe UI",21,FontStyle.Bold)});
        Add(shell,connection);
        var split=new SplitContainer{Dock=DockStyle.Fill,Size=new Size(1160,700),SplitterDistance=270,FixedPanel=FixedPanel.Panel1,SplitterWidth=9,BackColor=Canvas};
        Add(shell,split,SizeType.Percent,100);
        var left=Column(Color.White,12);var right=Column(Color.White,16);
        split.Panel1.Controls.Add(left);split.Panel2.Controls.Add(right);
        Add(left,Heading("Recent runs"));Add(left,runs,SizeType.Percent,100);
        Add(left,Bar(Button("Refresh",RefreshAsync),Button("Resume",()=>ControlAsync("resume")),Button("Cancel",()=>ControlAsync("cancel"))));
        Add(left,Button("Open project directory",OpenProjectAsync));
        Add(left,Button("Publish staged files",ApplyAsync));
        Add(left,Button("Open staged files",OpenWorkspaceAsync));
        Add(left,Button("Diagnostics",DiagnosticsAsync));
        Add(left,Heading("Workspace access"));Add(left,grants);
        Add(left,Button("Revoke access",RevokeAsync));
        Add(right,Heading("What would you like to build?"));
        objective.PlaceholderText="Describe a feature, fix, or new project…";
        objective.BorderStyle=BorderStyle.FixedSingle;Add(right,objective,SizeType.Absolute,96);
        Add(right,Heading("Project directory · optional"));
        var browse=new Button{Text="Browse…",AutoSize=true};Style(browse);
        browse.Click+=(_,_)=>{using var dialog=new FolderBrowserDialog();if(dialog.ShowDialog(this)==DialogResult.OK)workspace.Text=dialog.SelectedPath;};
        var pathRow=new TableLayoutPanel{Dock=DockStyle.Fill,AutoSize=true,ColumnCount=2};
        pathRow.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100));pathRow.ColumnStyles.Add(new ColumnStyle(SizeType.AutoSize));
        pathRow.Controls.Add(workspace,0,0);pathRow.Controls.Add(browse,1,0);Add(right,pathRow);
        Style(startProgramming,true);startProgramming.Click+=async(_,_)=>await Guard(StartAsync);
        Style(continueProgramming,true);continueProgramming.Click+=async(_,_)=>await Guard(ContinueAsync);
        Add(right,Bar(startProgramming,continueProgramming,new Label{Text="Laguna XS · Roots / RAX",AutoSize=true,ForeColor=Muted,Margin=new Padding(6,10,0,0)}));
        Add(right,publishOnCompletion);
        status.BackColor=Canvas;status.Padding=new Padding(8,0,8,0);Add(right,status,SizeType.Absolute,32);
        Add(right,Bar(count,follow,Button("Latest",()=>{follow.Checked=true;output.JumpToEnd();nativeLog.JumpToEnd();generationView.JumpToEnd();return Task.CompletedTask;})));
        var planTab=new TabPage("Plan");var filesTab=new TabPage("Files");
        var activitySplit=new SplitContainer{Dock=DockStyle.Fill,Orientation=Orientation.Horizontal,
            Size=new Size(750,480),SplitterDistance=220,SplitterWidth=7,BackColor=Canvas};
        activitySplit.Panel1.Controls.Add(output);
        var live=Column(Color.White,4);
        Add(live,Heading("Live native generation"));Add(live,generationView,SizeType.Percent,100);
        activitySplit.Panel2.Controls.Add(live);activityTab.Controls.Add(activitySplit);
        planTab.Controls.Add(plan);nativeTab.Controls.Add(nativeLog);
        changedFiles.Columns.Add("File",420);changedFiles.Columns.Add("Change",120);filesTab.Controls.Add(changedFiles);
        var reviewPanel=Column(Color.White,8);
        Add(reviewPanel,Bar(Button("Review / apply",ApplyAsync),Button("Apply receipt",ApplyStatusAsync)));
        Add(reviewPanel,new Label{Text="Publication uses the selected project path and checks for conflicts.",AutoSize=true,ForeColor=Muted});
        Add(reviewPanel,review,SizeType.Percent,100);reviewTab.Controls.Add(reviewPanel);
        conversationTab.Controls.Add(conversation);
        tabs.TabPages.AddRange([activityTab,conversationTab,planTab,filesTab,nativeTab,reviewTab]);
        foreach(TabPage tab in tabs.TabPages){tab.BackColor=Color.White;tab.Padding=new Padding(5);}
        Add(right,tabs,SizeType.Percent,100);
        foreach(var pane in new RichTextBox[]{output,nativeLog,generationView,plan,review,conversation}){pane.BackColor=Color.White;pane.ForeColor=Ink;}
        nativeLog.Font=new Font("Consolas",9);generationView.Font=new Font("Consolas",10);
        runs.SelectedIndexChanged+=(_,_)=>{if(!updating&&runs.SelectedItem is RunItem item&&selectedRun!=item.Job.Run){
            selectedRun=item.Job.Run;selectedJob=item.Job;selectedProject=null;ResetDisplay();UpdateButtons();_ = Guard(RefreshAsync,true);
        }};
        tabs.SelectedIndexChanged+=(_,_)=>{if(tabs.SelectedTab==nativeTab||tabs.SelectedTab==conversationTab)_=Guard(RefreshAsync,true);};
        timer.Tick+=async(_,_)=>await Guard(RefreshAsync,true);
        generationTimer.Tick+=(_,_)=>TailGeneration();
        SetText(status,"Connecting to local Roots host…");SetText(connection,"Local runtime · connecting");
        Shown+=async(_,_)=>{timer.Start();generationTimer.Start();await Guard(RefreshAsync,true);};
        FormClosing+=(_,_)=>{closed=true;timer.Stop();generationTimer.Stop();lifetime.Cancel();};
        FormClosed+=(_,_)=>{timer.Dispose();generationTimer.Dispose();http.Dispose();};
    }
    static RichTextBox Pane()=>new(){Dock=DockStyle.Fill,ReadOnly=true,BorderStyle=BorderStyle.None,DetectUrls=false,WordWrap=true};
    static TableLayoutPanel Column(Color color,int padding)
    {
        var panel=new TableLayoutPanel{Dock=DockStyle.Fill,ColumnCount=1,AutoScroll=false,Padding=new Padding(padding),BackColor=color};
        panel.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100));return panel;
    }
    static void Add(TableLayoutPanel panel,Control c,SizeType type=SizeType.AutoSize,float size=0)
    {int row=panel.RowCount++;panel.RowStyles.Add(new RowStyle(type,size));panel.Controls.Add(c,0,row);}
    static Label Heading(string value)=>new(){AutoSize=true,Text=value,ForeColor=Ink,Margin=new Padding(3,7,3,3)};
    static FlowLayoutPanel Bar(params Control[] items)
    {var bar=new FlowLayoutPanel{Dock=DockStyle.Fill,AutoSize=true,WrapContents=true};bar.Controls.AddRange(items);return bar;}
    static void Style(Button button,bool primary=false)
    {
        button.FlatStyle=FlatStyle.Flat;button.FlatAppearance.BorderColor=primary?Accent:Color.FromArgb(211,222,231);
        button.BackColor=primary?Accent:Color.White;button.ForeColor=primary?Color.White:Ink;
        button.UseVisualStyleBackColor=false;button.Padding=new Padding(7,3,7,3);
    }
    Button Button(string value,Func<Task> action)
    {var b=new Button{Text=value,AutoSize=true};Style(b);b.Click+=async(_,_)=>await Guard(action);return b;}
    static void SetText(Control c,string value){if(c.Text!=value)c.Text=value;}
    void ResetDisplay()
    {
        if(displayedRun==selectedRun)return;
        displayedRun=selectedRun;etag=null;displayed.Clear();lastNative="";
        generationPath=null;generationOffset=0;generationDecoder=Encoding.UTF8.GetDecoder();generationView.Clear();
        output.Clear();nativeLog.Clear();plan.Clear();review.Clear();conversation.Clear();conversationKey="";changedFiles.Items.Clear();
        SetText(count,"0 staged changes");
    }
    void TailGeneration()
    {
        if(closed||generationPath==null)return;
        try{
            using var file=new FileStream(generationPath,FileMode.Open,FileAccess.Read,FileShare.ReadWrite|FileShare.Delete);
            if(file.Length<generationOffset){generationOffset=0;generationDecoder=Encoding.UTF8.GetDecoder();generationView.Clear();}
            if(file.Length==generationOffset)return;
            file.Position=generationOffset;
            var bytes=new byte[(int)Math.Min(32768,file.Length-generationOffset)];
            int n=file.Read(bytes);if(n==0)return;
            var chars=new char[n+2];
            int count=generationDecoder.GetChars(bytes,0,n,chars,0,false);
            generationOffset+=n;
            generationView.AppendBatch(new string(chars,0,count),follow.Checked);
        }catch(IOException){}catch(UnauthorizedAccessException){}
    }
    async Task Guard(Func<Task> action,bool poll=false)
    {
        if(closed||busy)return;
        if(poll){if(!refreshGate.Wait(0))return;}
        else{
            busy=true;UpdateButtons();
            try{await refreshGate.WaitAsync(lifetime.Token);}
            catch(OperationCanceledException){busy=false;return;}
        }
        try{if(!closed)await action();}
        catch(OperationCanceledException) when(lifetime.IsCancellationRequested){}
        catch(Exception e){
            if(!closed){
                if(poll){connected=false;SetText(connection,"Local runtime · disconnected");}
                SetText(status,(poll?"Local Roots connection: ":"")+e.Message);
            }
        }
        finally{
            refreshGate.Release();
            if(!poll)busy=false;
            if(!closed)UpdateButtons();
        }
    }
    void UpdateButtons()
    {
        startProgramming.Enabled=connected&&!busy&&!activeJob;
        continueProgramming.Enabled=connected&&!busy&&!activeJob&&selectedJob?.Status=="Completed"&&selectedProject!=null;
    }
    HttpRequestMessage Request(HttpMethod method,string path)
    {
        if(!File.Exists(LotusNodeInstance.TokenPath))throw new IOException("Waiting for Roots session token.");
        var req=new HttpRequestMessage(method,path);
        req.Headers.Add("X-SixStars-Token",File.ReadAllText(LotusNodeInstance.TokenPath).Trim());return req;
    }
    const string Prefix="lotus/development/";
    async Task<T> Get<T>(string path)
    {
        using var req=Request(HttpMethod.Get,path);using var r=await http.SendAsync(req,lifetime.Token);
        if(!r.IsSuccessStatusCode)throw new IOException("Roots host "+(int)r.StatusCode+" · "+path+" · "+await r.Content.ReadAsStringAsync(lifetime.Token));
        return await r.Content.ReadFromJsonAsync<T>(Json,lifetime.Token)??throw new IOException("Empty host response.");
    }
    async Task<T> Post<T>(string path,object? value)
    {
        using var req=Request(HttpMethod.Post,path);req.Content=JsonContent.Create(value,options:Json);
        using var r=await http.SendAsync(req,lifetime.Token);
        if(!r.IsSuccessStatusCode)throw new IOException("Roots host "+(int)r.StatusCode+" · "+path);
        return await r.Content.ReadFromJsonAsync<T>(Json,lifetime.Token)??throw new IOException("Empty host response.");
    }
    async Task<DevelopmentDesktopSnapshot?> SnapshotAsync(Guid run)
    {
        using var req=Request(HttpMethod.Get,Prefix+run+"/desktop");
        if(etag!=null)req.Headers.TryAddWithoutValidation("If-None-Match",etag);
        using var r=await http.SendAsync(req,lifetime.Token);
        if(r.StatusCode==System.Net.HttpStatusCode.NotModified)return null;
        if(!r.IsSuccessStatusCode)throw new IOException("Roots activity HTTP "+(int)r.StatusCode);
        var result=await r.Content.ReadFromJsonAsync<DevelopmentDesktopSnapshot>(Json,lifetime.Token)
            ??throw new IOException("Empty activity snapshot.");
        if(result.Run!=run)throw new IOException("Activity run correlation.");
        if(!closed&&selectedRun==run)etag=r.Headers.ETag?.Tag;
        return result;
    }
    DevelopmentWorkspaceGrant SelectedGrant()=>((grants.SelectedItem as GrantItem)?.Grant)
        ??throw new InvalidOperationException("Select a workspace permission.");
    static string DefaultWorkspace(string objective)
    {
        var words=objective.Split((char[]?)null,StringSplitOptions.RemoveEmptyEntries).Take(7);
        string slug=new string(string.Join("-",words).ToLowerInvariant()
            .Select(c=>char.IsAsciiLetterOrDigit(c)||c=='-'?c:'-').Take(64).ToArray()).Trim('-');
        if(slug.Length==0)slug="project";
        string parent=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.MyDocuments),"Roots","Projects");
        string candidate=Path.Combine(parent,slug);
        for(int i=2;Directory.Exists(candidate)||File.Exists(candidate);i++)candidate=Path.Combine(parent,slug+"-"+i);
        return candidate;
    }
    async Task<DevelopmentWorkspaceGrant> EnsureGrantAsync(string text)
    {
        string path=Path.TrimEndingDirectorySeparator(string.IsNullOrWhiteSpace(workspace.Text)?
            DefaultWorkspace(text):Path.GetFullPath(workspace.Text.Trim()));
        if(string.Equals(path,Path.GetPathRoot(path),StringComparison.OrdinalIgnoreCase))
            throw new ArgumentException("Select a project folder, not a drive root.");
        workspace.Text=path;
        var existing=(await Get<DevelopmentWorkspaceGrant[]>(Prefix+"grants")).FirstOrDefault(g=>
            g.Peer==null&&g.Implement&&g.Scope.SequenceEqual(new[]{"."})&&
            !g.DiscoverDocumentation&&g.OperationGrants is not {Length:>0}&&
            g.ValidationProfile==null&&g.Reasoning==null&&!g.RetainUnderstandingCache&&
            string.Equals(Path.TrimEndingDirectorySeparator(Path.GetFullPath(g.Workspace)),path,StringComparison.OrdinalIgnoreCase));
        if(existing!=null)return existing;
        if(MessageBox.Show(this,"Allow local programming within this project?\r\n\r\n"+path+
            "\r\n\r\n"+(publishOnCompletion.Checked?
                "Completed changes will be published automatically after conflict checks. Unverified files are not claimed to be tested.":
                "Files remain staged until you publish them."),
            "Workspace permission",MessageBoxButtons.YesNo,MessageBoxIcon.Question)!=DialogResult.Yes)
            throw new OperationCanceledException("Workspace permission not granted.");
        Directory.CreateDirectory(path);
        string name=Path.GetFileName(path);
        if(name.Length>100)name=name[..100];
        var grant=new DevelopmentWorkspaceGrant(Guid.NewGuid(),name,path,["."]);
        grant.Validate();
        return await Post<DevelopmentWorkspaceGrant>(Prefix+"grants",grant);
    }
    async Task RevokeAsync()
    {
        var g=SelectedGrant();
        if(MessageBox.Show(this,"Revoke "+g.Label+"? An active run using this grant will be stopped.","Revoke",MessageBoxButtons.YesNo)!=DialogResult.Yes)return;
        await Post<JsonElement>(Prefix+"grants/remove",new DevelopmentGrantRemove(g.Id));await RefreshAsync();
    }
    async Task StartAsync()
    {
        string text=objective.Text.Trim();
        if(string.IsNullOrWhiteSpace(text))throw new ArgumentException("Enter a programming assignment.");
        DevelopmentWorkspaceGrant g;
        if(uncertainRun!=Guid.Empty){
            if(uncertainParent!=null||uncertainPublish!=publishOnCompletion.Checked)
                throw new InvalidOperationException("Retry the previous action with its original publication option.");
            g=(await Get<DevelopmentWorkspaceGrant[]>(Prefix+"grants")).Single(x=>x.Id==uncertainGrant);
            if(uncertainObjective!=text||!string.Equals(g.Workspace,workspace.Text,StringComparison.OrdinalIgnoreCase))
                throw new InvalidOperationException("An earlier start is unresolved. Restore its path and task before retrying.");
        }else{
            g=await EnsureGrantAsync(text);
            uncertainRun=Guid.NewGuid();uncertainGrant=g.Id;uncertainObjective=text;
            uncertainParent=null;uncertainPublish=publishOnCompletion.Checked;
        }
        var job=await Post<DevelopmentJobView>(Prefix+"jobs",new DevelopmentGrantStart(g.Id,uncertainRun,text,uncertainPublish));
        if(job.Run!=uncertainRun||job.Grant!=g.Id)throw new IOException("Development start correlation.");
        selectedRun=job.Run;ClearPending();objective.Clear();
        await RefreshAsync(g.Id);
    }
    void ClearPending(){uncertainRun=Guid.Empty;uncertainGrant=Guid.Empty;uncertainObjective="";uncertainParent=null;}
    async Task ContinueAsync()
    {
        string text=objective.Text.Trim();
        if(string.IsNullOrWhiteSpace(text))throw new ArgumentException("Enter a follow-up instruction.");
        var parent=selectedJob??throw new InvalidOperationException("Select a completed conversation turn.");
        var grant=selectedProject??throw new InvalidOperationException("Project permission unavailable.");
        if(parent.Status!="Completed")throw new InvalidOperationException("Wait for the previous turn to finish.");
        if(uncertainRun!=Guid.Empty&&(uncertainParent!=parent.Run||uncertainGrant!=grant.Id||
            uncertainObjective!=text||uncertainPublish!=publishOnCompletion.Checked))
            throw new InvalidOperationException("Retry the previous follow-up with its original text and publication option.");
        workspace.Text=grant.Workspace;
        if(parent.Changes>0&&parent.Publication!="Committed"){
            // Old staged-only runs are supported: explicit review and
            // publication must succeed before creating the new snapshot.
            await ApplyAsync();
            var state=await Get<DevelopmentJobView>(Prefix+"jobs/"+parent.Run);
            if(state.Publication!="Committed"){
                SetText(status,"Publish the previous staged files before continuing.");return;
            }
        }
        if(uncertainRun==Guid.Empty){
            uncertainRun=Guid.NewGuid();uncertainGrant=grant.Id;uncertainObjective=text;
            uncertainParent=parent.Run;uncertainPublish=publishOnCompletion.Checked;
        }
        var job=await Post<DevelopmentJobView>(Prefix+"jobs",
            new DevelopmentGrantStart(grant.Id,uncertainRun,text,uncertainPublish,parent.Run));
        if(job.Run!=uncertainRun||job.Grant!=grant.Id||job.ParentRun!=parent.Run)throw new IOException("Follow-up correlation.");
        selectedRun=job.Run;ClearPending();objective.Clear();tabs.SelectedTab=activityTab;
        await RefreshAsync(grant.Id);
    }
    async Task OpenProjectAsync()
    {
        var project=selectedProject??throw new InvalidOperationException("Select a project conversation.");
        if(!Directory.Exists(project.Workspace))throw new IOException("Project directory unavailable.");
        Process.Start(new ProcessStartInfo(project.Workspace){UseShellExecute=true});
        await Task.CompletedTask;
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
        connected=true;SetText(connection,"Local runtime · connected");
        activeJob=catalog.Runs.Any(x=>x.Status is "Queued" or "Running");
        int interval=activeJob?1500:4000;if(timer.Interval!=interval)timer.Interval=interval;
        updating=true;
        try{
            var newGrants=g.Select(x=>new GrantItem(x)).ToArray();
            if(!grants.Items.Cast<GrantItem>().Select(x=>x.Grant.Id).SequenceEqual(newGrants.Select(x=>x.Grant.Id))){
                grants.BeginUpdate();try{grants.Items.Clear();grants.Items.AddRange(newGrants);}finally{grants.EndUpdate();}
            }
            if(previous.HasValue){for(int i=0;i<grants.Items.Count;i++)if(((GrantItem)grants.Items[i]!).Grant.Id==previous.Value&&grants.SelectedIndex!=i)grants.SelectedIndex=i;}
            if(grants.SelectedIndex<0&&grants.Items.Count>0)grants.SelectedIndex=0;
            var rows=catalog.Runs.Select(x=>new RunItem(x)).ToArray();
            if(!runs.Items.Cast<RunItem>().Select(x=>(x.Job.Run,x.ToString())).SequenceEqual(rows.Select(x=>(x.Job.Run,x.ToString())))){
                var top=runs.Items.Count>0?((RunItem)runs.Items[runs.TopIndex]!).Job.Run:Guid.Empty;
                runs.BeginUpdate();try{
                    for(int i=0;i<rows.Length;i++){
                        if(i<runs.Items.Count&&((RunItem)runs.Items[i]!).Job.Run==rows[i].Job.Run){
                            if(runs.Items[i]!.ToString()!=rows[i].ToString())runs.Items[i]=rows[i];
                        }else{
                            int found=-1;
                            for(int j=i+1;j<runs.Items.Count;j++)if(((RunItem)runs.Items[j]!).Job.Run==rows[i].Job.Run){found=j;break;}
                            if(found>=0)runs.Items.RemoveAt(found);
                            runs.Items.Insert(i,rows[i]);
                        }
                    }
                    while(runs.Items.Count>rows.Length)runs.Items.RemoveAt(runs.Items.Count-1);
                    int topIndex=Array.FindIndex(rows,x=>x.Job.Run==top);if(topIndex>=0)runs.TopIndex=topIndex;
                }finally{runs.EndUpdate();}
            }
            if(!rows.Any(x=>x.Job.Run==selectedRun))selectedRun=Guid.Empty;
            for(int i=0;i<runs.Items.Count;i++)if(((RunItem)runs.Items[i]!).Job.Run==selectedRun&&runs.SelectedIndex!=i)runs.SelectedIndex=i;
            if(selectedRun==Guid.Empty&&rows.Length>0){selectedRun=rows[0].Job.Run;runs.SelectedIndex=0;}
        }finally{updating=false;}
        ResetDisplay();
        Guid run=selectedRun;
        if(run==Guid.Empty){selectedJob=null;selectedProject=null;SetText(status,"Ready · start an assignment");return;}
        var view=catalog.Runs.FirstOrDefault(x=>x.Run==run);
        if(view==null)return;
        selectedJob=view;selectedProject=g.SingleOrDefault(x=>x.Id==view.Grant&&x.Peer==null);
        if(selectedProject!=null&&(tabs.SelectedTab==conversationTab||conversationKey.Length==0||
            view.Status=="Completed"&&conversationKey!=run+":"+view.Status+":"+view.Publication)){
            var thread=await Get<DevelopmentConversation>(Prefix+"jobs/"+run+"/conversation");
            if(closed||selectedRun!=run)return;
            var messages=new StringBuilder();
            foreach(var turn in thread.Turns){
                messages.AppendLine("YOU").AppendLine(turn.Objective).AppendLine();
                messages.AppendLine("LOTUS · "+turn.Status+" · "+(turn.Publication??"not published"))
                    .AppendLine(turn.Summary??"Working…").AppendLine();
            }
            SetText(conversation,messages.ToString());
            conversationKey=run+":"+view.Status+":"+view.Publication;
        }
        try{
            var result=await SnapshotAsync(run);
            if(closed||selectedRun!=run)return;
            if(result!=null)RenderSnapshot(result);
            if(view.Publication=="Committed"){
                SetText(count,view.Changes+" files published");
                SetText(status,"Completed · published to "+selectedProject?.Workspace);
            }else if(view.Publication is "Blocked" or "NeedsInspection" or "RolledBack"){
                SetText(status,view.Detail??"Publication needs inspection · staged files retained");
            }
        }catch(IOException) when(view.Status is "Queued" or "Running"){
            if(!closed&&selectedRun==run&&displayed.Count==0)SetText(status,"Preparing workspace…");
        }catch(IOException) when(view.Status is "Failed" or "Interrupted"){
            if(!closed&&selectedRun==run)SetText(status,view.Status+" · "+view.Detail+" · See Runtime log");
        }
        if(!closed&&selectedRun==run&&(generationPath==null||tabs.SelectedTab==nativeTab||view.Status=="Running"&&displayed.LastOrDefault()?.Kind=="LoadingModel")){
            var log=await Get<JsonElement>(Prefix+run+"/diagnostics");
            if(closed||selectedRun!=run)return;
            if(log.TryGetProperty("generationPath",out var generation))generationPath=generation.GetString();
            TailGeneration();
            string text=log.GetProperty("text").GetString()??"";
            if(text!=lastNative){
                if(!text.StartsWith(lastNative,StringComparison.Ordinal)){nativeLog.Clear();lastNative="";}
                nativeLog.AppendBatch(text[lastNative.Length..],follow.Checked);
                lastNative=text;
            }
        }
    }
    void RenderSnapshot(DevelopmentDesktopSnapshot result)
    {
        if(displayed.Count>result.Events.Length||!displayed.SequenceEqual(result.Events.Take(displayed.Count))){
            displayed.Clear();output.Clear();
        }
        var added=result.Events.Skip(displayed.Count).ToArray();
        if(added.Length>0){output.AppendEvents(added,follow.Checked);displayed.AddRange(added);}
        var last=result.Events.LastOrDefault();
        SetText(status,last==null?result.Status:result.Status+" · "+last.Kind+" · "+last.Detail);
        SetText(count,result.Changes.Length+" staged changes");
        var summary=new StringBuilder();
        foreach(string op in result.Operations){
            summary.AppendLine((result.Outcomes.ContainsKey(op)?"✓  ":"○  ")+op.Replace('_',' '));
            if(result.Outcomes.TryGetValue(op,out string? text))summary.AppendLine(text);
            summary.AppendLine();
        }
        var revised=result.Events.LastOrDefault(e=>e.Kind=="RevisedPlan");
        if(revised!=null)summary.AppendLine("LATEST REVISED PLAN\r\n"+revised.Detail);
        SetText(plan,summary.ToString());
        var existing=changedFiles.Items.Cast<ListViewItem>().ToDictionary(i=>i.Name,StringComparer.Ordinal);
        var wanted=result.Changes.ToDictionary(c=>c.Path,StringComparer.Ordinal);
        if(existing.Count!=wanted.Count||wanted.Any(pair=>!existing.TryGetValue(pair.Key,out var row)||row.SubItems[1].Text!=(pair.Value.Before==null?"Created":"Modified"))){
            changedFiles.BeginUpdate();try{
                foreach(var row in existing.Values.Where(row=>!wanted.ContainsKey(row.Name)))changedFiles.Items.Remove(row);
                foreach(var c in result.Changes){
                    string kind=c.Before==null?"Created":"Modified";
                    if(existing.TryGetValue(c.Path,out var row)){if(row.SubItems[1].Text!=kind)row.SubItems[1].Text=kind;}
                    else changedFiles.Items.Add(new ListViewItem(new[]{c.Path,kind}){Name=c.Path});
                }
            }finally{changedFiles.EndUpdate();}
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
        SetText(review,text.ToString());tabs.SelectedTab=reviewTab;
        if(!preview.CanApply){status.Text="Cannot apply this revision. Inspect conflicts and retained state.";return;}
        if(MessageBox.Show(this,"Apply ALL "+preview.Changes.Length+" staged file changes to the original repository? "+
            (preview.ValidationPassed?"Configured validation passed. ":"This revision is not build/test verified. ")+
            "Stop other edits before applying. Review the staged files first.","Approve exact staged revision",
            MessageBoxButtons.YesNo,MessageBoxIcon.Warning)!=DialogResult.Yes)return;
        var receipt=await Post<DevelopmentApplyReceipt>(Prefix+run+"/apply",new DevelopmentApplyRequest(run,preview.Revision));
        SetText(review,JsonSerializer.Serialize(receipt,new JsonSerializerOptions(Json){WriteIndented=true}));tabs.SelectedTab=reviewTab;
        await RefreshAsync();
    }
    async Task ApplyStatusAsync()
    {
        var receipt=await Get<DevelopmentApplyReceipt>(Prefix+SelectedRun()+"/apply-status");
        SetText(review,JsonSerializer.Serialize(receipt,new JsonSerializerOptions(Json){WriteIndented=true}));tabs.SelectedTab=reviewTab;
    }
}
