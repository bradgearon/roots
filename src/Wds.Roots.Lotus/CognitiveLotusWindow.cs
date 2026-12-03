// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Net.Http.Json;
using System.Text.Json;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Lotus;

internal sealed class CognitiveLotusWindow:Form
{
    static readonly JsonSerializerOptions Json=new(JsonSerializerDefaults.Web);
    readonly ListBox list=new(){Dock=DockStyle.Fill,IntegralHeight=false};
    readonly TextBox address=new(){Dock=DockStyle.Fill,PlaceholderText="root://id/…/lotus/…"};
    readonly TextBox title=new(){Dock=DockStyle.Fill,MaxLength=160,PlaceholderText="Lotus title"};
    readonly TextBox objective=new(){Dock=DockStyle.Fill,Multiline=true,MaxLength=6000,ScrollBars=ScrollBars.Vertical,PlaceholderText="Persistent objective"};
    readonly TextBox instruction=new(){Dock=DockStyle.Fill,Multiline=true,MaxLength=6000,ScrollBars=ScrollBars.Vertical,PlaceholderText="Send an instruction to the primary worker…"};
    readonly TextBox output=new(){Dock=DockStyle.Fill,Multiline=true,ReadOnly=true,ScrollBars=ScrollBars.Vertical,WordWrap=true};
    readonly TextBox engine=new(){Dock=DockStyle.Fill,PlaceholderText="Trusted llama-server.exe"};
    readonly TextBox model=new(){Dock=DockStyle.Fill,PlaceholderText="Local GGUF model"};
    readonly CheckBox gpu=new(){Text="GPU (default)",Checked=true,AutoSize=true};
    readonly CheckBox retain=new(){Text="Allow retained native pages on authorized worker",AutoSize=true};
    readonly ComboBox workers=new(){Dock=DockStyle.Fill,DropDownStyle=ComboBoxStyle.DropDownList};
    readonly ComboBox models=new(){Dock=DockStyle.Fill,DropDownStyle=ComboBoxStyle.DropDownList};
    readonly Label status=new(){AutoSize=true,MaximumSize=new Size(900,0)};
    readonly Label heading=new(){AutoSize=true,MaximumSize=new Size(900,0)};
    readonly Button send=new(){Text="Send instruction",AutoSize=true};
    readonly Button create=new(){Text="Create Lotus",AutoSize=true};
    readonly Button prepare=new(){Text="Prepare model",AutoSize=true};
    readonly Button arm=new(){Text="Authorize selected peer as owner",AutoSize=true};
    readonly System.Windows.Forms.Timer timer=new(){Interval=1000};
    readonly CancellationTokenSource lifetime=new();
    readonly Dictionary<string,string> attached=new(StringComparer.Ordinal);
    string? selected;int cursor;bool polling,updatingList,sending,creating,preparing;
    CognitiveInstruction? uncertain;
    CognitiveCreate? uncertainCreate;
    CognitiveStatus? runtime;
    sealed record Entry(string Address,string Label){public override string ToString()=>Label;}
    sealed record Worker(string? Pin,string Label){public override string ToString()=>Label;}
    static string AttachPath=>Path.Combine(PoeticProvider.DirectoryPath,"cognitive-addresses.json");

    internal CognitiveLotusWindow()
    {
        Text=$"Roots · Lotuses · node {LotusNodeInstance.Slot}";Size=new Size(1200,900);MinimumSize=new Size(850,690);
        Font=new Font("Segoe UI",10);
        var split=new SplitContainer{Dock=DockStyle.Fill,Size=new Size(1100,800),SplitterDistance=300,FixedPanel=FixedPanel.Panel1};
        Controls.Add(split);
        var left=new TableLayoutPanel{Dock=DockStyle.Fill,ColumnCount=1,Padding=new Padding(10)};
        left.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100));
        split.Panel1.Controls.Add(left);
        var right=new TableLayoutPanel{Dock=DockStyle.Fill,ColumnCount=1,Padding=new Padding(12),AutoScroll=true};
        right.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100));split.Panel2.Controls.Add(right);
        static void Add(TableLayoutPanel panel,Control c,SizeType type=SizeType.AutoSize,float size=0)
        {int row=panel.RowCount++;panel.RowStyles.Add(new RowStyle(type,size));panel.Controls.Add(c,0,row);}
        static Label Label(string text)=>new(){Text=text,AutoSize=true};
        static FlowLayoutPanel Bar(params Control[] items)
        {var p=new FlowLayoutPanel{Dock=DockStyle.Fill,AutoSize=true};p.Controls.AddRange(items);return p;}
        var open=new Button{Text="Join / open shared address",AutoSize=true};
        var copy=new Button{Text="Copy selected address",AutoSize=true};
        var telephone=new Button{Text="Telephone",AutoSize=true};
        var poetic=new Button{Text="Poetic experiment",AutoSize=true};
        var meshSetup=new Button{Text="Mesh setup / invitation",AutoSize=true};
        var manageJoins=new Button{Text="Manage join requests",AutoSize=true};
        Add(left,Label("Owned and attached Lotuses"));Add(left,list,SizeType.Percent,100);
        Add(left,address);Add(left,open);Add(left,copy);Add(left,manageJoins);Add(left,meshSetup);Add(left,Bar(telephone,poetic));
        telephone.Enabled=LotusNodeInstance.Slot==1;
        Add(right,Label("Intelligence · backend Axon model"));Add(right,models);
        Add(right,Label("Additional catalog models (not hosted): Gemma 3 270M, Qwen3.5 0.8B, Gemma 3 1B."));
        models.SelectedIndexChanged+=(_,_)=>RefreshWorkerChoice();
        Add(right,Label("Native KV experiment configuration (optional)"));
        Add(right,Picker(engine,"llama-server.exe|llama-server.exe"));Add(right,Picker(model,"GGUF model|*.gguf"));
        Add(right,Bar(gpu,prepare));Add(right,retain);
        Add(right,Label("Worker / owner authorization · private Axons only"));Add(right,workers);
        var disarm=new Button{Text="Revoke worker authorization",AutoSize=true};
        Add(right,Bar(arm,disarm));Add(right,status);
        Add(right,Label("Create an open-ended Lotus"));Add(right,title);Add(right,objective,SizeType.Absolute,70);Add(right,create);
        Add(right,Label("Gemma knowledge: enter knowledge: <topic> to resolve a short explicit need through selected private Axons."));
        Add(right,heading);Add(right,output,SizeType.Percent,100);Add(right,instruction,SizeType.Absolute,65);Add(right,send);
        workers.Items.Add(new Worker(null,"Local GPU / selected local backend"));workers.SelectedIndex=0;
        try{var p=PoeticProvider.Read();engine.Text=p.EnginePath;model.Text=p.ModelPath;gpu.Checked=p.GpuLayers!=0;retain.Checked=p.RetainPages;}catch{}
        try{if(File.Exists(AttachPath)&&new FileInfo(AttachPath).Length<65536)
            foreach(var a in JsonSerializer.Deserialize<string[]>(File.ReadAllText(AttachPath),Json)??[])
                attached[CognitiveLotusAddress.Parse(a).ToString()]=a;}catch{}
        list.SelectedIndexChanged+=(_,_)=>{
            if(!updatingList&&list.SelectedItem is Entry e){SelectAddress(e.Address);_ = PollAsync();}
        };
        open.Click+=async(_,_)=>await Guard(async()=>{
            string a=CognitiveLotusAddress.Parse(address.Text.Trim()).ToString();
            using var client=Client();
            var receipt=await Post<CognitiveJoinReceipt>(client,"join",new CognitiveJoin(a,Guid.NewGuid(),[]),lifetime.Token);
            if(receipt.Status!="Approved"){status.Text="Join "+receipt.Status+". Open the address again after leader approval.";return;}
            var view=await Post<CognitiveView>(client,"open",new CognitiveOpen(a),lifetime.Token);
            attached[a]=view.Summary.Info.Title;SaveAttached();SelectAddress(a);await PollAsync();
        });
        copy.Click+=(_,_)=>{if(selected!=null)Clipboard.SetText(selected);};
        meshSetup.Click+=(_,_)=>ShowMeshSetup();
        manageJoins.Click+=async(_,_)=>await Guard(ManageJoinsAsync);
        telephone.Click+=(_,_)=>new LotusWindow(Environment.GetEnvironmentVariable("ROOTS_TELEPHONE_PHONE")??"").Show(this);
        poetic.Click+=(_,_)=>new PoeticLotusWindow().Show(this);
        create.Click+=async(_,_)=>await Guard(CreateAsync);
        send.Click+=async(_,_)=>await Guard(SendAsync);
        prepare.Click+=async(_,_)=>await Guard(PrepareAsync);
        arm.Click+=async(_,_)=>await Guard(async()=>{
            var peer=(workers.SelectedItem as Worker)?.Pin??throw new InvalidOperationException("Select the owner device.");
            if(MessageBox.Show(this,"Allow this private owner to send native inference state for one hour? Astro sharing must be enabled.",
                "Authorize worker",MessageBoxButtons.YesNo,MessageBoxIcon.Warning)!=DialogResult.Yes)return;
            using var client=Client();await Post<CognitiveStatus>(client,"arm",new CognitiveArm(peer),lifetime.Token);await PollAsync();
        });
        disarm.Click+=async(_,_)=>await Guard(async()=>{
            using var client=Client();await Post<CognitiveStatus>(client,"arm",new CognitiveArm(null),lifetime.Token);await PollAsync();
        });
        timer.Tick+=async(_,_)=>await PollAsync();
        Shown+=async(_,_)=>{timer.Start();await PollAsync();};
        FormClosing+=(_,_)=>{timer.Stop();lifetime.Cancel();};
        FormClosed+=(_,_)=>timer.Dispose();
    }
    void RefreshWorkerChoice()
    {
        // Worker selection is also used by the independent native authorization
        // control. Disable only the create-time remote selection by clearing it.
        if(models.SelectedItem is LotusModelOption {NativeState:false}&&workers.Items.Count>0)
            workers.SelectedIndex=0;
    }
    static Control Picker(TextBox field,string filter)
    {
        var row=new TableLayoutPanel{Dock=DockStyle.Fill,AutoSize=true,ColumnCount=2};
        row.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100));row.ColumnStyles.Add(new ColumnStyle(SizeType.AutoSize));
        var browse=new Button{Text="Browse…",AutoSize=true};row.Controls.Add(field,0,0);row.Controls.Add(browse,1,0);
        browse.Click+=(_,_)=>{using var picker=new OpenFileDialog{Filter=filter,CheckFileExists=true};
            if(picker.ShowDialog()==DialogResult.OK)field.Text=picker.FileName;};
        return row;
    }
    static HttpClient Client()=>AdminClient("lotus/cognitive/");
    static HttpClient AdminClient(string path="")
    {
        string token=File.ReadAllText(LotusNodeInstance.TokenPath).Trim();
        var client=new HttpClient(new HttpClientHandler{UseProxy=false,AllowAutoRedirect=false}){
            BaseAddress=new Uri(LotusNodeInstance.AdminBase+path),Timeout=Timeout.InfiniteTimeSpan};
        client.DefaultRequestHeaders.Add("X-SixStars-Token",token);return client;
    }
    static async Task<T> Post<T>(HttpClient client,string path,object? request,CancellationToken ct) where T:class
    {
        using var response=await client.PostAsJsonAsync(path,request,Json,ct);
        if(!response.IsSuccessStatusCode)throw new IOException("Roots host returned "+(int)response.StatusCode+" for "+path+".");
        return await response.Content.ReadFromJsonAsync<T>(Json,ct)??throw new IOException("Missing Lotus response.");
    }
    async Task ManageJoinsAsync()
    {
        if(selected==null)return;
        string a=selected;using var client=Client();
        var view=await Post<CognitiveView>(client,"open",new CognitiveOpen(a),lifetime.Token);
        var requests=view.JoinRequests??[];
        if(requests.Length==0){MessageBox.Show(this,"No pending requests you can manage.");return;}
        foreach(var request in requests){
            var answer=MessageBox.Show(this,"Requesting identity:\n"+request.Actor+"\nAdditional Axons:\n"+
                string.Join("\n",request.Nodes)+"\n\nAllow these identities to read and instruct this Lotus?",
                "Lotus membership",MessageBoxButtons.YesNoCancel,MessageBoxIcon.Question);
            if(answer==DialogResult.Cancel)break;
            await Post<CognitiveJoinReceipt>(client,"join-decision",new CognitiveJoinDecision(a,request.RequestId,answer==DialogResult.Yes),lifetime.Token);
        }
        await PollAsync();
    }
    void ShowMeshSetup()
    {
        var dialog=new Form{Text=$"Roots Mesh setup · node {LotusNodeInstance.Slot}",Width=740,Height=510,StartPosition=FormStartPosition.CenterParent};
        var panel=new FlowLayoutPanel{Dock=DockStyle.Fill,FlowDirection=FlowDirection.TopDown,WrapContents=false,AutoScroll=true,Padding=new Padding(10)};
        dialog.Controls.Add(panel);
        var identity=new Label{AutoSize=true,MaximumSize=new Size(680,0),Text="Loading identity…"};
        var invitation=new TextBox{Width=660,Multiline=true,Height=65,ReadOnly=true,ScrollBars=ScrollBars.Vertical};
        var paste=new TextBox{Width=660,Multiline=true,Height=65,PlaceholderText="Paste the other device's private Mesh invitation"};
        var peers=new ComboBox{Width=660,DropDownStyle=ComboBoxStyle.DropDownList};
        var result=new Label{AutoSize=true,MaximumSize=new Size(680,0)};
        Button ButtonFor(string text,Func<Task> act){
            var b=new Button{Text=text,AutoSize=true};b.Click+=async(_,_)=>{
                try{b.Enabled=false;await act();}catch(Exception e){result.Text=e.Message;}finally{b.Enabled=true;}
            };return b;
        }
        async Task Refresh(){
            using var admin=AdminClient();using var client=Client();
            var info=await client.GetFromJsonAsync<CognitiveStatus>("status",Json,lifetime.Token)??throw new IOException("No node status.");
            identity.Text="Private DID: root://id/"+info.LocalPin+"\nMesh TCP "+LotusNodeInstance.MeshPort+" · admin "+LotusNodeInstance.AdminPort+" · inference "+LotusNodeInstance.InferencePort+
                (info.EncounterPin==null?"":"\nEncounter Axon: "+info.EncounterPin+" · Lotus TLS port "+info.EncounterPort);
            using var inv=await admin.GetFromJsonAsync<JsonDocument>("mesh/invitations",Json,lifetime.Token);
            invitation.Text=inv?.RootElement.GetProperty("items").EnumerateArray().Select(x=>x.GetString()).FirstOrDefault()??"Enable private Mesh listening.";
            var prior=(peers.SelectedItem as CognitivePeer)?.Pin;peers.Items.Clear();peers.Items.AddRange(info.Peers.Cast<object>().ToArray());
            for(int i=0;i<peers.Items.Count;i++)if(((CognitivePeer)peers.Items[i]!).Pin==prior)peers.SelectedIndex=i;
            if(peers.SelectedIndex<0&&peers.Items.Count>0)peers.SelectedIndex=0;
        }
        panel.Controls.Add(identity);
        panel.Controls.Add(ButtonFor("Enable private Mesh listening",async()=>{
            using var admin=AdminClient();await Post<JsonDocument>(admin,"mesh/listen",new{enabled=true},lifetime.Token);await Refresh();
        }));
        panel.Controls.Add(invitation);
        panel.Controls.Add(ButtonFor("Copy my private invitation",()=>{if(invitation.Text.StartsWith("roots://mesh/"))Clipboard.SetText(invitation.Text);return Task.CompletedTask;}));
        panel.Controls.Add(paste);
        panel.Controls.Add(ButtonFor("Bind Axon",async()=>{
            using var admin=AdminClient();await Post<JsonDocument>(admin,"mesh/bind",new{invitation=paste.Text.Trim()},lifetime.Token);paste.Clear();await Refresh();
        }));
        panel.Controls.Add(ButtonFor("Enable Astro sharing (explicit)",async()=>{
            using var admin=AdminClient();await Post<JsonDocument>(admin,"mesh/compute/policy",new AstroSharePolicy(Enabled:true,AllowHeadless:true,MaxOperations:1),lifetime.Token);result.Text="Astro sharing enabled; physical hardware checks still apply.";
        }));
        panel.Controls.Add(peers);
        panel.Controls.Add(ButtonFor("Grant selected Axon compute",async()=>{
            if(peers.SelectedItem is not CognitivePeer p)throw new InvalidOperationException("Select a bound peer.");
            if(!p.CanWork&&MessageBox.Show(dialog,"Allow this Encounter identity to execute its cognitive Lotuses using this node’s GPU? This is separate from public knowledge exchange and lasts until revoked or host restart.", "Grant Lotus compute",MessageBoxButtons.YesNo,MessageBoxIcon.Warning)!=DialogResult.Yes)return;
            using var admin=AdminClient();await Post<JsonDocument>(admin,"mesh/compute/grant",new{pin=p.Pin,enabled=true},lifetime.Token);result.Text="Compute granted to "+p.Pin[..12];
        }));
        panel.Controls.Add(ButtonFor("Revoke selected Axon compute",async()=>{
            if(peers.SelectedItem is not CognitivePeer p)throw new InvalidOperationException("Select a bound peer.");
            using var admin=AdminClient();await Post<JsonDocument>(admin,"mesh/compute/grant",new{pin=p.Pin,enabled=false},lifetime.Token);result.Text="Compute revoked.";
        }));
        panel.Controls.Add(result);
        dialog.Shown+=async(_,_)=>{try{await Refresh();}catch(Exception e){result.Text=e.Message;}};
        dialog.ShowDialog(this);dialog.Dispose();
    }
    async Task Guard(Func<Task> work)
    {try{await work();}catch(OperationCanceledException) when(lifetime.IsCancellationRequested){}catch(Exception e){if(!IsDisposed)status.Text=e.Message;}}
    void SaveAttached()
    {
        PoeticProvider.EnsurePrivate(PoeticProvider.DirectoryPath);
        PoeticProvider.Atomic(AttachPath,attached.Keys.ToArray());
    }
    void SelectAddress(string a)
    {
        if(selected==a)return;
        selected=a;cursor=0;output.Clear();heading.Text=a;address.Text=a;
    }
    void UpdateList(CognitiveSummary[] owned)
    {
        var rows=owned.Select(s=>new Entry(s.Info.Address,s.Info.Title+" · "+s.Status)).ToList();
        rows.AddRange(attached.Where(a=>!rows.Any(r=>r.Address==a.Key)).Select(a=>new Entry(a.Key,a.Value+" · shared")));
        if(rows.Select(r=>r.Label+"\n"+r.Address).SequenceEqual(list.Items.Cast<Entry>().Select(r=>r.Label+"\n"+r.Address))&&
            (list.SelectedItem as Entry)?.Address==selected)return;
        updatingList=true;
        try
        {
            list.BeginUpdate();list.Items.Clear();foreach(var row in rows)list.Items.Add(row);
            int i=rows.FindIndex(r=>r.Address==selected);
            if(i>=0)list.SelectedIndex=i;
            else if(rows.Count>0&&selected==null){list.SelectedIndex=0;SelectAddress(rows[0].Address);}
        }
        finally{list.EndUpdate();updatingList=false;}
    }
    async Task PollAsync()
    {
        if(polling||IsDisposed||lifetime.IsCancellationRequested)return;
        polling=true;
        try
        {
            using var timeout=CancellationTokenSource.CreateLinkedTokenSource(lifetime.Token);timeout.CancelAfter(TimeSpan.FromSeconds(12));
            using var client=Client();var ct=timeout.Token;
            var s=await client.GetFromJsonAsync<CognitiveStatus>("status",Json,ct)??throw new IOException("No host status.");
            runtime=s;
            string? modelBefore=(models.SelectedItem as LotusModelOption)?.Id;
            var available=(s.Models??[new LotusModelOption(LotusIntelligenceModels.Native,"Configured native KV model",true,true)]).Where(m=>m.Selectable).ToArray();
            if(!available.SequenceEqual(models.Items.Cast<LotusModelOption>()))
            {
                models.Items.Clear();models.Items.AddRange(available.Cast<object>().ToArray());
                if(available.Length>0)models.SelectedIndex=Math.Max(0,Array.FindIndex(available,m=>m.Id==modelBefore));
            }
            if(!preparing)status.Text="Primary device: "+s.LocalPin[..12]+" · Native model: "+(s.Ready?s.Model:"not prepared")+
                (s.Models?.Any(m=>m.Id==LotusIntelligenceModels.Gemma&&m.Selectable)==true?" · Hosted Gemma configured (health checked on request)":"")+
                (s.Busy?" · native slot busy":"")+" · Astro "+(s.AstroSharing?"on":"off")+
                (s.ArmedOwner==null?"":" · worker armed until "+s.ArmUntil.LocalDateTime.ToString("T"));
            var old=(workers.SelectedItem as Worker)?.Pin;
            var options=new[]{new Worker(null,"Local GPU / selected local backend")}.Concat(s.Peers.Where(p=>p.CanWork).Select(p=>new Worker(p.Pin,p.ToString()))).ToArray();
            if(!options.SequenceEqual(workers.Items.Cast<Worker>()))
            {workers.Items.Clear();workers.Items.AddRange(options);workers.SelectedIndex=Math.Max(0,Array.FindIndex(options,w=>w.Pin==old));}
            UpdateList(await client.GetFromJsonAsync<CognitiveSummary[]>("list",Json,ct)??[]);
            string? a=selected;
            if(a==null)return;
            // Drain bounded pages; the durable cursor also resumes after a UI reconnect.
            for(int page=0;page<8;page++)
            {
                var view=await Post<CognitiveView>(client,"open",new CognitiveOpen(a,cursor),ct);
                if(selected!=a||IsDisposed)return;
                var info=view.Summary.Info;
                heading.Text=info.Title+" · "+view.Summary.Status+" · "+view.Summary.Pending+" pending\n"+
                    "Primary: "+info.Primary[..12]+" · Worker: "+(info.Worker==null?"local":info.Worker[..12])+
                    " · Model: "+(info.Model??LotusIntelligenceModels.Native)+"\n"+info.Address;
                if(cursor==0)output.AppendText("OBJECTIVE\n"+info.Objective+"\n\n");
                foreach(var e in view.Events)
                {
                    if(e.Sequence!=cursor+1)throw new IOException("Lotus event sequence mismatch.");
                    string text=e.Kind+" · "+e.Actor[..Math.Min(12,e.Actor.Length)]+" · "+e.At.LocalDateTime.ToString("T")+"\n"+e.Text;
                    if(e.Metrics!=null)text+="\nKV cached tokens: "+e.Metrics.CachedTokens+" · prompt: "+e.Metrics.PromptTokens+
                        " · generated: "+e.Metrics.GeneratedTokens;
                    if(e.Transfer!=null)text+="\nKV payload: "+e.Transfer.PayloadBytes+" B · reused: "+e.Transfer.ReusedBytes+" B";
                    if(e.PageStats!=null)text+="\nPage bytes requested: "+e.PageStats.RequestedBytes+" · reused: "+e.PageStats.ReusedBytes+" · retained: "+e.PageStats.RetainedBytes;
                    if(e.Metrics is {GpuPageUploads:>0} m)text+="\nGPU page uploads: "+m.GpuPageUploads+" · hits: "+m.GpuPageHits+" · evictions: "+m.GpuPageEvictions;
                    output.AppendText(text+"\n\n");cursor=e.Sequence;
                }
                if(cursor>=view.Summary.EventCount||view.Events.Length==0)break;
            }
        }
        catch(OperationCanceledException) when(lifetime.IsCancellationRequested){}
        catch(Exception e){if(!IsDisposed)status.Text="Lotus connection: "+e.Message;}
        finally{polling=false;}
    }
    async Task PrepareAsync()
    {
        if(preparing)return;preparing=true;prepare.Enabled=false;
        try
        {
            // Preserve compatible native cache settings selected in the existing model UI.
            PoeticProvider? existing=null;try{existing=PoeticProvider.Read();}catch{}
            var p=existing!=null&&existing.EnginePath==engine.Text.Trim()&&existing.ModelPath==model.Text.Trim()&&
                existing.GpuLayers==(gpu.Checked?99:0)?existing:new PoeticProvider(engine.Text.Trim(),model.Text.Trim(),gpu.Checked?99:0);
            if(retain.Checked&&!p.RetainPages&&MessageBox.Show(this,"Retained numerical pages may contain private context. Allow the existing cache retention policy for mutually authorized workers?",
                "Retain native state",MessageBoxButtons.YesNo,MessageBoxIcon.Warning)!=DialogResult.Yes){retain.Checked=false;return;}
            p=p with{RetainPages=retain.Checked};
            p.Save();status.Text="Preparing trusted model and native-state fingerprint…";
            using var client=Client();using var timeout=CancellationTokenSource.CreateLinkedTokenSource(lifetime.Token);
            timeout.CancelAfter(TimeSpan.FromMinutes(6));
            using var prepared=await Post<JsonDocument>(client,"prepare",new{prepare=true},timeout.Token);
        }
        finally{preparing=false;prepare.Enabled=true;await PollAsync();}
    }
    async Task CreateAsync()
    {
        if(creating)return;
        if(runtime==null||models.SelectedItem is not LotusModelOption choice)throw new InvalidOperationException("Connect to the Roots backend first.");
        var modelId=runtime.Models==null?null:choice.Id;
        var peer=LotusIntelligenceModels.Hosted(modelId)?null:(workers.SelectedItem as Worker)?.Pin;
        if(peer!=null&&MessageBox.Show(this,"This private worker will receive native state and may recover the objective and instructions. It can also open and instruct this Lotus.",
            "Create shared Lotus",MessageBoxButtons.YesNo,MessageBoxIcon.Warning)!=DialogResult.Yes)return;
        string name=title.Text.Trim(),goal=objective.Text.Trim();
        var request=uncertainCreate!=null&&uncertainCreate.Title==name&&uncertainCreate.Objective==goal&&uncertainCreate.Worker==peer&&uncertainCreate.Model==modelId?
            uncertainCreate:new CognitiveCreate(Guid.NewGuid(),name,goal,peer,Model:modelId);
        uncertainCreate=request;creating=true;create.Enabled=false;
        try
        {
            using var client=Client();using var timeout=CancellationTokenSource.CreateLinkedTokenSource(lifetime.Token);
            timeout.CancelAfter(TimeSpan.FromSeconds(12));
            var summary=await Post<CognitiveSummary>(client,"create",request,timeout.Token);
            uncertainCreate=null;SelectAddress(summary.Info.Address);title.Clear();objective.Clear();await PollAsync();
        }
        finally{creating=false;create.Enabled=true;}
    }
    async Task SendAsync()
    {
        if(sending||selected==null||string.IsNullOrWhiteSpace(instruction.Text))return;
        string a=selected,text=instruction.Text.Trim();
        var request=uncertain!=null&&uncertain.Address==a&&uncertain.Text==text?uncertain:new CognitiveInstruction(a,Guid.NewGuid(),text);
        uncertain=request;sending=true;send.Enabled=false;
        try
        {
            using var client=Client();using var timeout=CancellationTokenSource.CreateLinkedTokenSource(lifetime.Token);
            timeout.CancelAfter(TimeSpan.FromSeconds(15));
            await Post<CognitiveEvent>(client,"instruction",request,timeout.Token);
            uncertain=null;if(selected==a&&instruction.Text.Trim()==text)instruction.Clear();await PollAsync();
        }
        finally{sending=false;send.Enabled=true;}
    }
}
