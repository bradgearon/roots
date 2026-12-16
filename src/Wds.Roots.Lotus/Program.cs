// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Diagnostics;
using System.Security.Principal;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Lotus;

internal static class Program
{
    [STAThread]
    static void Main(string[] args)
    {
        ApplicationConfiguration.Initialize();
        if(args.Contains("--tray",StringComparer.Ordinal)){
            using var instance=new Mutex(true,@"Local\Roots.Desktop.Tray",out bool first);
            if(!first)return;
            using var tray=new RootsTrayContext(args.Where(x=>x!="--tray").ToArray());
            Application.Run(tray);return;
        }
        if(args.Contains("--development",StringComparer.Ordinal)){Application.Run(new DevelopmentLotusWindow());return;}
        if(args.Contains("--poetic",StringComparer.Ordinal)){Application.Run(new PoeticLotusWindow());return;}
        string phone=Environment.GetEnvironmentVariable("ROOTS_TELEPHONE_PHONE")??"";
        for(int i=0;i+1<args.Length;i++)if(args[i]=="--phone")phone=args[i+1];
        if(args.Contains("--telephone",StringComparer.Ordinal)||args.Contains("--phone",StringComparer.Ordinal))
            Application.Run(new LotusWindow(phone));
        else Application.Run(new CognitiveLotusWindow());
    }
}

internal sealed class LotusWindow : Form
{
    readonly TelephoneLotusStore store=new();
    readonly ListBox entries=new(){Dock=DockStyle.Fill,IntegralHeight=false};
    readonly TextBox who=new(){Dock=DockStyle.Fill,MaxLength=160};
    readonly TextBox notes=new(){Dock=DockStyle.Fill,Multiline=true,ScrollBars=ScrollBars.Vertical,MaxLength=6000};
    readonly TextBox phone=new(){Width=145,MaxLength=20};
    readonly CheckBox handoff=new(){AutoSize=true,Text="Release Windows HFP on conflict"};
    readonly Label status=new(){AutoSize=true,MaximumSize=new Size(680,0)};
    readonly TextBox detail=new(){Dock=DockStyle.Fill,Multiline=true,ReadOnly=true,ScrollBars=ScrollBars.Vertical};
    readonly ComboBox needs=new(){Dock=DockStyle.Fill,DropDownStyle=ComboBoxStyle.DropDownList};
    readonly TextBox peers=new(){Dock=DockStyle.Fill,PlaceholderText="Optional: up to three private Axon pins, comma separated"};
    readonly Button start=new(){Text="Start manual call",AutoSize=true};
    readonly Button stop=new(){Text="Stop attempt",AutoSize=true};
    readonly Button cancel=new(){Text="Cancel Lotus",AutoSize=true};
    readonly Button lookup=new(){Text="Resolve selected need",AutoSize=true};
    readonly System.Windows.Forms.Timer timer=new(){Interval=850};
    string? selected;
    bool refreshing,busy;
    Process? launched;
    sealed record Entry(string Id,string Label){public override string ToString()=>Label;}
    sealed record NeedEntry(string Id,string Label){public override string ToString()=>Label;}

    public LotusWindow(string address)
    {
        Text="Roots · Lotuses";
        MinimumSize=new Size(860,650);Size=new Size(1060,800);StartPosition=FormStartPosition.CenterScreen;
        phone.Text=address;Font=new Font("Segoe UI",10);
        var split=new SplitContainer{Dock=DockStyle.Fill,Size=new Size(1000,720),SplitterDistance=270,FixedPanel=FixedPanel.Panel1};
        Controls.Add(split);
        var left=new TableLayoutPanel{Dock=DockStyle.Fill,ColumnCount=1,RowCount=2,Padding=new Padding(12)};
        left.RowStyles.Add(new RowStyle(SizeType.AutoSize));left.RowStyles.Add(new RowStyle(SizeType.Percent,100));
        left.Controls.Add(new Label{Text="Telephone Lotuses",AutoSize=true,Font=new Font(Font,FontStyle.Bold)},0,0);
        left.Controls.Add(entries,0,1);split.Panel1.Controls.Add(left);
        var right=new TableLayoutPanel{Dock=DockStyle.Fill,ColumnCount=1,RowCount=0,Padding=new Padding(18),AutoScroll=true};
        split.Panel2.Controls.Add(right);
        void Add(Control control,SizeType kind=SizeType.AutoSize,float size=0)
        {
            int row=right.RowCount++;right.RowStyles.Add(new RowStyle(kind,size));right.Controls.Add(control,0,row);
        }
        Label Label(string text)=>new(){Text=text,AutoSize=true,MaximumSize=new Size(680,0)};
        Add(new Label{Text="Create a Lotus",AutoSize=true,Font=new Font(Font.FontFamily,16,FontStyle.Bold)});
        var poetic=new Button{Text="Poetic Lotus — two devices",AutoSize=true};Add(poetic);
        poetic.Click+=(_,_)=>{using var window=new PoeticLotusWindow();window.ShowDialog(this);};
        Add(Label("Who to call"));Add(who);Add(Label("Notes / objective"));Add(notes,SizeType.Absolute,110);
        var create=new Button{Text="Create Telephone Lotus",AutoSize=true};Add(create);
        create.Click+=(_,_)=>Guard(()=>{var x=store.Create(who.Text,notes.Text);selected=x.Id;who.Clear();notes.Clear();RefreshState();});
        Add(Label("Connection settings (paired phone Bluetooth address)"));
        var settings=new FlowLayoutPanel{Dock=DockStyle.Fill,AutoSize=true,WrapContents=true};
        settings.Controls.Add(phone);settings.Controls.Add(handoff);Add(settings);
        var actions=new FlowLayoutPanel{Dock=DockStyle.Fill,AutoSize=true};actions.Controls.AddRange([start,stop,cancel]);Add(actions);
        Add(Label("Actor: Astral Stream · manual dialing · one consenting test participant"));
        Add(status);
        Add(detail,SizeType.Percent,100);
        Add(Label("Knowledge needs — local Tree or explicitly approved private Mesh peers"));
        Add(needs);Add(peers);Add(lookup);
        Add(Label("Start prepares HFP. Wait for readiness in the worker console, manually dial, then let Astral speak. End the call on your phone. Stop interrupts the agent; it does not dial or hang up."));
        entries.SelectedIndexChanged+=(_,_)=>{if(!refreshing){selected=(entries.SelectedItem as Entry)?.Id;Guard(RefreshState);}};
        start.Click+=(_,_)=>Guard(StartSelected);
        stop.Click+=(_,_)=>Guard(()=>{store.Stop(RequireSelected());RefreshState();});
        cancel.Click+=(_,_)=>Guard(()=>{if(MessageBox.Show(this,"Cancel this Lotus? Its notes and checkpoint will remain.","Cancel Lotus",MessageBoxButtons.YesNo)==DialogResult.Yes){store.Cancel(RequireSelected());RefreshState();}});
        lookup.Click+=async(_,_)=>await ResolveSelectedAsync();
        timer.Tick+=(_,_)=>{try{RefreshState();}catch(Exception e){status.Text="Refresh: "+e.Message;}};
        FormClosed+=(_,_)=>{timer.Dispose();launched?.Dispose();};
        Guard(RefreshState);timer.Start();
    }
    string RequireSelected()=>selected??throw new InvalidOperationException("Select a Lotus first.");
    void Guard(Action action){try{action();}catch(Exception e){MessageBox.Show(this,e.Message,"Roots · Lotuses",MessageBoxButtons.OK,MessageBoxIcon.Warning);}}
    void RefreshState()
    {
        if(launched!=null&&launched.HasExited){launched.Dispose();launched=null;}
        var list=store.List();
        var rows=list.Select(x=>new Entry(x.Id,x.Who+" — "+x.Stage)).ToArray();
        refreshing=true;
        try
        {
            if(!entries.Items.Cast<Entry>().SequenceEqual(rows))
            {
                entries.BeginUpdate();try{entries.Items.Clear();entries.Items.AddRange(rows);}finally{entries.EndUpdate();}
            }
            if(selected==null||!list.Any(x=>x.Id==selected))selected=list.FirstOrDefault()?.Id;
            int index=Array.FindIndex(rows,x=>x.Id==selected);if(entries.SelectedIndex!=index)entries.SelectedIndex=index;
            var x=list.FirstOrDefault(x=>x.Id==selected);
            start.Enabled=x!=null&&!x.Active&&x.Stage is not (TelephoneStage.Completed or TelephoneStage.Canceled)&&!list.Any(y=>y.Active)&&launched==null;
            stop.Enabled=x?.Active==true;cancel.Enabled=x!=null&&x.Stage is not (TelephoneStage.Completed or TelephoneStage.Canceled);
            status.Text=x==null?"No Lotus selected.":$"{x.Stage}  ·  revision {x.Revision}  ·  {x.Turns} turns";
            var display=x==null?"":$"Who: {x.Who}\r\nObjective: {x.Notes}\r\n\r\nSummary: {x.Summary}\r\n\r\nStatus: {x.Reason}\r\n\r\n"+
                string.Join("\r\n",x.Needs.Select(n=>$"{n.Status}: {n.Topic}\r\n"+string.Join("\r\n",n.Evidence.Select(e=>$"  [{e.Peer}] {e.Text}"))));
            if(detail.Text!=display)detail.Text=display;
            var current=(needs.SelectedItem as NeedEntry)?.Id;
            var needRows=x?.Needs.Select(n=>new NeedEntry(n.Id,n.Status+": "+n.Topic)).ToArray()??[];
            if(!needs.Items.Cast<NeedEntry>().SequenceEqual(needRows))
            {
                needs.Items.Clear();needs.Items.AddRange(needRows);
                int ni=Array.FindIndex(needRows,n=>n.Id==current);needs.SelectedIndex=ni>=0?ni:needRows.Length>0?0:-1;
            }
            lookup.Enabled=!busy&&needRows.Length>0;
        }
        finally{refreshing=false;}
    }
    void StartSelected()
    {
        var id=RequireSelected();
        string mac=phone.Text.Replace(":","").Replace("-","").Trim();
        if(mac.Length!=12||!mac.All(Uri.IsHexDigit))throw new ArgumentException("Enter the paired phone's 12-digit Bluetooth address.");
        if(store.List().Any(x=>x.Active)||launched!=null)throw new InvalidOperationException("Stop the active attempt first.");
        if(MessageBox.Show(this,"Prepare one manual call with Astral Stream? The worker will process call audio after disclosing it is AI and asking for permission. Use a consenting test participant.","Start Telephone Lotus",MessageBoxButtons.YesNo)!=DialogResult.Yes)return;
        string root=Directory.GetCurrentDirectory();
        string? worker=new[]{"Release","x64/Release"}.Select(x=>Path.Combine(root,"src","Wds.Roots.Speech","bin",x,"net9.0-windows","Wds.Roots.Speech.exe")).FirstOrDefault(File.Exists);
        if(worker==null)throw new FileNotFoundException("Build the speech worker first with build-speech.cmd.");
        using var identity=WindowsIdentity.GetCurrent();
        bool admin=new WindowsPrincipal(identity).IsInRole(WindowsBuiltInRole.Administrator);
        var psi=new ProcessStartInfo(worker){WorkingDirectory=root,UseShellExecute=true};
        if(!admin)psi.Verb="runas";
        foreach(var arg in new[]{"--telephone-lotus",id,"--phone",mac})psi.ArgumentList.Add(arg);
        if(handoff.Checked)psi.ArgumentList.Add("--release-windows-hfp");
        launched=Process.Start(psi)??throw new InvalidOperationException("Worker did not start.");
        RefreshState();
    }
    async Task ResolveSelectedAsync()
    {
        if(busy)return;
        try
        {
            string id=RequireSelected();string needId=(needs.SelectedItem as NeedEntry)?.Id??throw new InvalidOperationException("Select a need.");
            var n=store.Read(id).Needs.Single(x=>x.Id==needId);
            string[] pins=peers.Text.Split(',',StringSplitOptions.TrimEntries|StringSplitOptions.RemoveEmptyEntries).Distinct().ToArray();
            if(pins.Length>3)throw new ArgumentException("Select at most three private Axon pins.");
            if(pins.Length>0&&MessageBox.Show(this,$"Send this topic to the selected bound private peers?\r\n\r\n{n.Topic}\r\n\r\n{string.Join(", ",pins)}","Approve Mesh knowledge need",MessageBoxButtons.YesNo)!=DialogResult.Yes)return;
            busy=true;lookup.Enabled=false;
            var result=await TelephoneKnowledgeClient.LookupAsync(n.Topic,pins,CancellationToken.None);
            store.ResolveNeed(id,n.Id,result,result.Length>0?"Delivered":"Unavailable");
        }
        catch(Exception e){MessageBox.Show(this,e.Message,"Knowledge lookup",MessageBoxButtons.OK,MessageBoxIcon.Warning);}
        finally{busy=false;if(!IsDisposed)Guard(RefreshState);}
    }
}
