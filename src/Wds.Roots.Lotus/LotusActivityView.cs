using System.Runtime.InteropServices;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Lotus;

// Retained RichEdit document: append only changed data and never move the
// reader's viewport or selection unless they are already following the tail.
internal sealed class LotusActivityView:RichTextBox
{
    const int WmSetRedraw=0x000B,EmGetScrollPos=0x04DD,EmSetScrollPos=0x04DE;
    [StructLayout(LayoutKind.Sequential)]
    struct ScrollInfo{public uint Size,Mask;public int Min,Max;public uint Page;public int Pos,Track;}
    [StructLayout(LayoutKind.Sequential)]
    struct NativePoint{public int X,Y;}
    [DllImport("user32.dll",EntryPoint="SendMessageW")]
    static extern IntPtr SendMessage(IntPtr window,int message,IntPtr wParam,IntPtr lParam);
    [DllImport("user32.dll",EntryPoint="SendMessageW")]
    static extern IntPtr SendMessage(IntPtr window,int message,IntPtr wParam,ref NativePoint point);
    [DllImport("user32.dll")]
    [return:MarshalAs(UnmanagedType.Bool)]
    static extern bool GetScrollInfo(IntPtr window,int bar,ref ScrollInfo info);
    static readonly Color Muted=Color.FromArgb(89,109,126),Ink=Color.FromArgb(29,43,56),
        Green=Color.FromArgb(0,111,115),Amber=Color.FromArgb(150,89,17),Red=Color.FromArgb(167,49,58);
    internal LotusActivityView()
    {
        ReadOnly=true;BorderStyle=BorderStyle.None;DetectUrls=false;WordWrap=true;
        ScrollBars=RichTextBoxScrollBars.Vertical;HideSelection=false;
    }
    bool AtBottom()
    {
        var info=new ScrollInfo{Size=(uint)Marshal.SizeOf<ScrollInfo>(),Mask=0x17};
        return !GetScrollInfo(Handle,1,ref info)||(long)info.Pos+info.Page>=info.Max-3L;
    }
    internal void JumpToEnd(){Select(TextLength,0);ScrollToCaret();}
    void Add(string value,Color color){Select(TextLength,0);SelectionColor=color;AppendText(value);}
    void Batch(Action append,bool follow)
    {
        int start=SelectionStart,length=SelectionLength;
        bool tail=follow&&length==0&&(TextLength==0||AtBottom());
        var point=new NativePoint();
        SendMessage(Handle,EmGetScrollPos,IntPtr.Zero,ref point);
        // Avoid changing hidden RichEdit window visibility through WM_SETREDRAW.
        bool visible=Visible;
        if(visible)SendMessage(Handle,WmSetRedraw,IntPtr.Zero,IntPtr.Zero);
        try{
            append();
            if(tail)JumpToEnd();
            else{Select(start,length);SendMessage(Handle,EmSetScrollPos,IntPtr.Zero,ref point);}
        }finally{
            if(visible){SendMessage(Handle,WmSetRedraw,new IntPtr(1),IntPtr.Zero);Invalidate();}
        }
    }
    internal void AppendBatch(string text,bool follow)
    {
        if(text.Length>0)Batch(()=>Add(text,Ink),follow);
    }
    internal void AppendEvents(IReadOnlyList<DevelopmentEvent> entries,bool follow)
    {
        if(entries.Count==0)return;
        Batch(()=>{
            foreach(var e in entries){
                Color color=e.Kind switch{
                    "FileWritten" or "Completed" or "ModelReady"=>Green,
                    "Replanning" or "RevisedPlan" or "Interrupted" or "InvalidAction"=>Amber,
                    "Failed" or "ToolError" or "ReplanRejected"=>Red,
                    _=>Ink
                };
                Add(e.At.ToLocalTime().ToString("HH:mm:ss")+"  ·  "+e.Operation.Replace('_',' ')+"  /  ",Muted);
                Add(e.Kind+"\r\n",color);
                if(!string.IsNullOrWhiteSpace(e.Detail))Add(e.Detail+"\r\n",Ink);
                Add("\r\n",Ink);
            }
        },follow);
    }
}
