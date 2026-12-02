using System.Buffers.Binary;
using Wds.Roots.Api.Lotus;

internal static class TelephoneChecks
{
    static void Check(bool value,string label){if(!value)throw new Exception(label);}
    static void Throws<T>(Action action) where T:Exception
    {try{action();}catch(T){return;}throw new Exception("Expected "+typeof(T).Name);}
    public static void Run()
    {
        var path=Path.Combine(Path.GetTempPath(),"roots-telephone-"+Guid.NewGuid().ToString("N"));
        try
        {
            var store=new TelephoneLotusStore(path);var x=store.Create("Test participant","Ask a simple question.");
            Check(x.Actor==TelephoneLotus.FixedActor&&x.Stage==TelephoneStage.Draft,"Fixed actor draft.");
            var a=store.Start(x.Id);Throws<InvalidOperationException>(()=>store.Start(x.Id));
            var need=store.AddNeed(x.Id,a.Attempt,"public opening hours").Needs.Single();
            store.ResolveNeed(x.Id,need.Id,[new("local","id","digest","Example")],"Delivered");
            store.Stop(x.Id);Throws<OperationCanceledException>(()=>store.Checkpoint(x.Id,a.Attempt,TelephoneStage.Completed));
            var b=store.Start(x.Id);Check(a.Attempt!=b.Attempt&&b.Needs.Length==1,"Resume retains needs and fences old attempt.");
            store.Checkpoint(x.Id,b.Attempt,TelephoneStage.Completed,"Answer received.","Confirmed",true);
            Check(new TelephoneLotusStore(path).Read(x.Id).Stage==TelephoneStage.Completed,"Durable checkpoint.");
            Throws<InvalidOperationException>(()=>store.Start(x.Id));
        }
        finally{Directory.Delete(path,true);}
        string speech="a|b\\c\nline";
        var d=TelephoneTurn.Parse(string.Join("\n",TelephoneTurn.Record("SAY",speech),TelephoneTurn.Record("NOTE","summary"),TelephoneTurn.Record("STATE","CONTINUE",""),TelephoneTurn.Record("NEED","topic")));
        Check(d.Say==speech&&d.Needs.SequenceEqual(["topic"]),"AV1 escapes and need.");
        Throws<FormatException>(()=>TelephoneTurn.Parse("SAY|goodbye\nNOTE|x\nSTATE|DONE|"));
        Throws<FormatException>(()=>TelephoneTurn.Parse("SAY|goodbye\nNOTE|x\nSTATE|DONE|confirmed\nNEED|topic"));
        Check(TelephoneTurn.Consent("Yes.")&&!TelephoneTurn.Consent("Not sure"),"Explicit assent.");
        byte[] voice=new byte[320],silence=new byte[320];
        for(int i=0;i<voice.Length;i+=2)BinaryPrimitives.WriteInt16LittleEndian(voice.AsSpan(i,2),2000);
        var gate=new TelephoneTurnGate();
        for(int i=0;i<10;i++)Check(gate.Push(voice)==null,"No response during speech.");
        for(int i=0;i<49;i++)Check(gate.Push(silence)==null,"Wait a full quiet second.");
        Check(gate.Push(silence)!=null,"One completed speech turn.");
        for(int i=0;i<1250;i++)Check(gate.Push(voice)==null,"Continuous speech not a turn.");
        Throws<IOException>(()=>gate.Push(voice));
        Console.WriteLine("Telephone Lotus persistence, attempt fencing, AV1 and turn gate checks passed.");
    }
}
