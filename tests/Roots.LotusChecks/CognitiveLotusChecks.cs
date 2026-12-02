// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using Wds.Roots.Api.Lotus;

internal static class CognitiveLotusChecks
{
    static void Check(bool condition,string message){if(!condition)throw new Exception(message);}
    static void Reject(Action action)
    {try{action();}catch(ArgumentException){return;}throw new Exception("Expected rejected Lotus operation.");}
    internal static void Run()
    {
        string dir=Path.Combine(Path.GetTempPath(),"roots-cognitive-check-"+Guid.NewGuid().ToString("N"));
        string owner=new('a',64),worker=new('b',64),stranger=new('c',64);
        try
        {
            var store=new CognitiveLotusStore(dir,owner);
            var request=new CognitiveCreate(Guid.NewGuid(),"General work","A durable objective",worker);
            var first=store.Create(request);string address=first.Info.Address;
            Check(CognitiveLotusAddress.Parse(address).Primary==owner&&CognitiveLotusAddress.Parse(address).Id==request.Id,"Address identity.");
            Reject(()=>CognitiveLotusAddress.Parse(address+"/extra"));
            Reject(()=>store.Open(new(address),stranger));
            Reject(()=>store.Instruct(new(address,Guid.NewGuid(),"unauthorized"),stranger));
            Check(store.Create(request).EventCount==1,"Idempotent creation.");
            var second=new CognitiveInstruction(address,Guid.NewGuid(),"Follow-up");
            var accepted=store.Instruct(second,worker);
            Check(store.Instruct(second,worker)==accepted,"Idempotent instruction.");
            Reject(()=>store.Instruct(second with{Text="Different"},worker));
            var turn=store.StartNext()!;
            Check(turn.Instruction.RequestId==request.Id&&turn.History.Length==0,"Primary instruction order.");
            store.Record(turn,"Output",worker,"First output");
            var next=store.StartNext()!;
            Check(next.Instruction.RequestId==second.RequestId&&next.History.Any(e=>e.Text=="First output"),"Prior worker output in history.");
            var page=store.Open(new(address,0),worker);
            Check(page.Events.Length==2&&page.Events[0].Sequence==1&&page.Events[1].Sequence==2,"Bounded ordered stream.");
            var recovered=new CognitiveLotusStore(dir,owner);
            Check(recovered.List().Single().Status=="Interrupted"&&recovered.StartNext()==null,"Interrupted execution must not replay.");
            var third=new CognitiveInstruction(address,Guid.NewGuid(),"Continue");
            recovered.Instruct(third,owner);
            Check(recovered.StartNext()!.Instruction.RequestId==third.RequestId,"Continue after reopening.");
        }
        finally{Directory.Delete(dir,true);}
    }
}
