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
            var mobile=new CognitiveCreate(Guid.NewGuid(),"Phone-owned","Remote objective",worker);
            var created=recovered.Create(mobile,stranger);
            Check(created.Info.Owner==stranger&&created.Info.Primary==owner,"Creator distinct from primary.");
            Check(recovered.Open(new(created.Info.Address),stranger).Events[0].Actor==stranger,"Authenticated mobile creator.");
            Check(recovered.Catalog(stranger,0).Items.Single().Address==created.Info.Address,"Catalog is participant scoped.");
            Reject(()=>recovered.Create(mobile,worker));
            Reject(()=>recovered.Open(new(created.Info.Address),new string('d',64)));
            var mobileAgain=new CognitiveLotusStore(dir,owner);
            Check(mobileAgain.Open(new(created.Info.Address),stranger).Summary.Info.Owner==stranger,"Creator survives restart.");
            string participant=new('d',64),joiner=new('e',64),extra=new('f',64);
            var group=mobileAgain.Create(new CognitiveCreate(Guid.NewGuid(),"Group","Shared goal",worker,[participant]),stranger);
            string ga=group.Info.Address;
            Check(group.Info.Members.Length==4&&group.Info.Contains(participant),"Additional participant membership.");
            Check(mobileAgain.Catalog(participant,0).Items.Single().Address==ga,"Participant catalog.");
            var input=new CognitiveInstruction(ga,Guid.NewGuid(),"Phone/participant input");
            Check(mobileAgain.Instruct(input,participant).Actor==participant,"Participant instructions.");
            var join=new CognitiveJoin(ga,Guid.NewGuid(),[extra]);
            var receipt=mobileAgain.Join(join,joiner);
            Check(receipt.Status=="Pending"&&mobileAgain.Join(join,joiner)==receipt,"Idempotent private join.");
            Reject(()=>mobileAgain.Open(new(ga),joiner));
            Reject(()=>mobileAgain.Instruct(new(ga,Guid.NewGuid(),"before approval"),joiner));
            Check(mobileAgain.Open(new(ga),participant).JoinRequests==null,"Join details restricted to managers.");
            Check(mobileAgain.Open(new(ga),stranger).JoinRequests!.Single().Actor==joiner,"Creator may manage joins.");
            Reject(()=>mobileAgain.Decide(new(ga,join.RequestId,true),participant,_=>true));
            Reject(()=>mobileAgain.Decide(new(ga,join.RequestId,true),stranger,p=>p!=extra));
            var approval=mobileAgain.Decide(new(ga,join.RequestId,true),stranger,_=>true);
            Check(approval.Status=="Approved"&&mobileAgain.Join(join,joiner).Status=="Approved","Leader-authorized membership.");
            Check(mobileAgain.Open(new(ga),extra).Summary.Info.Contains(joiner),"Additional approved Axon can read.");
            Check(mobileAgain.Instruct(new(ga,Guid.NewGuid(),"New joined node input"),extra).Actor==extra,"Joined Axon can instruct.");
            var loaded=new CognitiveLotusStore(dir,owner);
            Check(loaded.Open(new(ga),joiner).Summary.Info.Contains(extra),"Membership survives host restart.");
            var denied=new CognitiveJoin(ga,Guid.NewGuid(),[]);
            string rejected=new('1',64);
            loaded.Join(denied,rejected);loaded.Decide(new(ga,denied.RequestId,false),owner,_=>true);
            Reject(()=>loaded.Open(new(ga),rejected));
            Check(loaded.Join(denied,rejected).Status=="Declined","Rejected joins remain unauthorized.");
            var deferred=loaded.Create(new CognitiveCreate(Guid.NewGuid(),"Deferred","Wait for explicit authorization"),joiner);
            Check(loaded.StartNext(_=>false)==null,"Blocked work never starts.");
            var again=new CognitiveLotusStore(dir,owner);
            Check(again.Open(new(deferred.Info.Address),joiner).Summary.Pending==1,"Never-started objective survives restart.");
            var eligible=again.StartNext(info=>info.Address==deferred.Info.Address);
            Check(eligible?.Instruction.Actor==joiner,"Explicitly eligible work starts once setup is ready.");
            var task=again.Create(new CognitiveCreate(Guid.NewGuid(),"Context test","Choose five words"));
            string ca=task.Info.Address;
            var ct1=again.StartNext(i=>i.Address==ca)!;
            again.Record(ct1,"Failed",owner,"Transient engine failed.");
            var input2=again.Instruct(new(ca,Guid.NewGuid(),"All words must be about the ocean."),owner);
            var ct2=again.StartNext(i=>i.Address==ca)!;
            again.Record(ct2,"Output",owner,"ocean tide wave coral shell");
            var input3=again.Instruct(new(ca,Guid.NewGuid(),"Make them all uppercase."),owner);
            var ct3=again.StartNext(i=>i.Address==ca)!;
            var context=new CognitiveContext(ct3);
            var full=context.Build();
            Check(full.Contains("Choose five words")&&full.Contains("Begin working on the objective.")&&
                full.Contains(input2.Text)&&full.Contains("ocean tide wave coral shell")&&full.Contains(input3.Text),"Complete prior instructions and output context.");
            var folded=context.Build(context.FoldOrder().ToHashSet());
            Check(folded.Contains(input2.Text)&&folded.Contains(input3.Text)&&!folded.Contains("ocean tide wave coral shell"),"Only outputs may be folded.");
            Check(context.Build().Contains("ocean tide wave coral shell"),"Folded outputs remain recallable from journal.");
            again.Record(ct3,"Deferred",owner,"Temporary reservation race.");
            Check(again.Open(new(ca),owner).Summary.Status=="Queued","Deferred task is queued, not running or terminal.");
            var restarted=new CognitiveLotusStore(dir,owner);
            var resumed=restarted.StartNext(i=>i.Address==ca)!;
            Check(resumed.Instruction.RequestId==input3.RequestId,"Deferred instruction resumes after restart.");
            restarted.Record(resumed,"Output",owner,"OCEAN TIDE WAVE CORAL SHELL");
            Console.WriteLine("Cognitive Lotus membership, durable context, recall and deferred execution passed.");
        }
        finally{Directory.Delete(dir,true);}
    }
}
