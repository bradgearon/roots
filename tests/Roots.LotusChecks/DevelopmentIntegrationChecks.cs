// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Xml.Linq;
using Wds.Roots.Api.Lotus;
using Wds.Roots.Host;

internal static class DevelopmentIntegrationChecks
{
    static void Check(bool valid,string message)
    {if(!valid)throw new Exception("Development integration: "+message);}
    static void Reject<T>(Action action) where T:Exception
    {try{action();}catch(T){return;}throw new Exception("Expected "+typeof(T).Name);}
    static async Task RejectAsync<T>(Func<Task> action) where T:Exception
    {try{await action();}catch(T){return;}throw new Exception("Expected "+typeof(T).Name);}

    internal static async Task RunAsync()
    {
        string root=Path.Combine(Path.GetTempPath(),"roots-dev-integration-"+Guid.NewGuid().ToString("N"));
        string source=Path.Combine(root,"repo"),run=Path.Combine(root,"run"),tools=Path.Combine(root,"tools");
        Directory.CreateDirectory(Path.Combine(source,"src"));Directory.CreateDirectory(tools);
        File.WriteAllText(Path.Combine(source,"src","A.cs"),"public class A {}");
        var ct=CancellationToken.None;
        try{
            var diagnostic=new DevelopmentDiagnostics(root,Guid.NewGuid());
            diagnostic.Write("startup","native server credential "+new string('a',64));
            diagnostic.Error("startup",new IOException("fixture failure"));
            Check(diagnostic.Read().Contains("fixture failure")&&!diagnostic.Read().Contains(new string('a',64)),
                "local diagnostics retain failures and redact native bearer-shaped values");
            Check(!Directory.Exists(Path.Combine(root,"Development")),"diagnostics do not create a workspace");
            string a=new('a',64),b=new('b',64);
            var grants=new[]{
                new DevelopmentOperationGrant(DevelopmentOperations.Architecture,a,["src/A.cs"]),
                new DevelopmentOperationGrant(DevelopmentOperations.Experience,b,["src/A.cs"])};
            var grant=new DevelopmentWorkspaceGrant(Guid.NewGuid(),"Fixture",source,["src"],OperationGrants:grants,
                ParallelDesigns:true,RetainUnderstandingCache:true);
            grant.Validate();DevelopmentWorkspace.ValidateSourceGrant(source,grant.Scope);
            Reject<ArgumentException>(()=>(grant with{Peer=a}).Validate());
            Reject<ArgumentException>(()=>DevelopmentWorkspace.ValidateSourceGrant(source,["../outside"]));
            var request=grant.Request(Guid.NewGuid(),"Reusable architecture and experience");
            Check(request.ParallelDesigns&&request.RetainUnderstandingCache&&request.OperationGrants!.Length==2,
                "workspace grant preserves approved scheduling and cache policy");
            var ws=new DevelopmentWorkspace(source,run,request.Scope,ct);
            using var docs=new DevelopmentDocumentation([]);
            var runner=new DevelopmentRunner(request,ws,docs,Path.Combine(run,"result.json"));
            var responses=new Queue<string>([
                """{"action":"read","path":"src/A.cs","start":1,"count":1}""",
                """{"action":"finish","summary":"Read the class."}"""]);
            await runner.ExecuteAsync(DevelopmentOperations.Understand,(p,l,t)=>
                Task.FromResult((responses.Dequeue(),new PoeticMetrics(0,5,2,1,1))),ct);
            runner.SetPlan([DevelopmentOperations.Architecture,DevelopmentOperations.Experience,DevelopmentOperations.Implement]);
            DevelopmentRemoteOperation Job(DevelopmentOperationGrant g){
                var job=Guid.NewGuid();
                return new(g.Operation,g.Peer,job,new CognitiveLotusAddress(g.Peer,job).ToString(),
                    new string('c',64),ws.Inventory(),"Requested");
            }
            var arch=Job(grants[0]);var experience=Job(grants[1]);
            runner.SaveRemoteOperation(arch);runner.SaveRemoteOperation(experience);
            runner.SaveRemoteOperation(experience with{Status="Returned",Summary="Use a consistent UI."});
            Reject<InvalidOperationException>(()=>runner.CompleteRemoteOperation(
                runner.RemoteOperation(experience.Operation)!,"Use a consistent UI."));
            runner.SaveRemoteOperation(arch with{Status="Returned",Summary="Reuse a contract."});
            runner.CompleteRemoteOperation(runner.RemoteOperation(arch.Operation)!,"Reuse a contract.");
            runner.CompleteRemoteOperation(runner.RemoteOperation(experience.Operation)!,"Use a consistent UI.");
            Check(runner.Remaining.SequenceEqual(new[]{DevelopmentOperations.Implement}),"parallel results merged in canonical order");

            // Resident programming must not mistake a plan for a file write;
            // replan is read-only and its result must reach the next edit.
            string empty=Path.Combine(root,"empty"),agentRun=Path.Combine(root,"agent");
            Directory.CreateDirectory(empty);
            var agentRequest=new DevelopmentRequest(Guid.NewGuid(),empty,"Create a program.",true,["."]);
            var agentWorkspace=new DevelopmentWorkspace(empty,agentRun,agentRequest.Scope,ct);
            using var agentDocs=new DevelopmentDocumentation([]);
            var agent=new DevelopmentRunner(agentRequest,agentWorkspace,agentDocs,Path.Combine(agentRun,"result.json")){ResidentProgramming=true};
            Task<(string,PoeticMetrics)> Reply(string value)=>Task.FromResult((value,new PoeticMetrics(0,5,2,1,1)));
            await agent.ExecuteAsync(DevelopmentOperations.Understand,(p,l,t)=>Reply("Summary of requirements: New program.\n\n@@END"),ct);
            agent.SetPlan([DevelopmentOperations.Architecture,DevelopmentOperations.Implement]);
            int planningTurns=0;
            await agent.ExecuteAsync(DevelopmentOperations.Architecture,(p,l,t)=>{
                planningTurns++;return Reply("File plan:\n1. Create main.cs.\n\n@@END");
            },ct);
            Check(planningTurns==1&&agent.Result().Outcomes[DevelopmentOperations.Architecture].Contains("Create main.cs."),"ordinary plan advances on first reply");
            int turn=0;
            await agent.ExecuteAsync(DevelopmentOperations.Implement,(p,l,t)=>{
                turn++;
                if(turn==1)return Reply("@@FINISH\nOnly a plan.\n@@END");
                if(turn==2)return Reply("@@REPLAN Use a clearer filename.\n@@END");
                if(turn==3){
                    Check(p.Contains("PHASE REPLANNING"),"same generator receives replan template");
                    return Reply("Revised file plan: Create Program.cs with an entry point.\n@@END");
                }
                if(turn==4){
                    Check(p.Contains("Create Program.cs with an entry point."),"revised plan retained in next request");
                    return Reply("@@CREATE Program.cs\nSystem.Console.WriteLine(\"line\\n2\");\n@@END");
                }
                Check(File.Exists(Path.Combine(agentRun,"workspace","Program.cs")),"file written before final generation");
                Check(!File.Exists(Path.Combine(empty,"Program.cs")),"original remains untouched");
                if(turn==5||turn==6)return Reply("@@READ 1 60 Program.cs\n@@END");
                Check(p.Contains("Duplicate unchanged query rejected"),"unchanged read suppressed");
                return Reply("@@FINISH\nCreated entry point.\n@@END");
            },ct);
            agent.Finish("Completed",agent.CompletionDetail);
            Check(turn==7&&agent.Result().Changes.Length==1&&agent.Result().Events.Any(e=>e.Kind=="RevisedPlan")&&
                agent.Result().Events.Any(e=>e.Kind=="ToolSkipped")&&
                File.ReadAllText(Path.Combine(agentRun,"workspace","Program.cs"))=="System.Console.WriteLine(\"line\\n2\");\n",
                "premature finish rejected, replanning retained, live staged file produced");
            // The same transaction used by automatic desktop publication.
            string receiptPath=Path.Combine(agentRun,"apply.json");
            var publishPreview=DevelopmentApplyTransaction.Preview(agentRequest,agent.Result(),agentWorkspace,receiptPath);
            Check(publishPreview.CanApply,"completed local turn eligible for publication");
            var published=DevelopmentApplyTransaction.Apply(new(agentRequest.Run,publishPreview.Revision),
                agentRequest,agent.Result(),agentWorkspace,receiptPath,ct);
            Check(published.Status=="Committed"&&File.ReadAllText(Path.Combine(empty,"Program.cs"))==
                File.ReadAllText(Path.Combine(agentRun,"workspace","Program.cs")),"completed turn publishes to actual project");
            string followRun=Path.Combine(root,"follow");
            var followRequest=new DevelopmentRequest(Guid.NewGuid(),empty,"Change the Program.cs greeting.",true,["."],
                ContinuationContext:"Previous request: Create a program.\nPrevious outcome: Created entry point.");
            followRequest.Validate();
            Reject<ArgumentException>(()=>(followRequest with{ContinuationContext=new string('x',3201)}).Validate());
            var followWorkspace=new DevelopmentWorkspace(empty,followRun,followRequest.Scope,ct);
            Check(followWorkspace.Count==1,"follow-up snapshots published project, not a blank workspace");
            using var followDocs=new DevelopmentDocumentation([]);
            var follow=new DevelopmentRunner(followRequest,followWorkspace,followDocs,Path.Combine(followRun,"result.json")){ResidentProgramming=true};
            int followTurns=0;
            await follow.ExecuteAsync(DevelopmentOperations.Understand,(p,l,t)=>{
                if(++followTurns==1){
                    Check(p.Contains("Previous outcome: Created entry point.")&&p.Contains("Change the Program.cs greeting.")&&
                        p.Contains("Existing project source excerpts")&&p.Contains("System.Console.WriteLine(\"line\\n2\");"),
                        "follow-up includes previous conversation and verified source text");
                    return Reply("@@READ 1 60 Program.cs\n@@END");
                }
                return Reply("Change the greeting without replacing unrelated functionality.");
            },ct);
            Check(follow.Understood&&followTurns==2,"follow-up understands the existing source");
            Check(DevelopmentTextActionCodec.ParseSynthesis("File plan:\n1. Add a.cpp\n@@END").Action=="finish","read-only synthesis can omit opening marker");
            Reject<InvalidDataException>(()=>DevelopmentTextActionCodec.Parse("File plan:\n1. Add a.cpp\n@@END"));
            Reject<InvalidDataException>(()=>DevelopmentTextActionCodec.ParseSynthesis("@@CREATE bad.cs\npartial"));
            Reject<InvalidDataException>(()=>DevelopmentTextActionCodec.Parse("@@CREATE bad.cs\npartial"));
            Reject<InvalidDataException>(()=>DevelopmentTextActionCodec.Parse("@@CREATE bad.cs\na\n@@END\n@@CREATE b.cs\nb\n@@END"));
            var raw=DevelopmentTextActionCodec.Parse("@@REPLACE Program.cs\n@@REV "+new string('a',64)+"\n@@OLD\nold\n@@NEW\nnew\n@@END");
            Check(raw.OldText=="old"&&raw.NewText=="new","raw exact edit delimiters");
            string engine=Path.Combine(tools,"llama-server.exe"),model=Path.Combine(tools,"model.gguf");
            File.WriteAllText(engine,"engine fixture");File.WriteAllText(model,"model fixture");
            var settings=new PoeticProvider(engine,model,0,0,false);
            string deployment=await DevelopmentNativeCache.FingerprintAsync(settings,"fixture",false,ct);
            string state=Path.Combine(root,"state.bin"),meta=Path.Combine(root,"cache.json");
            using(var writer=new BinaryWriter(File.Create(state))){
                writer.Write(0x67677371u);writer.Write(4u);writer.Write(6u);writer.Write(-1);
                writer.Write(1u);writer.Write(2u);writer.Write(23);writer.Write(42);writer.Write(0u);
                writer.Write(new byte[64]);
            }
            var index=await PoeticCache.IndexAsync(state,request.Run,1,2,PoeticCache.EmptyDigest,ct);
            DevelopmentNativeCache.Commit(meta,deployment,index.Manifest);
            var cache=await DevelopmentNativeCache.ReadAsync(meta,state,request.Run,deployment,ct);
            Check(cache.Tokens.SequenceEqual(new[]{23,42}),"retained cache token identity");
            File.WriteAllText(model,"different model fixture");
            string changed=await DevelopmentNativeCache.FingerprintAsync(settings,"fixture",false,ct);
            Check(changed!=deployment,"fingerprint detects changed model bytes");
            await RejectAsync<InvalidDataException>(async()=>{await DevelopmentNativeCache.ReadAsync(meta,state,request.Run,changed,ct);});
            using(var file=new FileStream(state,FileMode.Open,FileAccess.Write)){file.Seek(-1,SeekOrigin.End);file.WriteByte(1);}
            await RejectAsync<InvalidDataException>(async()=>{await DevelopmentNativeCache.ReadAsync(meta,state,request.Run,deployment,ct);});

            var command=new DevelopmentWindowsCommand("dotnet/dotnet.exe",["build","src/Fixture.csproj"]);
            command.Validate();
            Reject<ArgumentException>(()=>(command with{Executable="../outside.exe"}).Validate());
            var xml=XElement.Parse(DevelopmentWindowsValidator.Configuration(
                source,tools,run,Path.Combine(root,"output"),4096));
            Check(xml.Element("Networking")?.Value=="Disable"&&xml.Element("ClipboardRedirection")?.Value=="Disable"&&
                xml.Element("VGpu")?.Value=="Disable","Windows Sandbox isolation flags");
            var mounts=xml.Element("MappedFolders")!.Elements("MappedFolder").ToArray();
            Check(mounts.Length==4&&mounts.Count(x=>x.Element("ReadOnly")?.Value=="false")==1&&
                mounts.Single(x=>x.Element("ReadOnly")?.Value=="false").Element("SandboxFolder")?.Value==@"C:\roots-output",
                "only disposable output is writable");
            Check(DevelopmentWindowsValidator.GuestScript.Contains("roots-control")&&
                DevelopmentWindowsValidator.GuestScript.Contains("roots-work"),"guest uses fixed command data and private work copy");
        }finally{Directory.Delete(root,true);}
    }
}
