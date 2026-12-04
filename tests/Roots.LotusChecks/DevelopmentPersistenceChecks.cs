// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Text.Json;
using Wds.Roots.Api.Lotus;
using Wds.Roots.Host;

internal static class DevelopmentPersistenceChecks
{
    static void Check(bool ok,string message)
    {
        if(!ok)throw new Exception("Development persistence: "+message);
    }
    static void Reject<T>(Action action) where T:Exception
    {
        try{action();}catch(T){return;}
        throw new Exception("Expected "+typeof(T).Name);
    }
    static DevelopmentRunner.Generate Script(params string[] responses)
    {
        var queue=new Queue<string>(responses);
        return (prompt,limit,ct)=>{
            ct.ThrowIfCancellationRequested();
            if(queue.Count==0)throw new OperationCanceledException("Simulated interrupted action.");
            return Task.FromResult((queue.Dequeue(),new PoeticMetrics(0,5,2,1,1)));
        };
    }
    internal static async Task RunAsync()
    {
        string root=Path.Combine(Path.GetTempPath(),"roots-persistence-"+Guid.NewGuid().ToString("N"));
        string source=Path.Combine(root,"repo"),directory=Path.Combine(root,"run");
        Directory.CreateDirectory(Path.Combine(source,"src"));
        string original=Path.Combine(source,"src","A.cs");
        File.WriteAllText(original,"public class A {}");
        var ct=CancellationToken.None;
        try{
            var peer=new string('a',64);
            var grant=new DevelopmentOperationGrant(DevelopmentOperations.Architecture,peer,["src/A.cs"]);
            var request=new DevelopmentRequest(Guid.NewGuid(),source,"Build reusable components",true,["src"],
                OperationGrants:[grant]);
            request.Validate();
            Reject<ArgumentException>(()=>DevelopmentOperationGrant.ValidateAll(
                [grant with{Operation=DevelopmentOperations.Implement}]));
            var workspace=new DevelopmentWorkspace(source,directory,["src"],ct);
            string journal=Path.Combine(directory,"result.json");
            using var docs=new DevelopmentDocumentation([]);
            var runner=new DevelopmentRunner(request,workspace,docs,journal);
            await runner.ExecuteAsync(DevelopmentOperations.Understand,Script(
                """{"action":"read","path":"src/A.cs","start":1,"count":1,"memory":"A is a class"}""",
                """{"action":"finish","summary":"Read A."}"""),ct);
            runner.SetPlan([DevelopmentOperations.Architecture,DevelopmentOperations.Implement]);
            Guid job=Guid.NewGuid();
            var remote=new DevelopmentRemoteOperation(grant.Operation,peer,job,
                new CognitiveLotusAddress(peer,job).ToString(),new string('b',64),
                workspace.Inventory(),"Requested");
            runner.SaveRemoteOperation(remote);
            runner.Finish("Interrupted","Simulated stopped remote wait.");
            var saved=JsonSerializer.Deserialize<DevelopmentResult>(File.ReadAllText(journal),
                new JsonSerializerOptions(JsonSerializerDefaults.Web))!;
            var reopened=DevelopmentWorkspace.Restore(request,directory,saved.Persistence!,ct);
            using var docs2=new DevelopmentDocumentation([],false,saved.Persistence!.DocumentationSearches,saved.Persistence.DocumentationSources);
            var resumed=new DevelopmentRunner(request,reopened,docs2,journal,retained:saved);
            Check(resumed.Understood&&resumed.PlanSelected&&resumed.RemoteOperation(grant.Operation)?.Job==job,"retain plan and remote job");
            var same=resumed.RemoteOperation(grant.Operation)!;
            resumed.CompleteRemoteOperation(same,"Use a reusable interface.");
            Check(resumed.Remaining.SequenceEqual(new[]{DevelopmentOperations.Implement}),"remote outcome advances only selected design");
            try{
                await resumed.ExecuteAsync(DevelopmentOperations.Implement,Script(
                    """{"action":"create","path":"src/B.cs","text":"public interface B {}","memory":"B staged"}"""),ct);
                throw new Exception("Expected interruption.");
            }catch(OperationCanceledException){}
            resumed.Finish("Interrupted","Simulated interruption after staged write.");
            saved=JsonSerializer.Deserialize<DevelopmentResult>(File.ReadAllText(journal),new JsonSerializerOptions(JsonSerializerDefaults.Web))!;
            Check(saved.Persistence!.Cursor is {Operation:DevelopmentOperations.Implement,NextStep:3,InFlight:true},
                "in-flight action counted and cursor retained");
            Check(saved.Changes.Single().Path=="src/B.cs","staged write journaled");
            reopened=DevelopmentWorkspace.Restore(request,directory,saved.Persistence,ct);
            // A write without a matching manifest commit must not be adopted.
            string extra=Path.Combine(reopened.StagedPath,"src","Unexpected.cs");
            File.WriteAllText(extra,"class Unexpected {}");
            Reject<IOException>(()=>DevelopmentWorkspace.Restore(request,directory,saved.Persistence,ct));
            File.Delete(extra);
            using var docs3=new DevelopmentDocumentation([],false,saved.Persistence.DocumentationSearches,saved.Persistence.DocumentationSources);
            var resumedAgain=new DevelopmentRunner(request,reopened,docs3,journal,retained:saved);
            await resumedAgain.ExecuteAsync(DevelopmentOperations.Implement,(prompt,limit,token)=>{
                Check(prompt.Contains("Step 3")&&prompt.Contains("Previous action was interrupted")&&
                    prompt.Contains("B staged")&&prompt.Contains("Use a reusable interface."),"resume uses retained cursor and remote design");
                return Task.FromResult(("""{"action":"finish","summary":"Staged interface B."}""",new PoeticMetrics(0,5,2,1,1)));
            },ct);
            resumedAgain.Finish("Completed",resumedAgain.CompletionDetail);
            var final=resumedAgain.Result();
            Check(final.Persistence!.Attempts==3&&final.Persistence.Cursor==null,"resume retains attempts and clears completed cursor");
            string receipt=Path.Combine(directory,"apply.json");
            var preview=DevelopmentApplyTransaction.Preview(request,final,reopened,receipt);
            Check(preview.CanApply&&!preview.ValidationPassed&&preview.Changes.Length==1,"unverified apply must be explicitly approved");
            Reject<InvalidOperationException>(()=>DevelopmentApplyTransaction.Apply(
                new(request.Run,new string('c',64)),request,final,reopened,receipt,ct));
            File.WriteAllText(original,"public class A { int NewEdit; }");
            Check(!DevelopmentApplyTransaction.Preview(request,final,reopened,receipt).CanApply,"baseline conflict rejects apply");
            Reject<InvalidOperationException>(()=>DevelopmentApplyTransaction.Apply(
                new(request.Run,preview.Revision),request,final,reopened,receipt,ct));
            Check(!File.Exists(Path.Combine(source,"src","B.cs"))&&!File.Exists(receipt),"conflicting apply made no writes");
            File.WriteAllText(original,"public class A {}");
            var applied=DevelopmentApplyTransaction.Apply(new(request.Run,preview.Revision),request,final,reopened,receipt,ct);
            Check(applied.Status=="Committed"&&File.ReadAllText(Path.Combine(source,"src","B.cs"))=="public interface B {}",
                "owner-approved staged bytes applied");
            Check(File.Exists(receipt)&&!DevelopmentApplyTransaction.Preview(request,final,reopened,receipt).CanApply,
                "transaction cannot be replayed");

            // Exercise modified existing-file and new-file rollback
            // primitives independently from a process crash.
            var second=new DevelopmentWorkspace(source,Path.Combine(root,"second"),["src"],ct);
            var read=second.Read("src/A.cs",1,1);
            second.Replace("src/A.cs",read.Revision,"public class A {}","public class A { int Value; }");
            second.Create("src/C.cs","public class C {}");
            var changes=second.Changes();
            foreach(var change in changes)second.ApplyOriginal(change);
            Check(File.ReadAllText(original).Contains("Value")&&File.Exists(Path.Combine(source,"src","C.cs")),"existing and new-file writes");
            foreach(var change in changes.Reverse())second.ApplyOriginal(change,rollback:true);
            Check(File.ReadAllText(original)=="public class A {}"&&!File.Exists(Path.Combine(source,"src","C.cs")),"guarded rollback restores exact baseline");
        }finally{Directory.Delete(root,true);}
    }
}
