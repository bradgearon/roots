using System.Text;
using Wds.Roots.Api.Lotus;
using Wds.Roots.Host;

internal static class DevelopmentLotusChecks
{
    static void Require(bool condition,string message)
    {
        if(!condition)throw new Exception("Development check: "+message);
    }
    static void Reject<T>(Action act) where T:Exception
    {
        try{act();}catch(T){return;}
        throw new Exception("Expected "+typeof(T).Name);
    }

    internal static async Task RunAsync()
    {
        var root=Path.Combine(Path.GetTempPath(),"roots-development-check-"+Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try{
            var source=Path.Combine(root,"source");
            Directory.CreateDirectory(Path.Combine(source,"src"));
            Directory.CreateDirectory(Path.Combine(source,"src",".git"));
            File.WriteAllText(Path.Combine(source,"src",".git","config"),"hidden");
            File.WriteAllText(Path.Combine(source,"src","secret.txt"),"private");
            File.WriteAllText(Path.Combine(source,"outside.cs"),"outside");
            var original=Path.Combine(source,"src","A.cs");
            File.WriteAllText(original,"class A {\r\n    int Value = 1;\r\n}\r\n",new UTF8Encoding(true));
            var originalBytes=File.ReadAllBytes(original);
            var run=Path.Combine(root,"run");
            var workspace=new DevelopmentWorkspace(source,run,["src"],CancellationToken.None);
            Require(workspace.Count==1,"only selected, permitted source");
            var read=workspace.Read("src/A.cs",1,10);
            Require(read.Text.Contains("Value = 1")&&read.Revision.Length==64,"read exact revision");
            Reject<ArgumentException>(()=>workspace.Read("../outside.cs",1,1));
            Reject<ArgumentException>(()=>workspace.Create("outside.cs","not authorized"));
            Reject<IOException>(()=>workspace.Replace("src/A.cs","bad","Value = 1","Value = 2"));
            Reject<IOException>(()=>workspace.Replace("src/A.cs",read.Revision,"missing","replacement"));
            var updated=workspace.Replace("src/A.cs",read.Revision,"Value = 1","Value = 2");
            Require(updated.Revision!=read.Revision,"edit changed revision");
            Reject<IOException>(()=>workspace.Replace("src/A.cs",read.Revision,"Value = 2","Value = 3"));
            Require(File.ReadAllBytes(original).SequenceEqual(originalBytes),"source remains untouched");
            var bytes=File.ReadAllBytes(Path.Combine(workspace.StagedPath,"src","A.cs"));
            Require(bytes.Take(3).SequenceEqual(new byte[]{0xef,0xbb,0xbf})&&Encoding.UTF8.GetString(bytes).Contains("\r\n"),"BOM and CRLF preserved");
            workspace.Create("src/B.cs","class B {}");
            Require(workspace.Changes().Length==2,"change manifest includes modified and new file");
            Reject<ArgumentException>(()=>workspace.Create("src/B.cs","overwrite"));
            var plan=DevelopmentOperations.Plan([DevelopmentOperations.Implement,DevelopmentOperations.Architecture],true);
            Require(plan.SequenceEqual(new[]{DevelopmentOperations.Understand,DevelopmentOperations.Architecture,DevelopmentOperations.Implement}),"canonical order");
            var request=new DevelopmentRequest(Guid.NewGuid(),source,"Improve reusable design",true,["src"]);
            using var documentation=new DevelopmentDocumentation([]);
            var journal=Path.Combine(run,"result.json");
            var runner=new DevelopmentRunner(request,workspace,documentation,journal);
            DevelopmentRunner.Generate Script(params string[] replies)
            {
                var queue=new Queue<string>(replies);
                return (prompt,limit,ct)=>{
                    Require(queue.Count>0,"script exhausted");
                    return Task.FromResult((queue.Dequeue(),new PoeticMetrics(0,5,2,1,1)));
                };
            }
            await runner.ExecuteAsync(DevelopmentOperations.Understand,Script(
                "{\"action\":\"finish\",\"summary\":\"Premature\"}",
                "{\"action\":\"read\",\"path\":\"src/A.cs\",\"start\":1,\"count\":5}",
                "{\"action\":\"finish\",\"summary\":\"Inspected src/A.cs\"}"),CancellationToken.None);
            runner.SetPlan([DevelopmentOperations.Implement,DevelopmentOperations.Architecture]);
            await runner.ExecuteAsync(DevelopmentOperations.Architecture,Script(
                "{\"action\":\"create\",\"path\":\"src/Denied.cs\",\"text\":\"class Denied {}\"}",
                "{\"action\":\"finish\",\"summary\":\"Reuse a shared contract\"}"),CancellationToken.None);
            Require(!File.Exists(Path.Combine(workspace.StagedPath,"src","Denied.cs")),"design is read only");
            await runner.ExecuteAsync(DevelopmentOperations.Implement,Script(
                "{\"action\":\"create\",\"path\":\"src/MissingText.cs\"}",
                "{\"action\":\"create\",\"path\":\"src/Reusable.cs\",\"text\":\"class Reusable {}\"}",
                "{\"action\":\"finish\",\"summary\":\"Created staged source; build not run\"}"),CancellationToken.None);
            runner.Finish("Completed","Scripted model-free test.");
            Require(File.Exists(journal)&&File.Exists(Path.Combine(workspace.StagedPath,"src","Reusable.cs")),"journal and staged implementation");
            Require(!File.Exists(Path.Combine(workspace.StagedPath,"src","MissingText.cs")),"missing content rejected");
            Require(File.ReadAllBytes(original).SequenceEqual(originalBytes),"original remains unchanged after complete run");
        }finally{Directory.Delete(root,true);}
    }
}
