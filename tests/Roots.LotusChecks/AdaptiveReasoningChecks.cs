// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Text.Json;
using Wds.Roots.Api.Lotus;
using Wds.Roots.Host;

internal static class AdaptiveReasoningChecks
{
    static void Check(bool ok,string message)
    {
        if(!ok)throw new Exception("Adaptive reasoning: "+message);
    }
    static void Reject<T>(Action action) where T:Exception
    {
        try{action();}catch(T){return;}
        throw new Exception("Expected "+typeof(T).Name);
    }
    internal static async Task RunAsync()
    {
        var low=DevelopmentUncertainty.FromProbabilities([0.96,0.02])!;
        var high=DevelopmentUncertainty.FromProbabilities([0.25,0.25,0.25,0.25])!;
        Check(low.EntropyLowerBound<0.25&&high.EntropyLowerBound>1.38,"entropy lower bound distinguishes distributions");
        Check(DevelopmentUncertainty.FromProbabilities([0.8,0.7])==null&&
              DevelopmentUncertainty.FromProbabilities([double.NaN,0.1])==null,"invalid distributions are unknown");
        using var native=JsonDocument.Parse("""
            {"completion_probabilities":[{"top_logprobs":[{"id":1,"logprob":-0.6931471805599453},{"id":2,"logprob":-0.6931471805599453}]}]}
            """);
        Check(Math.Abs(DevelopmentUncertainty.FromCompletion(native.RootElement)!.EntropyLowerBound-Math.Log(2))<0.000001,
            "native top-logprob parsing");
        using var duplicates=JsonDocument.Parse("""
            {"probs":[{"top_logprobs":[{"id":1,"logprob":-0.7},{"id":1,"logprob":-0.7}]}]}
            """);
        Check(DevelopmentUncertainty.FromCompletion(duplicates.RootElement)==null,"duplicate token rejected");
        using var postSampling=JsonDocument.Parse("""
            {"probs":[{"top_probs":[{"id":1,"prob":0.5},{"id":2,"prob":0.5}]}]}
            """);
        Check(DevelopmentUncertainty.FromCompletion(postSampling.RootElement)==null,"post sampling distribution is not raw entropy");
        Check(DevelopmentReasoningAnswer.Parse("""{"advice":"Read the actual declaration."}""")=="Read the actual declaration.","final advice only");
        Reject<InvalidDataException>(()=>DevelopmentReasoningAnswer.Parse("""{"advice":"<think>hidden"}"""));
        Reject<InvalidDataException>(()=>DevelopmentReasoningAnswer.Parse("""{"advice":"ok","reasoning":"private"}"""));
        Reject<ArgumentException>(()=>new DevelopmentReasoningOptions(ThinkTokens:0).Validate());

        var options=new DevelopmentReasoningOptions(NativeThinking:true,ThinkTokens:128,ExtraTokenBudget:1024);
        Check(DevelopmentReasoningPolicy.Choose("knowledge",high,options,true,true,true)==DevelopmentReasoningRoute.Knowledge,
            "missing evidence is retrieved instead of escalated");
        Check(DevelopmentReasoningPolicy.Choose("reasoning",low,options,true,false,false)==DevelopmentReasoningRoute.Direct,
            "low entropy retains fast path");
        Check(DevelopmentReasoningPolicy.Choose("reasoning",high,options,true,false,false)==DevelopmentReasoningRoute.NativeThinking,
            "high entropy escalates");
        Check(DevelopmentReasoningPolicy.Choose("recovery",low,options,true,false,true)==DevelopmentReasoningRoute.NativeThinking,
            "repeated failure overrides low entropy");

        var receipts=new List<DevelopmentReasoningReceipt>();
        var adaptive=new DevelopmentAdaptiveReasoning(options,receipts.Add);
        int probes=0,thinks=0,direct=0,retrievals=0;
        DevelopmentRunner.Generate generate=(prompt,limit,ct)=>{
            direct++;return Task.FromResult(("direct advice",new PoeticMetrics(0,5,Math.Min(12,limit),1,1)));
        };
        var backend=new DevelopmentReasoningBackend(
            (prompt,ct)=>{probes++;return Task.FromResult<DevelopmentUncertainty?>(high);},
            (prompt,think,answer,ct)=>{
                thinks++;Check(think==128&&answer==128,"native budgets supplied separately");
                return Task.FromResult(("native advice",100));
            });
        Task<string> Retrieve(string query,CancellationToken ct){retrievals++;return Task.FromResult("local source evidence");}
        var ct=CancellationToken.None;
        var evidence=await adaptive.ResolveAsync("architecture","knowledge","Api","local context",128,false,generate,backend,Retrieve,ct);
        Check(evidence=="local source evidence"&&retrievals==1&&probes==0&&thinks==0&&direct==0,
            "knowledge route uses no model budget");
        var answer=await adaptive.ResolveAsync("architecture","reasoning","Design?","local context",128,false,generate,backend,Retrieve,ct);
        Check(answer=="native advice"&&probes==1&&thinks==1&&direct==0&&adaptive.Remaining==767,
            "one-token probe and conservative native reservation");
        Check(receipts.Any(x=>x.Route=="native-low"&&x.GeneratedTokens==100&&x.ReservedTokens==256),"measured reasoning receipt");
        var failed=backend with{Think=(prompt,think,final,token)=>throw new InvalidDataException("No final answer")};
        answer=await adaptive.ResolveAsync("architecture","reasoning","Design?","local context",128,false,generate,failed,Retrieve,ct);
        Check(answer=="direct advice"&&direct==1&&adaptive.Remaining==382&&receipts.Any(x=>x.Status=="UnavailableOrIncomplete"),
            "native failure has one bounded fallback");
        var quiet=new DevelopmentAdaptiveReasoning(new DevelopmentReasoningOptions(MeasureUncertainty:false,ExtraTokenBudget:256),receipts.Add);
        for(int i=0;i<3;i++)await quiet.ResolveAsync("implementation","reasoning","Question","local",128,false,generate,null,Retrieve,ct);
        Check(quiet.Remaining==0&&receipts.Last().Status=="BudgetExhausted","run budget cannot be extended by retries");

        var advisorOptions=options with{AdvisorPeer=new string('a',64),AdvisorCalls=1,MeasureUncertainty=false};
        var advisory=new DevelopmentAdaptiveReasoning(advisorOptions,receipts.Add);
        string? sent=null;
        var peerBackend=new DevelopmentReasoningBackend(Advisor:(question,token)=>{
            sent=question;return Task.FromResult(new DevelopmentAdvisorReply("verify the API","root://advisory/fixture"));
        });
        answer=await advisory.ResolveAsync("architecture","assistance","What is the public File.Move contract?",
            "PRIVATE LOCAL CODE",128,false,generate,peerBackend,Retrieve,ct);
        Check(sent=="What is the public File.Move contract?"&&!sent.Contains("PRIVATE")&&answer.Contains("verify the API"),
            "advisory adapter receives only explicit question");
        sent=null;
        await advisory.ResolveAsync("architecture","assistance","Second question","PRIVATE",128,false,generate,peerBackend,Retrieve,ct);
        Check(sent==null,"advisor call cap");
    }
}
