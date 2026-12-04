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
            Check(limit==DevelopmentGenerationPolicy.UntilNaturalStop,"direct generation has no output token cap");
            direct++;return Task.FromResult(("direct advice",new PoeticMetrics(0,5,1200,1,1)));
        };
        var backend=new DevelopmentReasoningBackend(
            (prompt,ct)=>{probes++;return Task.FromResult<DevelopmentUncertainty?>(high);},
            (prompt,think,answer,ct)=>{
                thinks++;Check(think==-1&&answer==-1,"neither thinking nor final answer is capped");
                return Task.FromResult(("native advice",1300));
            });
        Task<string> Retrieve(string query,CancellationToken ct){retrievals++;return Task.FromResult("local source evidence");}
        var ct=CancellationToken.None;
        var evidence=await adaptive.ResolveAsync("architecture","knowledge","Api","local context",-1,false,generate,backend,Retrieve,ct);
        Check(evidence=="local source evidence"&&retrievals==1&&probes==0&&thinks==0&&direct==0,
            "knowledge route uses no model budget");
        var answer=await adaptive.ResolveAsync("architecture","reasoning","Design?","local context",-1,false,generate,backend,Retrieve,ct);
        Check(answer=="native advice"&&probes==1&&thinks==1&&direct==0&&adaptive.Reserved==1301,
            "usage measured even beyond former run token budget");
        Check(receipts.Any(x=>x.Route=="native-low"&&x.GeneratedTokens==1300&&x.ReservedTokens==0),"uncapped measured reasoning receipt");
        var failed=backend with{Think=(prompt,think,final,token)=>throw new DevelopmentGenerationException("finish_reason=length")};
        answer=await adaptive.ResolveAsync("architecture","reasoning","Design?","local context",-1,false,generate,failed,Retrieve,ct);
        Check(answer=="direct advice"&&direct==1&&adaptive.Reserved==2502&&receipts.Any(x=>x.Status.Contains("finish_reason=length")),
            "native incomplete generation has an explicit diagnostic and uncapped fallback");
        var quiet=new DevelopmentAdaptiveReasoning(new DevelopmentReasoningOptions(MeasureUncertainty:false,ExtraTokenBudget:256),receipts.Add);
        for(int i=0;i<3;i++)await quiet.ResolveAsync("implementation","reasoning","Question","local",-1,false,generate,null,Retrieve,ct);
        Check(quiet.Reserved==3600&&receipts.Last().Status=="Returned","legacy token allowance cannot stop a generation");
        var retained=new DevelopmentAdaptiveReasoning(new DevelopmentReasoningOptions(ExtraTokenBudget:256),receipts.Add,reserved:3600);
        Check(retained.Reserved==3600,"resume can retain measured usage beyond legacy allowance");
        try{
            await quiet.ResolveAsync("implementation","reasoning","Question","local",-1,false,
                (prompt,limit,token)=>throw new DevelopmentGenerationException("stop_type=limit"),
                null,Retrieve,ct);
            throw new Exception("Incomplete focused response was accepted.");
        }catch(DevelopmentGenerationException){Check(receipts.Last().Status.Contains("stop_type=limit"),"incomplete direct focus is explicitly rejected");}

        var advisorOptions=options with{AdvisorPeer=new string('a',64),AdvisorCalls=1,MeasureUncertainty=false};
        var advisory=new DevelopmentAdaptiveReasoning(advisorOptions,receipts.Add);
        string? sent=null;
        var peerBackend=new DevelopmentReasoningBackend(Advisor:(question,token)=>{
            sent=question;return Task.FromResult(new DevelopmentAdvisorReply("verify the API","root://advisory/fixture"));
        });
        answer=await advisory.ResolveAsync("architecture","assistance","What is the public File.Move contract?",
            "PRIVATE LOCAL CODE",-1,false,generate,peerBackend,Retrieve,ct);
        Check(sent=="What is the public File.Move contract?"&&!sent.Contains("PRIVATE")&&answer.Contains("verify the API"),
            "advisory adapter receives only explicit question");
        sent=null;
        await advisory.ResolveAsync("architecture","assistance","Second question","PRIVATE",-1,false,generate,peerBackend,Retrieve,ct);
        Check(sent==null,"advisor call cap");
    }
}
