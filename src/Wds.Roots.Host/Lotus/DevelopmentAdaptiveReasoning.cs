// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Diagnostics;
using System.Text.Json;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

internal sealed record DevelopmentAdvisorReply(string Text,string Address);
internal sealed record DevelopmentReasoningBackend(
    Func<string,CancellationToken,Task<DevelopmentUncertainty?>>? Probe=null,
    Func<string,int,int,CancellationToken,Task<(string Text,int GeneratedTokens)>>? Think=null,
    Func<string,CancellationToken,Task<DevelopmentAdvisorReply>>? Advisor=null);

// One controller per run; record actual token usage across Spark sessions.
// Historical reservation counters are retained for journal compatibility.
// Host cancellation and the enclosing Lotus lease remain authoritative.
internal sealed class DevelopmentAdaptiveReasoning
{
    readonly DevelopmentReasoningOptions options;
    readonly Action<DevelopmentReasoningReceipt> record;
    int reserved,advisorCalls;
    readonly Action? persist;
    internal DevelopmentAdaptiveReasoning(DevelopmentReasoningOptions options,Action<DevelopmentReasoningReceipt> record,
        int reserved=0,int advisorCalls=0,Action? persist=null)
    {
        options.Validate();
        if(reserved<0||advisorCalls<0||advisorCalls>options.AdvisorCalls)
            throw new InvalidDataException("Retained reasoning accounting.");
        this.options=options;this.record=record;this.reserved=reserved;this.advisorCalls=advisorCalls;this.persist=persist;
    }
    internal int Reserved=>reserved;
    internal int AdvisorCalls=>advisorCalls;
    void Charge(int count)
    {
        if(count<0)throw new InvalidDataException("Invalid measured reasoning token usage.");
        reserved=(int)Math.Min(int.MaxValue,(long)reserved+count);persist?.Invoke();
    }
    // Tool observations remain bounded for the context and persistent
    // journal, but explicitly mark an excerpt instead of silently clipping.
    static string Clip(string value,int max)
    {
        if(value.Length<=max)return value;
        const string suffix="\n[Advice excerpt; additional text omitted from observation.]";
        int n=max-suffix.Length;
        if(n>0&&char.IsHighSurrogate(value[n-1]))n--;
        return value[..n]+suffix;
    }
    void Receipt(string operation,string reason,string route,DevelopmentUncertainty? uncertainty,int allocation,
        int? generated,Stopwatch timer,string status,string? address=null)=>
        record(new(operation,reason,route,uncertainty,allocation,generated,timer.ElapsedMilliseconds,status,DateTimeOffset.UtcNow,address));

    static bool Recoverable(Exception e,CancellationToken ct)=>!ct.IsCancellationRequested&&
        e is (IOException or HttpRequestException or JsonException or InvalidDataException or
        ArgumentException or KeyNotFoundException or InvalidOperationException or OperationCanceledException or TimeoutException);

    // Only the explicit bounded question is passed to the advisor. Local
    // context, source and diagnostic observations remain with Spark.
    internal async Task<string> ResolveAsync(string operation,string kind,string question,string localPrompt,
        int answerLimit,bool recovery,DevelopmentRunner.Generate generate,DevelopmentReasoningBackend? backend,
        Func<string,CancellationToken,Task<string>> retrieve,CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        if(kind=="knowledge"){
            var watch=Stopwatch.StartNew();
            string evidence=await retrieve(question,ct);
            Receipt(operation,kind,"knowledge",null,0,null,watch,"Retrieved");
            return evidence;
        }

        DevelopmentUncertainty? uncertainty=null;
        if(options.MeasureUncertainty&&backend?.Probe!=null){
            // This is a deliberate one-token probability measurement, not a
            // response generation. Charge the attempt without limiting it.
            Charge(1);
            var watch=Stopwatch.StartNew();
            try{
                using var deadline=CancellationTokenSource.CreateLinkedTokenSource(ct);
                deadline.CancelAfter(TimeSpan.FromSeconds(12));
                uncertainty=await backend.Probe(localPrompt+"\nBegin a concise substantive recommendation.",deadline.Token);
                Receipt(operation,kind,"probe",uncertainty,1,null,watch,uncertainty==null?"Unavailable":"Measured");
            }catch(Exception e) when(Recoverable(e,ct)){
                Receipt(operation,kind,"probe",null,1,null,watch,"Unavailable");
            }
        }

        var route=DevelopmentReasoningPolicy.Choose(kind,uncertainty,options,backend?.Think!=null,
            backend?.Advisor!=null&&options.AdvisorPeer!=null&&advisorCalls<options.AdvisorCalls,recovery);
        if(route==DevelopmentReasoningRoute.Advisor){
            advisorCalls++;persist?.Invoke();
            var watch=Stopwatch.StartNew();
            try{
                using var deadline=CancellationTokenSource.CreateLinkedTokenSource(ct);
                deadline.CancelAfter(TimeSpan.FromSeconds(60));
                var reply=await backend!.Advisor!(question,deadline.Token);
                ct.ThrowIfCancellationRequested();
                if(string.IsNullOrWhiteSpace(reply.Text)||reply.Text.Length>2400)
                    throw new InvalidDataException("Advisory response bounds.");
                Receipt(operation,kind,"advisor",uncertainty,0,null,watch,"Returned",reply.Address);
                return "Advisory evidence (verify against local source): "+reply.Text;
            }catch(Exception e) when(Recoverable(e,ct)){
                Receipt(operation,kind,"advisor",uncertainty,0,null,watch,"Unavailable");
                route=DevelopmentReasoningPolicy.Choose(kind,uncertainty,options,backend?.Think!=null,false,recovery);
            }
        }
        if(answerLimit!=DevelopmentGenerationPolicy.UntilNaturalStop)
            throw new ArgumentException("Focused inference requires natural-stop generation.");
        if(route==DevelopmentReasoningRoute.NativeThinking){
            var watch=Stopwatch.StartNew();
            try{
                var result=await backend!.Think!(localPrompt,DevelopmentGenerationPolicy.UntilNaturalStop,
                    DevelopmentGenerationPolicy.UntilNaturalStop,ct);
                ct.ThrowIfCancellationRequested();
                if(result.GeneratedTokens<1||string.IsNullOrWhiteSpace(result.Text))
                    throw new InvalidDataException("Native reasoning did not produce final content.");
                Charge(result.GeneratedTokens);
                Receipt(operation,kind,"native-low",uncertainty,0,result.GeneratedTokens,watch,"Returned");
                return Clip(result.Text,2000);
            }catch(Exception e) when(Recoverable(e,ct)){
                // A failed optional thinking route can fall back to direct
                // inference, but never disguise an incomplete completion.
                Receipt(operation,kind,"native-low",uncertainty,0,null,watch,
                    "UnavailableOrIncomplete: "+(e is DevelopmentGenerationException?e.Message:e.GetType().Name));
            }
        }
        var timer=Stopwatch.StartNew();
        try{
            var result=await generate(localPrompt,DevelopmentGenerationPolicy.UntilNaturalStop,ct);
            ct.ThrowIfCancellationRequested();
            if(result.Metrics.GeneratedTokens<0||string.IsNullOrWhiteSpace(result.Text))
                throw new InvalidDataException("Missing direct focused generation.");
            Charge(result.Metrics.GeneratedTokens);
            Receipt(operation,kind,"direct",uncertainty,0,result.Metrics.GeneratedTokens,timer,"Returned");
            return Clip(result.Text,2000);
        }catch(DevelopmentGenerationException e){
            Receipt(operation,kind,"direct",uncertainty,0,null,timer,"Incomplete: "+e.Message);
            throw;
        }catch(Exception e) when(Recoverable(e,ct)){
            Receipt(operation,kind,"direct",uncertainty,0,null,timer,"Unavailable: "+e.GetType().Name);
            return "Focused inference unavailable ("+e.GetType().Name+"); continue with evidence or report the unresolved issue.";
        }
    }
}
