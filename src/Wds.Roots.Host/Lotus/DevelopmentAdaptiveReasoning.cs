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

// One controller per run; reservations span all Spark sessions and stages.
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
        if(reserved<0||reserved>options.ExtraTokenBudget||advisorCalls<0||advisorCalls>options.AdvisorCalls)
            throw new InvalidDataException("Retained reasoning budget.");
        this.options=options;this.record=record;this.reserved=reserved;this.advisorCalls=advisorCalls;this.persist=persist;
    }
    internal int Reserved=>reserved;
    internal int AdvisorCalls=>advisorCalls;
    internal int Remaining=>options.ExtraTokenBudget-reserved;
    bool Reserve(int count)
    {
        if(count<1||count>Remaining)return false;
        reserved+=count;persist?.Invoke();return true;
    }
    static string Clip(string value,int max)=>value.Length<=max?value:value[..max];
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
        if(options.MeasureUncertainty&&backend?.Probe!=null&&Reserve(1)){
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
        int answer=Math.Clamp(answerLimit,64,768);
        if(route==DevelopmentReasoningRoute.NativeThinking){
            // Keep an answer allowance even when the provider's own thinking
            // budget is ignored. Charge the entire requested cap on failure.
            int thinking=Math.Min(options.ThinkTokens,Remaining-answer);
            if(thinking>=64&&Reserve(thinking+answer)){
                var watch=Stopwatch.StartNew();
                try{
                    using var deadline=CancellationTokenSource.CreateLinkedTokenSource(ct);
                    deadline.CancelAfter(TimeSpan.FromSeconds(45));
                    var result=await backend!.Think!(localPrompt,thinking,answer,deadline.Token);
                    ct.ThrowIfCancellationRequested();
                    if(result.GeneratedTokens<1||result.GeneratedTokens>thinking+answer||string.IsNullOrWhiteSpace(result.Text))
                        throw new InvalidDataException("Native reasoning cap or final content.");
                    Receipt(operation,kind,"native-low",uncertainty,thinking+answer,result.GeneratedTokens,watch,"Returned");
                    return Clip(result.Text,2000);
                }catch(Exception e) when(Recoverable(e,ct)){
                    Receipt(operation,kind,"native-low",uncertainty,thinking+answer,null,watch,"UnavailableOrIncomplete");
                }
            }
        }
        // No loop or budget extension on unsuccessful reasoning. Let the
        // normal operation handle the evidence, or report the exhausted cap.
        int direct=Math.Min(answer,Remaining);
        if(direct<64||!Reserve(direct)){
            Receipt(operation,kind,"direct",uncertainty,0,null,Stopwatch.StartNew(),"BudgetExhausted");
            return "Additional reasoning budget exhausted. Continue with existing evidence or report the unresolved issue.";
        }
        var timer=Stopwatch.StartNew();
        try{
            using var deadline=CancellationTokenSource.CreateLinkedTokenSource(ct);
            deadline.CancelAfter(TimeSpan.FromSeconds(30));
            var result=await generate(localPrompt,direct,deadline.Token);
            ct.ThrowIfCancellationRequested();
            if(result.Metrics.GeneratedTokens<0||result.Metrics.GeneratedTokens>direct+4)
                throw new InvalidDataException("Direct focused generation cap.");
            Receipt(operation,kind,"direct",uncertainty,direct,result.Metrics.GeneratedTokens,timer,"Returned");
            return Clip(result.Text,2000);
        }catch(Exception e) when(Recoverable(e,ct)){
            Receipt(operation,kind,"direct",uncertainty,direct,null,timer,"Unavailable");
            return "Focused inference unavailable; continue with evidence or report the unresolved issue.";
        }
    }
}
