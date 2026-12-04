// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Text.Json;

namespace Wds.Roots.Api.Lotus;

// Lightweight ordinary inference stays independent of optional native
// thinking. A peer grant authorizes only bounded question text, not source
// files, tool calls, checkpoints or filesystem permissions.
public sealed record DevelopmentReasoningOptions(bool MeasureUncertainty=true,
    bool NativeThinking=false,string? AdvisorPeer=null,double EntropyThreshold=1.0,
    int ThinkTokens=-1,int ExtraTokenBudget=-1,int AdvisorCalls=2)
{
    public void Validate()
    {
        if(!double.IsFinite(EntropyThreshold)||EntropyThreshold is <0.2 or >3.0||
            // Retain legacy serialized configuration for saved runs and
            // clients. These former allowances are no longer generation caps.
            ThinkTokens!=-1&&ThinkTokens<64||ExtraTokenBudget!=-1&&ExtraTokenBudget<256||
            AdvisorCalls is <0 or >3||AdvisorPeer!=null&&
                (!PoeticCache.IsDigest(AdvisorPeer)||AdvisorPeer==PoeticCache.EmptyDigest||AdvisorCalls==0))
            throw new ArgumentException("Invalid development reasoning options.");
    }
}

// Entropy of top reported probabilities + one tail bucket, in nats.
// This is a lower bound on full-vocabulary entropy, not calibrated
// confidence. Unknown/invalid probability telemetry is not zero entropy.
public sealed record DevelopmentUncertainty(double EntropyLowerBound,double TopProbability,
    double ReportedMass,int Candidates)
{
    public static DevelopmentUncertainty? FromProbabilities(IEnumerable<double> values)
    {
        var p=values.Take(33).ToArray();
        if(p.Length is <2 or >32||p.Any(v=>!double.IsFinite(v)||v<0||v>1))return null;
        double mass=p.Sum();
        if(mass<=0||mass>1.00001)return null;
        double scale=mass>1?mass:1;
        static double H(double x)=>x>0?-x*Math.Log(x):0;
        double tail=Math.Max(0,1-mass/scale);
        return new(p.Sum(x=>H(x/scale))+H(tail),p.Max()/scale,Math.Min(1,mass),p.Length);
    }

    // Support native completion distributions from engines exposing either
    // completion_probabilities or probs. Refuse post-sampling-only values.
    public static DevelopmentUncertainty? FromCompletion(JsonElement response)
    {
        if(response.ValueKind!=JsonValueKind.Object)return null;
        if(!response.TryGetProperty("completion_probabilities",out var rows)&&
            !response.TryGetProperty("probs",out rows))return null;
        if(rows.ValueKind!=JsonValueKind.Array||rows.GetArrayLength()!=1)return null;
        var row=rows[0];
        if(row.ValueKind!=JsonValueKind.Object||
            !row.TryGetProperty("top_logprobs",out var top)||top.ValueKind!=JsonValueKind.Array||
            top.GetArrayLength() is <2 or >32)return null;
        var probabilities=new List<double>();var ids=new HashSet<int>();var tokens=new HashSet<string>(StringComparer.Ordinal);
        foreach(var item in top.EnumerateArray()){
            if(item.ValueKind!=JsonValueKind.Object||!item.TryGetProperty("logprob",out var value)||
                value.ValueKind!=JsonValueKind.Number||!value.TryGetDouble(out var log)||
                !double.IsFinite(log)||log>0)return null;
            if(item.TryGetProperty("id",out var id)&&id.ValueKind==JsonValueKind.Number&&id.TryGetInt32(out int n)){
                if(n<0||!ids.Add(n))return null;
            }else if(item.TryGetProperty("token",out var token)&&token.ValueKind==JsonValueKind.String){
                if(!tokens.Add(token.GetString()??""))return null;
            }else return null;
            probabilities.Add(Math.Exp(log));
        }
        return FromProbabilities(probabilities);
    }
}

public enum DevelopmentReasoningRoute { Direct,Knowledge,NativeThinking,Advisor }
public static class DevelopmentReasoningPolicy
{
    // Evidence deficiency is distinct from uncertainty. Remote delegation
    // is considered only for an explicit advisory request and owner grant.
    public static DevelopmentReasoningRoute Choose(string kind,DevelopmentUncertainty? probe,
        DevelopmentReasoningOptions options,bool nativeAvailable,bool advisorAvailable,bool recovery)
    {
        if(kind=="knowledge")return DevelopmentReasoningRoute.Knowledge;
        if(kind=="assistance"&&advisorAvailable)return DevelopmentReasoningRoute.Advisor;
        if(nativeAvailable&&options.NativeThinking&&
            (recovery||kind=="assistance"||probe==null||probe.EntropyLowerBound>=options.EntropyThreshold))
            return DevelopmentReasoningRoute.NativeThinking;
        return DevelopmentReasoningRoute.Direct;
    }
}

// Store only route, measurements, budgets and concise final answer evidence.
// Never persist the private reasoning channel or raw token distributions.
public sealed record DevelopmentReasoningReceipt(string Operation,string Reason,string Route,
    DevelopmentUncertainty? Uncertainty,int ReservedTokens,int? GeneratedTokens,
    long ElapsedMs,string Status,DateTimeOffset At,string? AdvisorAddress=null);


public static class DevelopmentReasoningAnswer
{
    public static string Parse(string value)
    {
        if(value.Length>8000)throw new InvalidDataException("Final reasoning answer too large.");
        try{
            using var json=JsonDocument.Parse(value);
            var root=json.RootElement;
            if(root.ValueKind!=JsonValueKind.Object||root.EnumerateObject().Count()!=1||
                !root.TryGetProperty("advice",out var advice)||advice.ValueKind!=JsonValueKind.String)
                throw new InvalidDataException("Expected final advice JSON.");
            string answer=advice.GetString()?.Trim()??"";
            if(answer.Length is <1 or >2400||answer.Contains("<think>",StringComparison.OrdinalIgnoreCase)||
                answer.Contains("</think>",StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException("Invalid final advice.");
            return answer;
        }catch(JsonException e){throw new InvalidDataException("No valid final advice.",e);}
    }
}
