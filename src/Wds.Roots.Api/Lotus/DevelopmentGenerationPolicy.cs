// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Text.Json;

namespace Wds.Roots.Api.Lotus;

// A generation may use the entire remaining verified slot. The -1 native
// sentinel disables application-imposed output-token limits, not physical
// context capacity, cancellation, transport or workspace safety bounds.
public sealed class DevelopmentGenerationException(string message):IOException(message) { }

public static class DevelopmentGenerationPolicy
{
    public const int UntilNaturalStop=-1;

    public static int RequireContext(int promptTokens,int context,string operation)
    {
        if(context<3||promptTokens<1||promptTokens>context-2)
            throw new DevelopmentGenerationException($"{operation}: prompt does not fit the verified native context (prompt={promptTokens}, context={context}); reduce input evidence or use a larger supported context. No output was accepted.");
        return context-promptTokens-1;
    }

    static string? StringProperty(JsonElement value,string name)=>
        value.ValueKind==JsonValueKind.Object&&value.TryGetProperty(name,out var p)&&p.ValueKind==JsonValueKind.String?p.GetString():null;

    public static void RequireNativeStop(JsonElement response,int prompt,int context,int generated)
    {
        string? stop=StringProperty(response,"stop_type");
        if(stop is "eos" or "word")return;
        throw new DevelopmentGenerationException(
            $"Development completion did not reach a natural stop (stop_type={stop??"missing"}, prompt={prompt}, generated={generated}, context={context}, n_predict=-1). Incomplete output rejected; no tool action was executed.");
    }

    public static int RequireChatStop(JsonElement response,JsonElement choice,int prompt,int context,string operation,bool allowTools=false)
    {
        int? generated=null,actualPrompt=null;
        if(response.ValueKind==JsonValueKind.Object&&response.TryGetProperty("usage",out var usage)&&usage.ValueKind==JsonValueKind.Object){
            if(usage.TryGetProperty("completion_tokens",out var count)&&count.ValueKind==JsonValueKind.Number&&count.TryGetInt32(out int n))generated=n;
            if(usage.TryGetProperty("prompt_tokens",out var pc)&&pc.ValueKind==JsonValueKind.Number&&pc.TryGetInt32(out int p))actualPrompt=p;
        }
        string? reason=StringProperty(choice,"finish_reason");
        if(reason!="stop"&&!(allowTools&&reason is ("tool_calls" or "tool")))
            throw new DevelopmentGenerationException(
                $"{operation}: incomplete generation (finish_reason={reason??"missing"}, prompt={actualPrompt??prompt}, generated={generated?.ToString()??"unknown"}, context={context}, max_tokens=-1). Partial output rejected.");
        if(generated is not >0||actualPrompt is <=0||generated.Value+(long)(actualPrompt??prompt)>context+4L)
            throw new DevelopmentGenerationException($"{operation}: invalid native token usage (prompt={actualPrompt??prompt}, generated={generated?.ToString()??"unknown"}, context={context}).");
        return generated.Value;
    }
}
