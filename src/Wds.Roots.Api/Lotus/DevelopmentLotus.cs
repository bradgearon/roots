// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Text.Json;
using System.Text.RegularExpressions;

namespace Wds.Roots.Api.Lotus;

// Owner-local workspace grant. The model receives relative paths only.
// An explicit implementation grant permits staged writes, never publication.
public sealed record DevelopmentRequest(Guid Run,string Workspace,string Objective,
    bool Implement,string[] Scope,string[]? Documentation=null,
    string? ValidationProfile=null,string[]? KnowledgePeers=null,bool DiscoverDocumentation=false,DevelopmentReasoningOptions? Reasoning=null,DevelopmentOperationGrant[]? OperationGrants=null,bool ParallelDesigns=false,bool RetainUnderstandingCache=false,string? ContinuationContext=null)
{
    public void Validate()
    {
        if(Run==Guid.Empty||string.IsNullOrWhiteSpace(Workspace)||!Path.IsPathFullyQualified(Workspace)||
            Workspace.Length>2048||string.IsNullOrWhiteSpace(Objective)||Objective.Length>4000||
            Objective.Contains('\0')||ContinuationContext is {Length:>3200}||
            ContinuationContext?.Contains('\0')==true||Scope is not {Length:>=1 and <=32}||
            Scope.Any(s=>s==null||s.Length is <1 or >512)||
            Documentation is {Length:>8}||KnowledgePeers is {Length:>3}||
            (KnowledgePeers??[]).Any(p=>!PoeticCache.IsDigest(p)||p==PoeticCache.EmptyDigest)||
            (KnowledgePeers??[]).Distinct(StringComparer.Ordinal).Count()!=(KnowledgePeers??[]).Length||
            ValidationProfile!=null&&(!Implement||!DevelopmentValidationProfile.ValidId(ValidationProfile)))throw new ArgumentException("Select a workspace, scope and bounded objective.");
        Reasoning?.Validate();
        DevelopmentOperationGrant.ValidateAll(OperationGrants??[]);
        foreach(string url in Documentation??[])
            if(url==null||url.Length>1000||!Uri.TryCreate(url,UriKind.Absolute,out var uri)||
                uri.Scheme!=Uri.UriSchemeHttps||!string.IsNullOrEmpty(uri.UserInfo)||
                uri.IsLoopback||!uri.IsDefaultPort)throw new ArgumentException("Documentation sources must be explicit HTTPS URLs.");
    }
}

public static class DevelopmentOperations
{
    public const string Understand="build_understanding",Architecture="design_architecture",
        Experience="design_experience",Behavior="design_behavior",Implement="implement";
    public static IReadOnlyList<string> Catalog {get;}=Array.AsReadOnly(new[]{Architecture,Experience,Behavior,Implement});
    public static string Description(string name)=>name switch {
        Understand=>"Understand the assignment, actual project source, existing reusable capabilities, dependencies and constraints. Read the relevant code; identify uncertainty. Produce a concise grounded understanding.",
        Architecture=>"Design the solution, making useful functionality reusable through responsibilities, contracts, generalization, composition and interchangeable implementations. Avoid needless abstractions.",
        Experience=>"Design user interface, presentation, interactions and accessibility when there is a user-facing experience.",
        Behavior=>"Design nontrivial algorithms, state machines, scheduling or operational behavior when it needs independent treatment.",
        Implement=>"Implement the accumulated design in the workspace. Use exact file revisions, small targeted edits and report remaining verification.",
        _=>throw new ArgumentException("Unknown development operation.")
    };
    // FunctionGemma selects only intellectual operations. Understanding is
    // mandatory, writes require owner consent, and implementation follows designs.
    public static string[] Plan(IEnumerable<string> calls,bool allowImplementation)
    {
        var selected=calls.ToArray();
        if(selected.Length>16||selected.Any(s=>!Catalog.Contains(s)))
            throw new InvalidDataException("Unknown development operation.");
        if(!allowImplementation&&selected.Contains(Implement))
            throw new InvalidDataException("Implementation was not authorized.");
        if(selected.Length==0)throw new InvalidDataException("No development operations selected.");
        return [Understand,..Catalog.Where(selected.Contains)];
    }
    public static object[] Tools(bool allowImplementation)=>Catalog.Where(n=>n!=Implement||allowImplementation)
        .Select(n=>(object)new{type="function",function=new{name=n,description=Description(n),
            parameters=new{type="object",properties=new Dictionary<string,object>(),required=Array.Empty<string>()}}}).ToArray();

    // FunctionGemma chooses one operation at a time. The grammar is a finite
    // language of two complete tool calls, not a guessed output-token cap.
    public const string SkipOperation="skip_operation";
    public static object[] SelectorTools(string operation,bool allowImplementation)
    {
        if(!Catalog.Contains(operation)||operation==Implement&&!allowImplementation)
            throw new ArgumentException("Operation is not authorized.");
        object Tool(string name,string description)=>new{type="function",function=new{name,description,
            parameters=new{type="object",properties=new Dictionary<string,object>(),required=Array.Empty<string>()}}};
        return [Tool(operation,Description(operation)),Tool(SkipOperation,"Skip this operation when it is not needed for the assignment.")];
    }
    public static string SelectorCall(string name)
    {
        if(name!=SkipOperation&&!Catalog.Contains(name))throw new ArgumentException("Unknown selector function.");
        return "<start_function_call>call:"+name+"{}<end_function_call>";
    }
    public static string SelectorGrammar(int[] include,int[] skip)
    {
        if(include.Length<2||skip.Length<2||include.Length>256||skip.Length>256||
            include.Any(x=>x<0)||skip.Any(x=>x<0)||include.SequenceEqual(skip))
            throw new InvalidDataException("Invalid selector token vocabulary.");
        static string Rule(int[] tokens)=>string.Join(" ",tokens.Select(t=>"<["+t.ToString(System.Globalization.CultureInfo.InvariantCulture)+"]>"));
        return "root ::= "+Rule(include)+" | "+Rule(skip);
    }
    public static bool SelectorDecision(int[] tokens,int[] include,int[] skip,string? stop)
    {
        // The pinned native /completion response includes the sampled EOG token.
        // Accept a complete call, optionally followed by that one EOG token;
        // the server must have verified the natural stop. Never accept a prefix.
        if(stop is not ("eos" or "word"))throw new DevelopmentGenerationException("FunctionGemma did not complete its constrained call.");
        bool Matches(int[] expected)=>tokens.SequenceEqual(expected)||
            stop=="eos"&&tokens.Length==expected.Length+1&&tokens.AsSpan(0,expected.Length).SequenceEqual(expected);
        bool yes=Matches(include),no=Matches(skip);
        if(yes==no)throw new InvalidDataException("FunctionGemma did not return one complete permitted call.");
        return yes;
    }
    public static string[] SelectorFallback(bool allowImplementation)=>allowImplementation?[Implement]:[Architecture];

    // Native chat parser is preferred; this fallback accepts only a complete
    // sequence of parameterless FunctionGemma calls, not prose or arbitrary JSON.
    public static string[] ParseNativeCalls(string value)
    {
        if(value.Length>4096)throw new InvalidDataException("Selector output too large.");
        var pattern=new Regex(@"(?:<start_function_call>)?call:([a-z_]+)\{\}(?:<end_function_call>)?",RegexOptions.CultureInvariant);
        var found=pattern.Matches(value);
        if(found.Count==0||pattern.Replace(value,"").Trim().Length!=0)
            throw new InvalidDataException("FunctionGemma did not return a valid operation selection.");
        return found.Select(m=>m.Groups[1].Value).ToArray();
    }
}

public sealed record DevelopmentFile(string Path,string Revision,int Bytes);
public sealed record DevelopmentRead(string Path,string Revision,int FirstLine,int TotalLines,string Text);
public sealed record DevelopmentChange(string Path,string? Before,string After);
public sealed record DevelopmentEvent(string Operation,string Kind,string Detail,DateTimeOffset At,PoeticMetrics? Metrics=null);
public sealed record DevelopmentResult(Guid Run,string Status,string[] Operations,
    Dictionary<string,string> Outcomes,DevelopmentChange[] Changes,DevelopmentEvent[] Events,
    string? CheckpointDigest=null,DevelopmentValidationReceipt[]? Validation=null,
    DevelopmentReasoningReceipt[]? Reasoning=null,DevelopmentPersistence? Persistence=null,
    DevelopmentRemoteOperation[]? RemoteOperations=null);
public sealed record DevelopmentDesktopSnapshot(Guid Run,string Status,string[] Operations,
    Dictionary<string,string> Outcomes,DevelopmentChange[] Changes,DevelopmentEvent[] Events);
public sealed record DevelopmentAction(string Action,string? Path=null,string? Prefix=null,string? Query=null,
    int Start=1,int Count=40,string? Revision=null,string? OldText=null,string? NewText=null,
    string? Text=null,string? Summary=null,string? Memory=null,int Source=-1,string? FocusKind=null);

public static class DevelopmentActionCodec
{
    static readonly JsonSerializerOptions Json=new(JsonSerializerDefaults.Web){
        UnmappedMemberHandling=System.Text.Json.Serialization.JsonUnmappedMemberHandling.Disallow};
    public static DevelopmentAction Parse(string value)
    {
        if(value.Length>16000)throw new InvalidDataException("Development action exceeds its bound.");
        try{
            var a=JsonSerializer.Deserialize<DevelopmentAction>(value,Json);
            if(a==null||a.Action is not ("list" or "read" or "search" or "documentation" or "discover" or "knowledge" or "symbols" or "dependencies" or "validate" or "replace" or "create" or "focus" or "replan" or "finish")||
                a.Memory is {Length:>600}||a.Summary is {Length:>1600}||
                a.FocusKind!=null&&(a.Action!="focus"||a.FocusKind is not ("knowledge" or "reasoning" or "assistance")))
                throw new InvalidDataException("Invalid development action.");
            return a;
        }catch(JsonException e){throw new InvalidDataException("Expected one JSON development action.",e);}
    }
}

// Bound orchestration (tool iterations and optional focus calls), never
// truncate a generation to meet a guessed answer-token allowance.
public sealed record DevelopmentBudget(int Steps,int AnswerTokens,int FocusTokens,int FocusCalls)
{
    public static DevelopmentBudget For(string operation)=>operation switch{
        DevelopmentOperations.Understand=>new(18,DevelopmentGenerationPolicy.UntilNaturalStop,DevelopmentGenerationPolicy.UntilNaturalStop,2),
        DevelopmentOperations.Architecture=>new(16,DevelopmentGenerationPolicy.UntilNaturalStop,DevelopmentGenerationPolicy.UntilNaturalStop,3),
        DevelopmentOperations.Experience or DevelopmentOperations.Behavior=>new(12,DevelopmentGenerationPolicy.UntilNaturalStop,DevelopmentGenerationPolicy.UntilNaturalStop,2),
        DevelopmentOperations.Implement=>new(48,DevelopmentGenerationPolicy.UntilNaturalStop,DevelopmentGenerationPolicy.UntilNaturalStop,4),
        _=>throw new ArgumentException("Unknown operation.")
    };
}
