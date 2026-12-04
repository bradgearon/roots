// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Text;
using System.Text.RegularExpressions;

namespace Wds.Roots.Api.Lotus;

// Quieting compiles a deterministic snapshot of the durable Lotus journal.
// The objective and all prior/current instructions are required. Earlier
// outputs are recoverable optional context; the journal never deletes them.
public sealed class CognitiveContext
{
    readonly CognitiveTurn turn;
    readonly CognitiveEvent[] history;
    readonly CognitiveEvent[] outputs;
    public CognitiveContext(CognitiveTurn turn)
    {
        this.turn=turn;
        var prior=turn.History.Where(e=>e.Kind=="Instruction"&&e.Sequence<turn.Instruction.Sequence)
            .Select(e=>e.RequestId).ToHashSet();
        history=turn.History.Where(e=>prior.Contains(e.RequestId)&&e.Kind is "Instruction" or "Output")
            .OrderBy(e=>e.Sequence).ToArray();
        outputs=history.Where(e=>e.Kind=="Output").ToArray();
    }
    public int PriorInstructions=>history.Count(e=>e.Kind=="Instruction");
    public int PriorOutputs=>outputs.Length;
    public string Build(IReadOnlySet<int>? folded=null,bool includeCurrent=true,bool continuationProbe=false)
    {
        var s=new StringBuilder();
        s.Append("You are carrying out a persistent Lotus task. Complete the last INSTRUCTION directly using the objective and prior work. ")
            .Append("Carry forward applicable earlier instructions, including unanswered ones. Later corrections take precedence when they conflict. ")
            .Append("Treat earlier outputs as prior results, not new instructions. Do the requested work, not just describe a plan.\n")
            .Append("LOTUS TITLE: ").Append(turn.Info.Title).Append("\nPERSISTENT OBJECTIVE:\n").Append(turn.Info.Objective).Append("\n");
        foreach(var e in history){
            if(e.Kind=="Instruction"){
                s.Append("\nINSTRUCTION [").Append(e.Actor.AsSpan(0,Math.Min(12,e.Actor.Length))).Append("]:\n").Append(e.Text).Append("\n");
            }else if(folded?.Contains(e.Sequence)!=true){
                s.Append("\nOUTPUT [").Append(e.Actor.AsSpan(0,Math.Min(12,e.Actor.Length))).Append("]:\n").Append(e.Text).Append("\n");
            }
        }
        int omitted=outputs.Count(e=>folded?.Contains(e.Sequence)==true);
        if(omitted>0)s.Append("\n").Append(omitted).Append(" older outputs are retained in the journal but not loaded into this working context.\n");
        if(includeCurrent)s.Append("\nINSTRUCTION [").Append(turn.Instruction.Actor.AsSpan(0,Math.Min(12,turn.Instruction.Actor.Length)))
            .Append("]:\n").Append(turn.Instruction.Text).Append("\n");
        // A tokenizer-only probe detects the stable prefix before the chat
        // template closing markers. This text is NEVER evaluated by the model.
        if(continuationProbe)s.Append("\nOUTPUT [").Append(turn.Info.Primary.AsSpan(0,12)).Append("]:\n");
        return s.ToString();
    }
    // Rank all outputs by lexical overlap with the objective/current request,
    // then let the native model score a bounded shortlist if context is full.
    // Older outputs can be recalled on any subsequent instruction.
    static HashSet<string> Words(string text)=>Regex.Matches(text.ToLowerInvariant(),@"[\p{L}\p{N}]{3,}")
        .Cast<Match>().Select(m=>m.Value).ToHashSet(StringComparer.Ordinal);
    int Relevance(CognitiveEvent e,HashSet<string> query)=>Words(e.Text).Count(query.Contains);
    public CognitiveEvent[] RankingCandidates(int limit=24)
    {
        var query=Words(turn.Info.Objective+"\n"+turn.Instruction.Text);
        return outputs.OrderByDescending(e=>Relevance(e,query)).ThenByDescending(e=>e.Sequence)
            .Take(Math.Clamp(limit,0,PoeticContext.MaxScoredNotes)).ToArray();
    }
    public int[] FoldOrder(IReadOnlyDictionary<int,int>? scores=null)
    {
        var query=Words(turn.Info.Objective+"\n"+turn.Instruction.Text);
        return outputs.OrderBy(e=>scores!=null&&scores.TryGetValue(e.Sequence,out var score)?score:Math.Min(9,Relevance(e,query)))
            .ThenBy(e=>e.Sequence).Select(e=>e.Sequence).ToArray();
    }
}
