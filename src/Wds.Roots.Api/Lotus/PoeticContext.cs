// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Text.Json;

namespace Wds.Roots.Api.Lotus;

// Quieting compiles an immutable source into a recoverable working context.
// Required notes are never dropped by the scorer. Scores describe relevance
// to the active query, not token attention or model-internal feature weights.
public sealed record PoeticNote(int Id,string Text,bool Optional);
public sealed record PoeticImportance(int Id,int Score,bool Optional,bool Active);
public sealed record PoeticContextPlan(PoeticNote[] Notes,PoeticImportance[] Importance,bool Scored)
{
    public string ActiveText=>string.Join("\n",Notes.Where(n=>Importance[n.Id].Active).Select(n=>n.Text));
    public int FoldedCount=>Importance.Count(x=>!x.Active);
    public string ReactivatedText(PoeticContextPlan prior)=>string.Join("\n",
        Notes.Where(n=>Importance[n.Id].Active&&!prior.Importance[n.Id].Active).Select(n=>n.Text));
}
public static class PoeticContext
{
    public const int MaxScoredNotes=32;
    public static PoeticNote[] Parse(string notes)=>notes.Split('\n')
        .Select(x=>x.Trim()).Where(x=>x.Length>0)
        .Select((x,i)=>new PoeticNote(i,x.StartsWith("? ",StringComparison.Ordinal)?x[2..].Trim():x,
            x.StartsWith("? ",StringComparison.Ordinal)&&x.Length>2)).ToArray();

    public static int[]? ReadScores(string text,int count)
    {
        if(count is <1 or >MaxScoredNotes||text.Length>2048)return null;
        try{
            var scores=JsonSerializer.Deserialize<int[]>(text);
            return scores!=null&&scores.Length==count&&scores.All(s=>s is >=0 and <=9)?scores:null;
        }catch(JsonException){return null;}
    }

    public static PoeticContextPlan Initial(PoeticNote[] notes,int[]? scores,int optionalPercent)
    {
        if(optionalPercent is <0 or >100)throw new ArgumentOutOfRangeException(nameof(optionalPercent));
        bool valid=Valid(notes,scores);
        var active=new bool[notes.Length];
        for(int i=0;i<notes.Length;i++)active[i]=!notes[i].Optional||!valid||optionalPercent==100;
        if(valid&&optionalPercent<100){
            var optional=notes.Where(n=>n.Optional).OrderByDescending(n=>scores![n.Id]).ThenBy(n=>n.Id).ToArray();
            long budget=(long)Math.Ceiling(optional.Sum(n=>(long)n.Text.Length)*optionalPercent/100.0);
            foreach(var n in optional){
                if(n.Text.Length<=budget){active[n.Id]=true;budget-=n.Text.Length;}
            }
        }
        return Plan(notes,valid?scores:null,active);
    }

    // The first checkpoint is immutable. New query relevance can reactivate
    // folded notes only by appending them in revision 2, never by pretending
    // that changing earlier text preserves its downstream KV tensors.
    public static PoeticContextPlan Reactivate(PoeticContextPlan prior,int[]? scores)
    {
        var notes=prior.Notes;bool valid=Valid(notes,scores);
        bool[] active=prior.Importance.Select(x=>x.Active||!valid||scores![x.Id]>=7).ToArray();
        return Plan(notes,valid?scores:null,active);
    }

    static bool Valid(PoeticNote[] notes,int[]? scores)=>scores!=null&&notes.Length<=MaxScoredNotes&&
        scores.Length==notes.Length&&scores.All(s=>s is >=0 and <=9);
    static PoeticContextPlan Plan(PoeticNote[] notes,int[]? scores,bool[] active)=>
        new(notes,notes.Select(n=>new PoeticImportance(n.Id,scores?[n.Id]??-1,n.Optional,active[n.Id])).ToArray(),scores!=null);
}
