// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
namespace Wds.Roots.Api.Lotus;

// Only a selected, read-only design operation may be delegated in this
// version. Owner chooses exact files, not folders, and explicitly consents
// to sharing the objective and these source excerpts with the named peer.
public sealed record DevelopmentOperationGrant(string Operation,string Peer,string[] EvidenceFiles)
{
    public static void ValidateAll(DevelopmentOperationGrant[] grants)
    {
        if(grants.Length>3||grants.Any(g=>g==null||g.Operation is not
            (DevelopmentOperations.Architecture or DevelopmentOperations.Experience or DevelopmentOperations.Behavior)||
            !PoeticCache.IsDigest(g.Peer)||g.Peer==PoeticCache.EmptyDigest||
            g.EvidenceFiles is not {Length:>=1 and <=4}||
            g.EvidenceFiles.Any(p=>string.IsNullOrWhiteSpace(p)||p.Length>512)||
            g.EvidenceFiles.Distinct(StringComparer.Ordinal).Count()!=g.EvidenceFiles.Length)||
            grants.Select(g=>g.Operation).Distinct(StringComparer.Ordinal).Count()!=grants.Length)
            throw new ArgumentException("Grant at most one private worker per design operation and exact evidence files.");
    }
}
public sealed record DevelopmentOperationCursor(string Operation,int NextStep,int FocusCalls,
    int SuccessfulReads,int ConsecutiveErrors,string Memory,string Observation,
    string? AssistedValidationRevision=null,bool InFlight=false,
    string[]? ExplorationKeys=null,string[]? ReadPaths=null,string? Evidence=null,bool FinishOnly=false);
public sealed record DevelopmentPersistence(int Version,DevelopmentFile[] Baseline,
    DevelopmentFile[] Current,string Revision,int Attempts,int KnowledgeCalls,
    int DocumentationSearches,int ReservedReasoningTokens,int AdvisorCalls,int ValidationAttempts,
    DevelopmentOperationCursor? Cursor=null,string[]? DocumentationSources=null);
public sealed record DevelopmentSavedRequest(DevelopmentRequest Request,string? ValidationProfileDigest);
public sealed record DevelopmentRemoteOperation(string Operation,string Peer,Guid Job,
    string Address,string PromptDigest,DevelopmentFile[] Evidence,string Status,string? Summary=null);
public sealed record DevelopmentApplyRequest(Guid Run,string Revision);
public sealed record DevelopmentApplyFile(string Path,string? Before,string After,string Status);
public sealed record DevelopmentApplyReceipt(Guid Run,string Revision,string Status,
    DevelopmentApplyFile[] Files,DateTimeOffset At,string? Detail=null);
public sealed record DevelopmentApplyPreview(Guid Run,string Revision,string Workspace,
    DevelopmentChange[] Changes,string[] Conflicts,bool ValidationPassed,bool CanApply);
