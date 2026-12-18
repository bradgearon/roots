// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
namespace Wds.Roots.Api.Lotus;

// An owner-created persistent grant; never accept a path or scope from a
// mobile/remote start request. Null peer means local-only.
public sealed record DevelopmentWorkspaceGrant(Guid Id,string Label,string Workspace,string[] Scope,
    string? Peer=null,bool Implement=true,string? ValidationProfile=null,bool DiscoverDocumentation=false,
    DevelopmentReasoningOptions? Reasoning=null,bool RetainUnderstandingCache=false,
    DevelopmentOperationGrant[]? OperationGrants=null,bool ParallelDesigns=false)
{
    public void Validate()
    {
        if(Id==Guid.Empty||string.IsNullOrWhiteSpace(Label)||Label.Length>100||Label.Any(char.IsControl)||
            Peer!=null&&(!PoeticCache.IsDigest(Peer)||Peer==PoeticCache.EmptyDigest))
            throw new ArgumentException("Invalid workspace grant.");
        new DevelopmentRequest(Guid.NewGuid(),Workspace,"Workspace grant",Implement,Scope,
            ValidationProfile:ValidationProfile,DiscoverDocumentation:DiscoverDocumentation,Reasoning:Reasoning,
            OperationGrants:OperationGrants,ParallelDesigns:ParallelDesigns,RetainUnderstandingCache:RetainUnderstandingCache).Validate();
        if(Reasoning?.AdvisorPeer!=null)throw new ArgumentException("Workspace grants do not authorize forwarding questions to another peer.");
        if(Peer!=null&&OperationGrants is {Length:>0})throw new ArgumentException("Remote callers cannot forward source to additional design workers via a grant.");
    }
    public DevelopmentRequest Request(Guid run,string objective)=>new(run,Workspace,objective,Implement,Scope,
        ValidationProfile:ValidationProfile,DiscoverDocumentation:DiscoverDocumentation,Reasoning:Reasoning,
        OperationGrants:OperationGrants,ParallelDesigns:ParallelDesigns,RetainUnderstandingCache:RetainUnderstandingCache);
}
public sealed record DevelopmentGrantRemove(Guid Id);
public sealed record DevelopmentGrantStart(Guid Grant,Guid Run,string Objective,
    bool PublishOnCompletion=false,Guid? ParentRun=null);
public sealed record DevelopmentConversationTurn(Guid Run,string Objective,string Status,string? Summary,string? Publication);
public sealed record DevelopmentConversation(Guid Session,DevelopmentConversationTurn[] Turns);
public sealed record DevelopmentGrantView(Guid Id,string Label,bool Implement,bool HasValidation);
public sealed record DevelopmentJobView(Guid Run,Guid Grant,string Status,string[] Operations,
    string[] Completed,int Changes,string? Stage=null,string? Detail=null,
    Guid? Session=null,Guid? ParentRun=null,string? Publication=null);
public sealed record DevelopmentGrantCatalog(DevelopmentGrantView[] Grants,DevelopmentJobView[] Runs);
public sealed record DevelopmentJobRequest(Guid Run);
