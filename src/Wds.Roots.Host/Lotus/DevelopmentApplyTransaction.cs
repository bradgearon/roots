// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

// Explicit owner operation, deliberately absent from the model tool catalog.
// A prior transaction receipt (even Pending) prevents blind retry after a crash.
internal static class DevelopmentApplyTransaction
{
    internal static DevelopmentApplyPreview Preview(DevelopmentRequest request,DevelopmentResult result,
        DevelopmentWorkspace workspace,string receiptPath)
    {
        var saved=result.Persistence??throw new InvalidDataException("Run lacks a retained workspace manifest.");
        string revision=workspace.Revision(verify:true);
        var changes=workspace.Changes();
        if(result.Run!=request.Run||revision!=saved.Revision||!changes.SequenceEqual(result.Changes))
            throw new InvalidDataException("Apply manifest does not match the retained result.");
        bool validationPassed=result.Validation?.LastOrDefault() is {} validation&&
            validation.Passed&&validation.Revision==revision&&validation.Profile==request.ValidationProfile;
        var conflicts=workspace.OriginalConflicts();
        bool completed=result.Status=="Completed"&&request.Implement&&
            result.Operations.Contains(DevelopmentOperations.Implement)&&
            result.Operations.All(result.Outcomes.ContainsKey)&&saved.Cursor==null;
        return new(request.Run,revision,workspace.SourcePath,changes,conflicts,validationPassed,
            completed&&changes.Length>0&&conflicts.Length==0&&!File.Exists(receiptPath)&&
            (request.ValidationProfile==null||validationPassed));
    }
    internal static DevelopmentApplyReceipt Apply(DevelopmentApplyRequest approval,DevelopmentRequest request,
        DevelopmentResult result,DevelopmentWorkspace workspace,string receiptPath,CancellationToken ct)
    {
        var preview=Preview(request,result,workspace,receiptPath);
        if(approval.Run!=preview.Run||!PoeticCache.IsDigest(approval.Revision)||
            approval.Revision!=preview.Revision||!preview.CanApply)
            throw new InvalidOperationException("Apply approval is stale, unavailable or conflicts with the original source.");
        ct.ThrowIfCancellationRequested();
        var files=preview.Changes.Select(x=>new DevelopmentApplyFile(x.Path,x.Before,x.After,"Pending")).ToArray();
        var receipt=new DevelopmentApplyReceipt(approval.Run,approval.Revision,"Pending",files,DateTimeOffset.UtcNow);
        void Save(string status,string? detail=null)
        {
            receipt=receipt with{Status=status,At=DateTimeOffset.UtcNow,Detail=detail,Files=files.ToArray()};
            PoeticProvider.Atomic(receiptPath,receipt);
        }
        // Persist intent before any repository mutation.
        Save("Pending");
        int active=-1;
        var applied=new List<int>();
        try{
            for(int i=0;i<files.Length;i++){
                ct.ThrowIfCancellationRequested();
                active=i;files[i]=files[i] with{Status="Applying"};Save("Pending");
                workspace.ApplyOriginal(preview.Changes[i]);
                applied.Add(i);files[i]=files[i] with{Status="Applied"};active=-1;Save("Pending");
            }
            Save("Committed");return receipt;
        }catch(Exception e) when(e is not OutOfMemoryException){
            bool uncertain=false;
            if(active>=0&&!applied.Contains(active)){
                // The filesystem call may have succeeded before its error was
                // observed. Do not undo an unconfirmed write automatically.
                try{
                    bool before=workspace.OriginalMatches(preview.Changes[active],after:false);
                    files[active]=files[active] with{Status=before?"NotApplied":"Uncertain"};
                    uncertain=!before;
                }catch(Exception err) when(err is IOException or UnauthorizedAccessException or ArgumentException or InvalidDataException){
                    files[active]=files[active] with{Status="Uncertain"};uncertain=true;
                }
            }
            foreach(int i in applied.AsEnumerable().Reverse()){
                try{
                    files[i]=files[i] with{Status="RollingBack"};Save("Pending");
                    workspace.ApplyOriginal(preview.Changes[i],rollback:true);
                    files[i]=files[i] with{Status="RolledBack"};Save("Pending");
                }catch(Exception err) when(err is not OutOfMemoryException){
                    uncertain=true;files[i]=files[i] with{Status="RollbackUnconfirmed"};
                    // Continue checking other previously applied files.
                }
            }
            Save(uncertain?"NeedsInspection":"RolledBack",e.GetType().Name+
                ". Original baseline backups and staged source are retained. Inspect receipt before further changes.");
            return receipt;
        }
    }
}
