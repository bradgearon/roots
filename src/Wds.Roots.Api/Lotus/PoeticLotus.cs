// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Text.Json;

namespace Wds.Roots.Api.Lotus;

public sealed record PoeticProvider(string EnginePath,string ModelPath,int GpuLayers=99,int QuestPages=16,bool PagedValues=true,bool RetainPages=false,int PagingSchema=0)
{
    public static string DirectoryPath=>Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
        "Roots","Lotuses","Poetic");
    public static string SettingsPath=>Path.Combine(DirectoryPath,"provider.json");
    static readonly JsonSerializerOptions Json=new(JsonSerializerDefaults.Web){WriteIndented=true};
    public void Validate()
    {
        if(string.IsNullOrWhiteSpace(EnginePath)||string.IsNullOrWhiteSpace(ModelPath)||
            !Path.IsPathFullyQualified(EnginePath)||!Path.IsPathFullyQualified(ModelPath)||
            !string.Equals(Path.GetFileName(EnginePath),OperatingSystem.IsWindows()?"llama-server.exe":"llama-server",StringComparison.OrdinalIgnoreCase)||
            !string.Equals(Path.GetExtension(ModelPath),".gguf",StringComparison.OrdinalIgnoreCase)||
            GpuLayers is not (0 or 99)||(QuestPages!=0&&(QuestPages is <2 or >256))||!File.Exists(EnginePath)||!File.Exists(ModelPath))
            throw new ArgumentException("Select a trusted local llama-server and GGUF, and CPU or GPU execution.");
    }
    public static void EnsurePrivate(string directory)
    {
        Directory.CreateDirectory(directory);
        if(!OperatingSystem.IsWindows())File.SetUnixFileMode(directory,UnixFileMode.UserRead|UnixFileMode.UserWrite|UnixFileMode.UserExecute);
    }
    public static PoeticProvider Read()
    {
        if(!File.Exists(SettingsPath)||new FileInfo(SettingsPath).Length>8192)
            throw new InvalidOperationException("Choose the local Poetic Lotus engine and GGUF in the desktop UI first.");
        var value=JsonSerializer.Deserialize<PoeticProvider>(File.ReadAllText(SettingsPath),Json)
            ??throw new InvalidDataException("Poetic provider settings.");
        // v3 forced CPU when page mode was enabled. Upgrade that old
        // setting to CUDA; a newly saved explicit CPU choice stays intact.
        if(value.PagingSchema==0&&value.PagedValues&&value.GpuLayers==0)
            value=value with{GpuLayers=99,QuestPages=value.QuestPages==0?16:value.QuestPages};
        value.Validate();return value;
    }
    // Only the local desktop UI writes model/executable paths. No Mesh or
    // browser operation can specify an executable, path or process arguments.
    public void Save(){Validate();EnsurePrivate(DirectoryPath);Atomic(SettingsPath,this with{PagingSchema=1});}
    public static void Atomic<T>(string path,T value)
    {
        string tmp=path+"."+Guid.NewGuid().ToString("N")+".tmp";
        try{
            using(var f=new FileStream(tmp,FileMode.CreateNew,FileAccess.Write,FileShare.None)){
                JsonSerializer.Serialize(f,value,Json);f.Flush(true);
            }
            if(!OperatingSystem.IsWindows())File.SetUnixFileMode(tmp,UnixFileMode.UserRead|UnixFileMode.UserWrite);
            File.Move(tmp,path,true);
        }finally{if(File.Exists(tmp))File.Delete(tmp);}
    }
}
public sealed record PoeticPrepare(string? ArmPeer);
public sealed record PoeticRunRequest(Guid Run,string Title,string Notes,string Peer,int OptionalContextPercent=70)
{
    public void Validate()
    {
        if(Run==Guid.Empty||string.IsNullOrWhiteSpace(Title)||Title.Length>160||
            string.IsNullOrWhiteSpace(Notes)||Notes.Length>6000||Notes.Contains('\0')||OptionalContextPercent is <0 or >100||
            !PoeticCache.IsDigest(Peer)||Peer==PoeticCache.EmptyDigest)
            throw new ArgumentException("Specify a title, up to 6000 characters of shared notes and one bound private peer.");
    }
}
public sealed record PoeticMetrics(int CachedTokens,int PromptTokens,int GeneratedTokens,double PromptMs,double GenerationMs,long QuestEvents=0,int QuestSelectedPages=0,int QuestEligiblePages=0,
    long GpuPageUploads=0,long GpuPageHits=0,long GpuPageEvictions=0,long GpuPoolBytes=0,long PredictedPages=0,long PredictionHits=0);
public sealed record PoeticContextReport(bool Scored,int Active,int Folded,int ActiveCharacters,PoeticImportance[] Importance);
public sealed record PoeticEvent(string Stage,string Message,PoeticTransfer? Transfer=null,PoeticMetrics? Metrics=null,string? Text=null,PoeticContextReport? Context=null,PoeticPageStats? PageStats=null);
public sealed record PoeticResult(Guid Run,string Title,string Peer,string Profile,string Stage,string FirstHalf,string SecondHalf,
    PoeticTransfer? Initial,PoeticTransfer? Delta,PoeticMetrics? LocalMetrics,PoeticMetrics? RemoteMetrics,
    string Reason,DateTimeOffset Updated,PoeticPageStats? InitialPages=null,PoeticPageStats? FinalPages=null);

// Separate from captured Tree/public knowledge. Durable local owner journal;
// no automatic publishing and no state files in the retained record.
public sealed class PoeticJournal
{
    public static string RunDirectory(Guid run)=>Path.Combine(PoeticProvider.DirectoryPath,"runs",run.ToString("N"));
    readonly string path;readonly string journal;readonly JsonSerializerOptions json=new(JsonSerializerDefaults.Web);
    public PoeticResult Result {get;private set;}
    public PoeticJournal(PoeticRunRequest request,string profile)
    {
        request.Validate();string directory=RunDirectory(request.Run);
        PoeticProvider.EnsurePrivate(PoeticProvider.DirectoryPath);
        PoeticProvider.EnsurePrivate(Path.GetDirectoryName(directory)!);
        PoeticProvider.EnsurePrivate(directory);
        // A run ID is one attempt; never silently replay a generation.
        string input=Path.Combine(directory,"objective.json");
        using(var f=new FileStream(input,FileMode.CreateNew,FileAccess.Write,FileShare.None)){
            JsonSerializer.Serialize(f,request,json);f.Flush(true);
        }
        path=Path.Combine(directory,"checkpoint.json");journal=Path.Combine(directory,"journal.jsonl");
        Result=new(request.Run,request.Title,request.Peer,profile,"Created","","",null,null,null,null,"",DateTimeOffset.UtcNow);
        Record(new("Created","Immutable shared notes and selected Axon retained locally."));
    }
    public void Record(PoeticEvent e)
    {
        // One writer per run. Atomic checkpoint first; append chronological
        // metadata/visible work second. If interrupted, checkpoint remains.
        Result=Result with{
            Stage=e.Stage,Updated=DateTimeOffset.UtcNow,
            InitialPages=e.PageStats?.Revision==1?e.PageStats:Result.InitialPages,
            FinalPages=e.PageStats?.Revision==2?e.PageStats:Result.FinalPages,
            Initial=e.Transfer?.Revision==1?e.Transfer:Result.Initial,
            Delta=e.Transfer?.Revision==2?e.Transfer:Result.Delta,
            FirstHalf=e.Stage=="OpeningWritten"?e.Text??"":Result.FirstHalf,
            SecondHalf=e.Stage=="ContinuationWritten"?e.Text??"":Result.SecondHalf,
            LocalMetrics=e.Stage=="OpeningWritten"?e.Metrics:Result.LocalMetrics,
            RemoteMetrics=e.Stage=="ContinuationWritten"?e.Metrics:Result.RemoteMetrics,
            Reason=e.Stage is "Blocked" or "Interrupted" or "Unqualified"?e.Message:""
        };
        PoeticProvider.Atomic(path,Result);
        byte[] bytes=JsonSerializer.SerializeToUtf8Bytes(new {at=Result.Updated,eventData=e},json);
        using var f=new FileStream(journal,FileMode.Append,FileAccess.Write,FileShare.Read);
        f.Write(bytes);f.WriteByte((byte)'\n');f.Flush(true);
    }
}
