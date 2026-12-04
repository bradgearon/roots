// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Text.Json;

namespace Wds.Roots.Api.Lotus;

// Stable capability names, shared by local intelligence selectors. A need
// carries the name, not a filesystem path, executable, or model arguments.
public static class IntelligenceNeeds
{
    public const string Cognitive="intelligence.cognitive",NativeState="intelligence.native-state",
        ContextRank="intelligence.context-rank",Chat="intelligence.chat",Translation="language.translate",Speech="speech.synthesize",
        Transcription="speech.transcribe",VoiceClone="speech.voice-clone",Vision="intelligence.vision",
        DevelopmentSpark="intelligence.development.spark",DevelopmentSelector="intelligence.development.selector";
}
public sealed record IntelligenceModelMapping(string Backend,string? EnginePath=null,string? ModelPath=null,
    int GpuLayers=99,int QuestPages=16,bool AllowCpuFallback=true,bool RetainPages=false,string CacheMode=IntelligenceCacheLayout.Auto,string? StateProfile=null)
{
    public const string Native="native-kv",Resident="six-stars-resident",ResidentWhisper="whispercpp-resident",ResidentTts="qwentts-resident";
    public void Validate()
    {
        if(Backend is not (Native or Resident or ResidentWhisper or ResidentTts)||!IntelligenceCacheLayout.ValidMode(CacheMode)||!IntelligenceStateProfile.Valid(StateProfile)||GpuLayers is not (0 or 99)||
            (QuestPages!=0&&QuestPages is <2 or >256))
            throw new ArgumentException("Unsupported local intelligence model configuration.");
        foreach(string? path in new[]{EnginePath,ModelPath})
            if(path!=null&&(path.Length>2048||!Path.IsPathFullyQualified(path)))
                throw new ArgumentException("Intelligence paths must be absolute local paths.");
        if(Backend!=Native&&(EnginePath!=null||ModelPath!=null||StateProfile!=null))
            throw new ArgumentException("Resident Six Stars is a fixed loopback provider.");
    }
}
public sealed record IntelligenceMappings(int Version,Dictionary<string,IntelligenceModelMapping> Models,Dictionary<string,string> Needs)
{
    static readonly JsonSerializerOptions Json=new(JsonSerializerDefaults.Web){WriteIndented=true};
    public static IntelligenceMappings Defaults()=>new(1,new(StringComparer.Ordinal){
        ["native"]=new(IntelligenceModelMapping.Native),
        ["six-stars"]=new(IntelligenceModelMapping.Resident),
        ["six-stars-whisper"]=new(IntelligenceModelMapping.ResidentWhisper),
        ["six-stars-tts"]=new(IntelligenceModelMapping.ResidentTts)
    },new(StringComparer.Ordinal){
        [IntelligenceNeeds.Cognitive]="native",
        [IntelligenceNeeds.NativeState]="native",
        [IntelligenceNeeds.ContextRank]="native",
        [IntelligenceNeeds.Chat]="six-stars",
        [IntelligenceNeeds.Vision]="six-stars",
        [IntelligenceNeeds.Transcription]="six-stars-whisper",
        [IntelligenceNeeds.Speech]="six-stars-tts",
        [IntelligenceNeeds.VoiceClone]="six-stars-tts"
    });
    public void Validate()
    {
        if(Version!=1||Models==null||Needs==null||Models.Count is <1 or >32||Needs.Count is <1 or >32)
            throw new ArgumentException("Invalid intelligence mapping catalog.");
        static bool Name(string value)=>value.Length is >0 and <=96&&value.All(c=>char.IsAsciiLetterOrDigit(c)||c is '.' or '-' or '_');
        foreach(var (id,model) in Models){
            if(!Name(id)||model==null)throw new ArgumentException("Invalid intelligence model ID.");
            model.Validate();
        }
        foreach(var (need,id) in Needs)
            if(!Name(need)||id==null||!Models.ContainsKey(id))throw new ArgumentException("Unknown intelligence model mapping.");
        if(Needs.TryGetValue(IntelligenceNeeds.NativeState,out var worker)&&Models[worker].Backend!=IntelligenceModelMapping.Native)
            throw new ArgumentException("Native-state work requires a native KV model.");
        if(Needs.TryGetValue(IntelligenceNeeds.ContextRank,out var rank)&&
            Needs.TryGetValue(IntelligenceNeeds.Cognitive,out var cognition)&&rank!=cognition)
            throw new ArgumentException("Context ranking currently uses the cognitive model's own lease.");
    }
    public IntelligenceModelMapping? Resolve(string need)=>Needs.TryGetValue(need,out var id)?Models.GetValueOrDefault(id):null;
    public static IntelligenceMappings Read(string path)
    {
        if(!File.Exists(path))return Defaults();
        if(new FileInfo(path).Length>128*1024)throw new InvalidDataException("Intelligence mapping file too large.");
        var value=JsonSerializer.Deserialize<IntelligenceMappings>(File.ReadAllText(path),Json)
            ??throw new InvalidDataException("Invalid intelligence mappings.");
        value.Validate();return value;
    }
    public void Save(string path)
    {
        Validate();PoeticProvider.EnsurePrivate(Path.GetDirectoryName(path)!);PoeticProvider.Atomic(path,this);
    }
}
