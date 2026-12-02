// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Text.Json;
using Wds.Roots.Api.Surface;

namespace Wds.Roots.Speech;

internal sealed record VoicePreset(string Actor,string VoiceId,string Reference,string ReferenceText)
{
    public static VoicePreset Load(string root,string selection,string? id,string? reference,string? referenceText)
    {
        if(selection=="astral"&&!string.IsNullOrWhiteSpace(id))
            return Validate(new("astral-stream",id,reference??"",referenceText??""));
        if(selection is "elusiaa" or "astral"){
            // Referenced project content is copied beside the built application.
            // Never require a developer checkout at runtime.
            // Six Stars' default Astral Sun voice template borrows Benaveil;
            // the actor identity stays astral-stream.
            string profileName=selection=="astral"?"benaveil":"elusiaa";
            string profilePath=SpeechSetup.RequireFile(Path.Combine(root,"Content","Stars",profileName+".json"),
                profileName+" voice profile","Rebuild with build-speech.cmd or select an existing registered voice with --voice default --voice-id ID.");
            using var profile=JsonDocument.Parse(File.ReadAllText(profilePath));
            var p=profile.RootElement;
            string actor=selection=="astral"?"astral-stream":p.GetProperty("actorId").GetString()!;
            string clone=p.GetProperty("voiceCloneAudioFile").GetString()!;
            return Validate(new(actor,id??p.GetProperty("voiceId").GetString()!,
                reference??(id==null?Path.Combine(root,"Content","VoiceClones",clone):""),
                referenceText??(id==null&&p.TryGetProperty("voiceCloneRefText",out var refText)?refText.GetString()??"":"")));
        }
        if(selection=="default"&&!string.IsNullOrWhiteSpace(id))
            return Validate(new("Default",id,reference??"",referenceText??""));
        throw new ArgumentException("Choose elusiaa, astral, or default with an existing --voice-id.");
    }
    public static VoicePreset? TryNeuralPreset(string selection){
        try{
            string? id=selection=="astral"?Environment.GetEnvironmentVariable("ROOTS_ASTRAL_VOICE_ID"):null;
            return Load(AppContext.BaseDirectory,selection,string.IsNullOrWhiteSpace(id)?null:id,null,null);
        }catch(Exception ex){
            Console.Error.WriteLine($"Neural voice preset {selection} unavailable ({ex.GetType().Name}); retaining configured fallback.");
            return null;
        }
    }
    public static VoicePreset Select(VoicePreset? ready,VoiceReading? reading,VoicePreset? astral,VoicePreset? elusiaa,VoicePreset fallback)=>
        ready??(reading?.Presentation switch{
            VoicePresentation.Male=>astral,
            VoicePresentation.Female=>elusiaa,
            _=>null
        })??fallback;
    private static VoicePreset Validate(VoicePreset p){
        if(string.IsNullOrWhiteSpace(p.VoiceId)||p.VoiceId.Length>128)
            throw new SpeechSetupException("A valid registered voice ID is required.");
        if(p.Reference.Length!=0)SpeechSetup.RequireFile(p.Reference,"Voice reference WAV",
            "Supply --voice-reference with an existing WAV, or use a voice ID already registered with your local TTS service.");
        return p;
    }
}
