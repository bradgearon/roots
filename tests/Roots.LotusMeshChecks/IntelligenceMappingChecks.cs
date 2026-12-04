using System.Text;
using Wds.Roots.Api.Lotus;
using Wds.Roots.Host;

internal static class IntelligenceMappingChecks
{
    static void Check(bool condition,string message){if(!condition)throw new Exception(message);}
    static void Gguf(string path,string architecture)
    {
        using var writer=new BinaryWriter(File.Create(path),Encoding.UTF8);
        writer.Write(0x46554747u);writer.Write(3u);writer.Write(0ul);writer.Write(1ul);
        void Text(string text){var b=Encoding.UTF8.GetBytes(text);writer.Write((ulong)b.Length);writer.Write(b);}
        Text("general.architecture");writer.Write(8u);Text(architecture);
        writer.Write(new byte[1024]);
    }
    internal static void Run()
    {
        string root=Path.Combine(Path.GetTempPath(),"roots-intelligence-map-"+Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try{
            var defaults=IntelligenceMappings.Defaults();
            Check(defaults.Resolve(IntelligenceNeeds.Cognitive)?.Backend==IntelligenceModelMapping.Native,
                "Cognitive tasks default to the native KV engine.");
            Check(defaults.Resolve(IntelligenceNeeds.NativeState)==defaults.Resolve(IntelligenceNeeds.Cognitive),
                "Default native-state worker uses the same configured model.");
            Check(defaults.Resolve(IntelligenceNeeds.Chat)?.Backend==IntelligenceModelMapping.Resident,
                "Application chat defaults to the resident provider, not native checkpoint state.");
            Check(defaults.Resolve(IntelligenceNeeds.Transcription)?.Backend==IntelligenceModelMapping.ResidentWhisper&&
                defaults.Resolve(IntelligenceNeeds.Speech)?.Backend==IntelligenceModelMapping.ResidentTts&&
                defaults.Resolve(IntelligenceNeeds.VoiceClone)?.Backend==IntelligenceModelMapping.ResidentTts,
                "Speech capabilities map to the independent resident engines.");
            Check(defaults.Resolve("unmapped.need")==null,"No arbitrary provider for unmapped needs.");
            var engine=Path.Combine(root,OperatingSystem.IsWindows()?"llama-server.exe":"llama-server");
            File.WriteAllText(engine,"fixture, must not execute");
            File.WriteAllText(Path.Combine(root,"llama.dll"),"fixture");
            File.WriteAllText(Path.Combine(root,"ggml-cuda.dll"),"fixture");
            string first=Path.Combine(root,"first.gguf"),second=Path.Combine(root,"second.gguf"),incompatible=Path.Combine(root,"incompatible.gguf");
            Gguf(first,"qwen3");Gguf(second,"llama");Gguf(incompatible,"gemma4");
            var one=defaults with{Models=new(defaults.Models)};
            one.Models["native"]=new(IntelligenceModelMapping.Native,engine,first);
            var two=IntelligenceMappings.Defaults();
            two.Models["native"]=new(IntelligenceModelMapping.Native,engine,second);
            string p1=Path.Combine(root,"node1","intelligence-models.json"),p2=Path.Combine(root,"node2","intelligence-models.json");
            one.Save(p1);two.Save(p2);
            var selection1=CognitiveNativeProvider.Resolve(IntelligenceMappings.Read(p1).Resolve(IntelligenceNeeds.Cognitive));
            var selection2=CognitiveNativeProvider.Resolve(IntelligenceMappings.Read(p2).Resolve(IntelligenceNeeds.NativeState));
            Check(selection1.Settings?.ModelPath==first&&selection1.Settings.PagedValues&&selection1.Settings.GpuLayers==99,
                "Main node resolves configured model for custom GPU KV execution.");
            Check(selection2.Settings?.ModelPath==second,"Second node resolves its own mapping, not another node's paths.");
            var invalid=CognitiveNativeProvider.Resolve(new IntelligenceModelMapping(IntelligenceModelMapping.Native,engine,incompatible));
            Check(invalid.Settings==null&&invalid.Block=="lotus_experimental_model_missing","Incompatible explicit model is not silently substituted.");
            var missing=CognitiveNativeProvider.Resolve(new IntelligenceModelMapping(IntelligenceModelMapping.Native,engine,Path.Combine(root,"missing.gguf")));
            Check(missing.Settings==null&&missing.Block=="lotus_experimental_model_missing","Missing explicit model is not silently substituted.");
            two.Needs[IntelligenceNeeds.NativeState]="six-stars";
            bool denied=false;try{two.Validate();}catch(ArgumentException){denied=true;}
            Check(denied,"Ordinary resident inference cannot fulfill native checkpoint needs.");
            Check(PoeticBackend.CognitiveGenerationBudget(100)==3995&&PoeticBackend.CognitiveGenerationBudget(3000)==1095,
                "Cognitive generation is not capped at 320 tokens.");
            Check(PoeticBackend.CognitiveGenerationBudget(PoeticBackend.CognitivePromptLimit)==1,
                "Generation respects actual available native context.");
            Check(CognitiveExecutionDiagnostic.Describe(new InvalidOperationException("Paging requires the patched engine. Rebuild with build-poetic-quest.cmd.")).Contains("build-poetic-quest.cmd"),"Known engine failure remains actionable.");
            string privateText="private prompt "+new string('a',64);
            Check(!CognitiveExecutionDiagnostic.Describe(new InvalidOperationException(privateText)).Contains("private prompt"),"Unknown exception details stay local.");
            Check(!CognitiveExecutionDiagnostic.Redact(privateText).Contains(new string('a',64)),"Credential-shaped text is redacted from local report.");
            Console.WriteLine("Independent intelligence model mappings, native eligibility and full-context generation budget passed.");
        }finally{Directory.Delete(root,true);}
    }
}
