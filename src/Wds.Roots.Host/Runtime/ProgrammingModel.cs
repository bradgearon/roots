using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host.Runtime;

// Programming uses the native RAX process, not the experimental llama slot
// provider. Its GPU-layer count is a native launch argument, not the legacy
// mapping's binary CPU(0)/GPU(99) selector.
internal sealed record ProgrammingModel(string HostPath,string ModelPath)
{
    internal const string DefaultPath=@"R:\models\llm\Laguna-XS-2.1-Q4_K_M.gguf";
    internal static ProgrammingModel Resolve(IntelligenceMappings mappings)
    {
        var saved=mappings.Resolve(IntelligenceNeeds.DevelopmentSpark);
        string model=Environment.GetEnvironmentVariable("ROOTS_LAGUNA_MODEL") is {Length:>0} configured
            ?configured:(RootsRuntimeExecutable.IsRoots(saved?.EnginePath)||RootsRaxPipeProcess.IsHost(saved?.EnginePath))&&
                !string.IsNullOrWhiteSpace(saved?.ModelPath)?saved.ModelPath:DefaultPath;
        model=Path.GetFullPath(model);
        if(!File.Exists(model))throw new FileNotFoundException("Programming model not found. Set ROOTS_LAGUNA_MODEL to an installed GGUF.",model);
        if(!Path.GetExtension(model).Equals(".gguf",StringComparison.OrdinalIgnoreCase))
            throw new ArgumentException("Programming requires a local GGUF.");
        return new(RootsRaxPipeProcess.ResolveHost(),model);
    }

    // Metadata only for the existing exclusive local Lotus lease. Never
    // passed to CognitiveNativeProvider, PoeticPrepared.PrepareAsync, or
    // PoeticBackend. The actual RAX worker owns its cache and placement.
    internal PoeticPrepared LeaseMetadata()
    {
        var settings=new PoeticProvider(HostPath,ModelPath,99,0,false);
        var cache=new IntelligenceCacheLayout("rax-native",IntelligenceCacheTopology.Opaque,
            IntelligenceCacheTransport.ExactSlot,0);
        string identity=Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(
            System.Text.Encoding.UTF8.GetBytes("roots.rax.local-lease.v1"))).ToLowerInvariant();
        return new(settings,identity,new FileInfo(ModelPath).Length,cache);
    }
}
