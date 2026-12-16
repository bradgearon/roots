using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host.Runtime;

// Host-owned defaults. No UI mapping write and no dependence on a prior
// successful connection to the admin service.
internal static class ProgrammingModel
{
    internal const string DefaultPath=@"R:\models\llm\Laguna-XS-2.1-Q4_K_M.gguf";
    internal static IntelligenceModelMapping Resolve(IntelligenceMappings mappings)
    {
        var saved=mappings.Resolve(IntelligenceNeeds.DevelopmentSpark);
        string model=Environment.GetEnvironmentVariable("ROOTS_LAGUNA_MODEL") is {Length:>0} configured
            ?configured:RootsRuntimeExecutable.IsRoots(saved?.EnginePath)&&!string.IsNullOrWhiteSpace(saved?.ModelPath)
                ?saved.ModelPath:DefaultPath;
        model=Path.GetFullPath(model);
        if(!File.Exists(model))throw new FileNotFoundException("Programming model not found. Set ROOTS_LAGUNA_MODEL to an installed GGUF.",model);
        return new(IntelligenceModelMapping.Native,RootsRuntimeExecutable.Resolve(),model,99,0,
            CacheMode:IntelligenceCacheLayout.Exact);
    }
}
