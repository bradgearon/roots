// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
namespace Wds.Roots.Api.Lotus;

// A native cache is a model/engine-specific numerical representation, not
// portable text. The adapter describes the format and operations that Roots
// may use; the engine owns actual layer dimensions, positions and aliasing.
// No guessed tensor layout may be used to restore an opaque native slot.
public enum IntelligenceCacheTopology { FullAttention, MixedWindowAndGlobal, Opaque }
public enum IntelligenceCacheTransport { ExactSlot, CpuValuePages, CudaPairedPages }

public sealed record IntelligenceCacheLayout(
    string Architecture, IntelligenceCacheTopology Topology,
    IntelligenceCacheTransport Transport, int QuestPages)
{
    public const string Auto="auto", Exact="exact", Paged="paged";
    public bool UsesPages=>Transport!=IntelligenceCacheTransport.ExactSlot;
    public bool MayShareLayerStorage=>Architecture=="gemma4";
    // Initial Gemma adapter delegates full/SWA and shared-layer bookkeeping
    // to llama.cpp. Never enable the Roots sparse kernels for this layout.
    public bool RequiresExactLocalRestore=>Architecture=="gemma4";
    public string Format=>Transport switch {
        IntelligenceCacheTransport.CpuValuePages=>"roots.cpu-v-v1",
        IntelligenceCacheTransport.CudaPairedPages=>"roots.paired-kv-v1",
        _=>"llama.slot-v4"
    };
    public string CompatibilityKey=>$"roots.cache-adapter.v1|{Architecture}|{Topology}|{Format}|quest={QuestPages}|shared={MayShareLayerStorage}";
    public static bool Supports(string? architecture)=>architecture is "llama" or "qwen2" or "qwen3" or "gemma4" or "spark2_5";
    public static bool SupportsSparse(string? architecture)=>architecture is "llama" or "qwen2" or "qwen3";
    public static bool ValidMode(string? mode)=>mode is Auto or Exact or Paged;
    public static IntelligenceCacheLayout Select(string architecture,string mode,int gpuLayers,int questPages)
    {
        if(string.IsNullOrWhiteSpace(architecture)||!ValidMode(mode)||gpuLayers is not (0 or 99)||
            questPages!=0&&questPages is <2 or >256)
            throw new ArgumentException("Unsupported native cache adapter configuration.");
        bool sparse=mode==Paged||mode==Auto&&SupportsSparse(architecture);
        if(sparse&&!SupportsSparse(architecture))
            throw new InvalidOperationException("This architecture requires exact native slots; sparse paging is not supported.");
        return new(architecture,architecture=="gemma4"?IntelligenceCacheTopology.MixedWindowAndGlobal:SupportsSparse(architecture)?IntelligenceCacheTopology.FullAttention:IntelligenceCacheTopology.Opaque,
            sparse?(gpuLayers!=0?IntelligenceCacheTransport.CudaPairedPages:IntelligenceCacheTransport.CpuValuePages):IntelligenceCacheTransport.ExactSlot,
            sparse?questPages:0);
    }
    // Manual legacy Poetic experiments may use Quest without transporting
    // individual pages on full-attention models. Preserve that behavior.
    public static IntelligenceCacheLayout FromProvider(string architecture,PoeticProvider settings)
    {
        var layout=Select(architecture,settings.PagedValues?Paged:Exact,settings.GpuLayers,settings.QuestPages);
        if(!SupportsSparse(architecture)&&(settings.QuestPages!=0||settings.RetainPages))
            throw new InvalidOperationException("This cache architecture requires exact slots, zero Quest pages and no page retention.");
        return layout with{QuestPages=settings.QuestPages};
    }
    public PoeticProvider Configure(string engine,string model,int gpuLayers,bool retainPages)=>
        new(engine,model,gpuLayers,QuestPages,UsesPages,UsesPages&&retainPages,1);
    public string FlashAttention(bool patchedEngine)=>Architecture=="gemma4"?"auto":
        Transport==IntelligenceCacheTransport.CudaPairedPages?"on":patchedEngine?"off":"auto";
}
