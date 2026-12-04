// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Security.Cryptography;
using System.Text;

namespace Wds.Roots.Api.Lotus;

// The operator declares a shared deployment identity only for raw state
// exchange. This is NOT a hash or validation of the executable/model files.
// Changing weights, engine build or layout requires a new declaration.
public static class IntelligenceStateProfile
{
    public static bool Valid(string? id)=>id==null||
        id.Length is >0 and <=128&&id.All(c=>char.IsAsciiLetterOrDigit(c)||c is '.' or '-' or '_');
    public static bool CanShare(PoeticProvider provider,IntelligenceCacheLayout cache)=>
        provider.StateProfile!=null&&Valid(provider.StateProfile)&&IntelligenceCacheLayout.Supports(cache.Architecture);
    public static string Create(PoeticProvider provider,IntelligenceCacheLayout cache)
    {
        if(!Valid(provider.StateProfile))throw new ArgumentException("Invalid shared state profile.");
        string id=provider.StateProfile??"local-only";
        // Use the same profile on different machines even if paths differ.
        // Match the state ABI/policy, not asset filenames or their bytes.
        string descriptor=$"roots.declared-native-state.v1|{id}|{cache.CompatibilityKey}|4096|1-slot|f16-f16|no-shift|no-spec|1-checkpoint|ngl={provider.GpuLayers}";
        return Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(descriptor))).ToLowerInvariant();
    }
}
