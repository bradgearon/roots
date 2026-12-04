// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
namespace Wds.Roots.Api.Lotus;

// The llama-server completion endpoint may sample one token at prefill end.
// That token is not part of the retained slot or a Lotus answer.
public static class NativePrefillContract
{
    public const int SampleLimit=1;
    public static bool IsComplete(int promptTokens,int cachedSlotTokens,int sampledTokens)=>
        promptTokens>0&&cachedSlotTokens==promptTokens&&sampledTokens is >=0 and <=SampleLimit;
}
