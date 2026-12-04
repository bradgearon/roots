// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Text;

namespace Wds.Roots.Api.Lotus;

// Recipes and frames are versioned data, not program paths or executable code.
public sealed record ExpressionCompose(string Recipe,string Frame,string ResourceVersion,string? Target=null)
{
    public void Validate()
    {
        var utf8=new UTF8Encoding(false,true);
        if(Recipe==null||Frame==null||ResourceVersion==null||
            !Recipe.StartsWith("RXR1\n",StringComparison.Ordinal)||!(Frame.StartsWith("RXF1\t",StringComparison.Ordinal)||Frame.StartsWith("RXT1\n",StringComparison.Ordinal))||
            Recipe.Length>32768||Frame.Length>4096||ResourceVersion.Length is <1 or >512||
            utf8.GetByteCount(Recipe)>32768||utf8.GetByteCount(Frame)>4096||utf8.GetByteCount(ResourceVersion)>512||
            ResourceVersion.Any(char.IsControl)||
            Target!=null&&(!PoeticCache.IsDigest(Target)||Target==PoeticCache.EmptyDigest))
            throw new ArgumentException("Invalid expression request.");
    }
}
