// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
namespace Wds.Roots.Api.Surface;

public static class SurfaceShortLabel
{
    private static bool Han(char c)=>c is >= '\u3400' and <= '\u9fff' or >= '\uf900' and <= '\ufaff';
    private static bool Cjk(char c)=>Han(c)||c is >= '\u3041' and <= '\u30ff' or >= '\uac00' and <= '\ud7af' or >= '\uff66' and <= '\uff9d';
    public static bool IsCompact(string text)
    {
        var glyphs=text.Where(c=>!char.IsWhiteSpace(c)).ToArray();
        return glyphs.Length is >=1 and <=3&&glyphs.All(Cjk);
    }
    // Han-only strings do not reliably distinguish Chinese from Japanese.
    // Use the selected OCR source profile for optical labels, not for arbitrary
    // UIA text or a mixed Japanese/Chinese recognition configuration.
    public static string? SourceHint(string text,string? profile,bool optical)
    {
        if(!optical||!IsCompact(text)||!text.Where(c=>!char.IsWhiteSpace(c)).All(Han))return null;
        var languages=(profile??"").ToLowerInvariant().Split('+',StringSplitOptions.RemoveEmptyEntries|StringSplitOptions.TrimEntries);
        bool japanese=languages.Any(x=>x is "ja" or "jpn" or "jpn_vert");
        bool mixed=languages.Any(x=>x is "zh" or "chi_sim" or "chi_tra" or "chi_sim_vert" or "chi_tra_vert" or "ko" or "kor" or "kor_vert");
        return japanese&&!mixed?"ja":null;
    }
}
