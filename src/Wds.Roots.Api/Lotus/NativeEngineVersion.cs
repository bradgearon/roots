// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Text.RegularExpressions;

namespace Wds.Roots.Api.Lotus;

// b11960 introduced semantic version output alongside the build number.
// The build number, not the semantic version, identifies this pinned runtime.
public static class NativeEngineVersion
{
    public const int PinnedBuild=11960;
    public static bool IsPinned(string output)
    {
        if(string.IsNullOrWhiteSpace(output))return false;
        // Match the structured modern version line before considering legacy
        // output; do not accept a tag in an unrelated log or error message.
        var modern=Regex.Match(output,@"(?im)^[ \t]*version[ \t]*:[ \t]*[^\r\n(]+[ \t]+\([ \t]*build[ \t]+(?<build>[0-9]+)[ \t]*,[ \t]*commit[ \t]+[^\r\n)]+\)[ \t]*\r?$");
        if(modern.Success)return modern.Groups["build"].Value==PinnedBuild.ToString(System.Globalization.CultureInfo.InvariantCulture);
        return Regex.IsMatch(output,@"(?im)^[ \t]*(?:version[ \t]*:[ \t]*11960(?:[ \t]+\([0-9a-f]+\))?|(?:version[ \t]*:[ \t]*)?b11960(?:-[0-9a-f]+)?)[ \t]*\r?$");
    }
}
