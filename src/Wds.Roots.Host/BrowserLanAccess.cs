using Microsoft.AspNetCore.Http;

namespace Wds.Roots.Host;

internal static class BrowserLanAccess
{
    public static bool IsPeer(HttpContext context) =>
        context.Request.IsHttps && !context.Request.Headers.ContainsKey("Origin") &&
        context.Connection.RemoteIpAddress is { } remote && context.Connection.LocalIpAddress is { } local &&
        BrowserLanProtocol.OnLink(remote, local);
}
