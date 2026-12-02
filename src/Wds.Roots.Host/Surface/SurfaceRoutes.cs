// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Wds.Roots.Api.LanguageDetection;
using Wds.Roots.Api.Translation;

namespace Wds.Roots.Host;

// Production route registration shared by the gateway and socket integration
// checks. Tests inject a deterministic provider, never an alternate protocol.
internal static class SurfaceRoutes
{
    internal static void Map(WebApplication app,string secret,ITranslationService original,
        ITranslationService parallel,ILanguageDetectionService detector)
    {
        var sockets=new SurfaceSockets();
        app.MapGet("/api/surface/v1/text",(HttpContext context)=>sockets.TextAsync(context,secret,original,detector));
        app.MapGet("/api/axon/v1/surface/text",(HttpContext context)=>sockets.TextParallelAsync(context,secret,parallel));
        app.MapGet("/api/surface/v2/text",(HttpContext context)=>sockets.TextParallelAsync(context,secret,parallel));
        app.MapGet("/api/surface/v1/audio",(HttpContext context)=>sockets.AudioAsync(context,secret));
    }
}
