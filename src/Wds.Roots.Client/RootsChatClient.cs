// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
namespace Wds.Roots.Client;

/// <summary>Connect an application to its existing local Roots node.
/// Never starts engines, holds peer keys, or connects to remote model servers.</summary>
public sealed class RootsChatClient
{
    readonly string tokenPath;
    public Uri Endpoint { get; }

    internal RootsChatClient(int slot, string root)
    {
        if(slot is <1 or >9)throw new ArgumentOutOfRangeException(nameof(slot));
        Endpoint=new Uri(FormattableString.Invariant($"http://127.0.0.1:{8224+(slot-1)*100}/api/tree/v1/lotus/axon/chat"));
        tokenPath=Path.Combine(root,"translation-token.txt");
    }

    public static RootsChatClient ForLocalNode()
    {
        string? value=Environment.GetEnvironmentVariable("ROOTS_LOTUS_INSTANCE");
        int slot=1;
        if(!string.IsNullOrEmpty(value)&&(!int.TryParse(value,out slot)||slot is <1 or >9))
            throw new ArgumentException("Roots node slot must be 1–9.");
        string local=Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        if(string.IsNullOrEmpty(local))throw new InvalidOperationException("Missing local application data directory.");
        string root=Path.Combine(local,"Roots");
        if(slot!=1)root=Path.Combine(root,"Nodes",slot.ToString(System.Globalization.CultureInfo.InvariantCulture));
        return new(slot,root);
    }

    public HttpClient CreateHttpClient()=>CreateHttpClient(new HttpClientHandler{
        UseProxy=false,AllowAutoRedirect=false,UseCookies=false
    });

    internal HttpClient CreateHttpClient(HttpMessageHandler transport)=>new(new ChatHandler(this,transport));

    sealed class ChatHandler(RootsChatClient owner,HttpMessageHandler transport):DelegatingHandler(transport)
    {
        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request,CancellationToken cancellationToken)
        {
            if(request.Method!=HttpMethod.Post||request.RequestUri!=owner.Endpoint||request.Content==null)
                throw new InvalidOperationException("Roots chat client only accepts POST to its local Axon chat endpoint.");
            if(request.Headers.Contains("Origin")||request.Headers.Contains("Referer"))
                throw new InvalidOperationException("Browser-originated requests are not supported.");
            string token;
            try{token=(await File.ReadAllTextAsync(owner.tokenPath,cancellationToken).ConfigureAwait(false)).Trim();}
            catch(IOException e){throw new IOException("Roots local credential unavailable. Start the Roots resident service first.",e);}
            if(string.IsNullOrWhiteSpace(token)||token.Any(char.IsControl))
                throw new InvalidDataException("Invalid Roots local credential.");
            // The application's model API key belongs to the old provider, not Roots.
            request.Headers.Authorization=null;
            request.Headers.Remove("X-SixStars-Token");
            request.Headers.Add("X-SixStars-Token",token);
            return await base.SendAsync(request,cancellationToken).ConfigureAwait(false);
        }
    }
}
