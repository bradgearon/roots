// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
namespace Wds.Roots.Client;

/// <summary>Speech operations on the application's local Roots node.
/// Transcription submits a complete WAV; synthesis returns the native
/// response stream. No provider address or mesh credential is exposed.</summary>
public sealed class RootsSpeechClient
{
    readonly RootsChatClient node;
    public Uri TranscriptionEndpoint {get;}
    public Uri SynthesisBase {get;}
    internal RootsSpeechClient(RootsChatClient node)
    {
        this.node=node;
        TranscriptionEndpoint=new Uri(node.Endpoint,"speech/transcribe");
        SynthesisBase=new Uri(node.Endpoint,"speech/tts/");
    }
    public static RootsSpeechClient ForLocalNode()=>new(RootsChatClient.ForLocalNode());

    public HttpClient CreateTranscriptionHttpClient()=>CreateTranscriptionHttpClient(RootsChatClient.NewTransport());
    internal HttpClient CreateTranscriptionHttpClient(HttpMessageHandler transport)=>
        node.CreateScopedHttpClient(transport,r=>r.Method==HttpMethod.Post&&r.Content!=null&&
            r.RequestUri?.AbsoluteUri==TranscriptionEndpoint.AbsoluteUri);

    public HttpClient CreateSynthesisHttpClient()=>CreateSynthesisHttpClient(RootsChatClient.NewTransport());
    internal HttpClient CreateSynthesisHttpClient(HttpMessageHandler transport)=>
        node.CreateScopedHttpClient(transport,r=>{
            string? uri=r.RequestUri?.AbsoluteUri;
            return r.Method==HttpMethod.Get&&r.Content==null&&uri==new Uri(SynthesisBase,"health").AbsoluteUri||
                r.Method==HttpMethod.Post&&r.Content!=null&&
                (uri==new Uri(SynthesisBase,"v1/audio/voices").AbsoluteUri||
                 uri==new Uri(SynthesisBase,"v1/audio/speech").AbsoluteUri);
        });
}
