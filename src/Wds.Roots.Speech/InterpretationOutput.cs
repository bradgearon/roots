// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Runtime.InteropServices;
using NAudio.Wave;
using NAudio.CoreAudioApi;
using Wds.Roots.Api.Surface;

namespace Wds.Roots.Speech;

// One output for the entire session, created only when translated PCM is
// ready. No device churn between phrases; the reader emits silence when idle.
internal sealed class InterpretationOutput : IWaveProvider,IDisposable
{
    private readonly SmartSurfaceAudioReader reader=new();
    private readonly AutoResetEvent consumed=new(false);
    private readonly object deviceGate=new();
    private IWavePlayer? device;
    private SpeechRuntimeException? failure;
    private readonly CancellationTokenSource stop;
    private readonly ulong epoch;
    private readonly string backend;
    private readonly bool startDevice;
    private int disabled,firstRead;
    private long submittedFrames,deliveredFrames;
    public WaveFormat WaveFormat {get;}=new(SurfaceWire.AudioRate,16,2);
    public long Underflows=>reader.Underflows;
    public int QueuedFrames=>reader.BufferedSpeechFrames;
    public int StartupFrames=>reader.StartupFrames;
    public SpeechRuntimeException? Failure=>Volatile.Read(ref failure);
    public string Backend=>backend;
    public bool CallbackActive=>Volatile.Read(ref firstRead)!=0;
    public long SubmittedFrames=>Interlocked.Read(ref submittedFrames);
    public long DeliveredFrames=>Interlocked.Read(ref deliveredFrames);
    public InterpretationOutput(ulong epoch,CancellationTokenSource stop,bool startDevice=true){
        this.epoch=epoch;this.stop=stop;this.startDevice=startDevice;
        backend=SpeechSetup.OutputBackend(Environment.GetEnvironmentVariable("ROOTS_SPEECH_OUTPUT"));
        reader.Begin(epoch);
        if(!reader.Accept(new(SurfaceWire.Reset,epoch,0,0,0,0,0,[]),Environment.TickCount64))
            throw new InvalidOperationException();
    }
    private SpeechRuntimeException DeviceError(string stage,Exception? ex){
        string detail=ex==null?"unexpected stop":
            ex.GetType().Name+" (HRESULT 0x"+ex.HResult.ToString("X8",System.Globalization.CultureInfo.InvariantCulture)+")"+
            (ex.HResult==unchecked((int)0x80004001)?" [E_NOTIMPL; backend operation not implemented]":"");
        return new SpeechRuntimeException(backend+" output "+stage+": "+detail,ex);
    }
    private void OnStopped(object? sender,StoppedEventArgs e){
        // Do not call Stop/Dispose from the driver's callback thread.
        if(Volatile.Read(ref disabled)!=0||!ReferenceEquals(sender,Volatile.Read(ref device)))return;
        var error=DeviceError("stopped",e.Exception);
        if(Interlocked.CompareExchange(ref failure,error,null)==null){
            Console.Error.WriteLine("Speech playback device: "+error.Message);
            try{consumed.Set();}catch(ObjectDisposedException){}
            try{stop.Cancel();}catch(ObjectDisposedException){}
        }
    }
    private void EnsureStarted(){
        if(!startDevice)return; // internal self-test drives the actual output callback
        lock(deviceGate){
            if(Failure is { } error)throw error;
            if(Volatile.Read(ref disabled)!=0)throw new SpeechRuntimeException("Speech output disabled.");
            if(device!=null)return;
            try{
                // Same backend choices as the Six Stars desktop PCM player.
                // Shared WASAPI is the default after DirectSound returned E_NOTIMPL
                // on the target machine before its first PCM callback.
                IWavePlayer output=backend=="directsound"?new DirectSoundOut(260):
                    new WasapiOut(AudioClientShareMode.Shared,true,100);
                Volatile.Write(ref device,output);
                output.PlaybackStopped+=OnStopped;
                output.Init(this);
                output.Play();
                Console.WriteLine("Roots speech: "+backend+" output start requested; adaptive PCM reservoir ready.");
            }catch(Exception ex){
                var initializationFailure=DeviceError("initialization failed",ex);
                Interlocked.CompareExchange(ref failure,initializationFailure,null);
                throw initializationFailure;
            }
        }
    }
    public int Read(byte[] buffer,int offset,int count)=>Read(buffer.AsSpan(offset,count));
    public int Read(Span<byte> buffer){
        int aligned=buffer.Length-buffer.Length%4;
        int delivered=reader.ReadInterpretation(MemoryMarshal.Cast<byte,short>(buffer[..aligned]));
        Interlocked.Add(ref deliveredFrames,delivered);
        buffer[aligned..].Clear();
        if(aligned>0)Interlocked.CompareExchange(ref firstRead,1,0);
        try{consumed.Set();}catch(ObjectDisposedException){} 
        return buffer.Length;
    }
    public void Submit(SurfaceAudioPacket p,CancellationToken ct){
        if(Failure is { } error)throw error;
        if(p.Epoch!=epoch||Volatile.Read(ref disabled)!=0)throw new InvalidDataException("Wrong output epoch or output disabled.");
        while(reader.BufferedSpeechFrames>SurfaceWire.AudioRate*3){
            int which=WaitHandle.WaitAny([consumed,ct.WaitHandle],1000);
            if(Failure is { } failed)throw failed;
            ct.ThrowIfCancellationRequested();
            if(which==WaitHandle.WaitTimeout)throw new SpeechRuntimeException(backend+" output is no longer draining PCM.");
        }
        ct.ThrowIfCancellationRequested();
        if(!reader.Accept(p,Environment.TickCount64))throw new SpeechRuntimeException("Speech output order or capacity exceeded.");
        if(p.Kind!=SurfaceWire.End)Interlocked.Add(ref submittedFrames,(long)p.Frames+p.Head+p.Tail);
        // Wait for the adaptive reservoir, or a short completed phrase. This
        // also prevents idle device failures before any audio has been queued.
        if(SpeechSetup.ShouldStartPlayback(reader.BufferedSpeechFrames,reader.StartupFrames,p.Kind==SurfaceWire.End))
            EnsureStarted();
    }
    public void Disable(){
        if(Interlocked.Exchange(ref disabled,1)!=0)return;
        reader.Disconnect();
        lock(deviceGate){
            var output=Interlocked.Exchange(ref device,null);
            if(output!=null){
                output.PlaybackStopped-=OnStopped;
                try{output.Stop();}catch{}
                try{output.Dispose();}catch{}
            }
        }
    }
    public void Dispose(){
        Disable();consumed.Dispose();
    }
}
