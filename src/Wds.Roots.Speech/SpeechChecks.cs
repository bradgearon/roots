using System.Buffers.Binary;
using Wds.Roots.Api.Surface;

namespace Wds.Roots.Speech;
internal static class SpeechChecks
{
    private static void Check(bool value,string message){if(!value)throw new Exception(message);}
    public static void Run(){
        byte[] h=new byte[16];
        BinaryPrimitives.WriteUInt32LittleEndian(h,960);
        BinaryPrimitives.WriteUInt64LittleEndian(h.AsSpan(8),12345);
        Check(SpeechPcm.Header(h)==(960u,12345ul),"Capture framing");
        h[4]=1;
        try{SpeechPcm.Header(h);throw new Exception("Bad frame accepted");}catch(InvalidDataException){}
        Check(SpeechPcm.Mono([0,1,0,255]).SequenceEqual(new byte[]{0,0}),"Stereo average");
        var pcm=new Pcm24ToStereo48();
        var first=pcm.Convert([0,0]);
        var next=pcm.Convert([0,4]);
        Check(first.Length==8&&next.Length==8&&BinaryPrimitives.ReadInt16LittleEndian(next)==512&&
            BinaryPrimitives.ReadInt16LittleEndian(next.AsSpan(4))==1024,"Continuous interpolation across windows");
        try{SpeechEndpoint.Loopback("https://example.com");throw new Exception("Nonlocal endpoint accepted");}catch(ArgumentException){}
        Check(SpeechEndpoint.Loopback("http://127.0.0.1:8101")=="http://127.0.0.1:8101","Local endpoint");
        var predictor=new SpeechLeadPredictor();
        double initial=predictor.EstimateStartMs(30,0,24000);
        Check(predictor.EstimateStartMs(30,240000,24000)>initial,"Existing playback queue must affect the estimate");
        for(int i=0;i<5;i++)predictor.Observe(30,2000,1500,8000);
        Check(predictor.EstimateStartMs(30,0,24000)>initial,"Slow producer raises expected start latency");
        Console.WriteLine("Speech framing, PCM, predictive lead and local service boundary checks passed.");
    }
}
