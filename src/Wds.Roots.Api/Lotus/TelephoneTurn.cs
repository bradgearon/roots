// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Buffers.Binary;
using System.Text;

namespace Wds.Roots.Api.Lotus;

// Telephone adaptation of Astral's AV1 records: one persistent caller,
// NOTE, NEED, SAY and explicit terminal decision. No recursive Star loop.
public sealed record TelephoneDecision(string Say,string Note,string Outcome,string Reason,string[] Needs);
public static class TelephoneTurn
{
    public static string Escape(string s)=>s.Replace("\\","\\\\").Replace("|","\\|").Replace("\r","\\r").Replace("\n","\\n");
    public static string Record(string tag,params string[] fields)=>tag+"|"+string.Join("|",fields.Select(Escape));
    static string[] ParseLine(string line)
    {
        var parts=new List<string>();var b=new StringBuilder();bool escape=false;
        foreach(char c in line)
        {
            if(escape){b.Append(c switch {'\\'=>'\\','|'=>'|','r'=>'\r','n'=>'\n',_=>throw new FormatException("Invalid AV1 escape.")});escape=false;}
            else if(c=='\\')escape=true;else if(c=='|'){parts.Add(b.ToString());b.Clear();}else b.Append(c);
        }
        if(escape)throw new FormatException("Incomplete AV1 escape.");
        parts.Add(b.ToString());return parts.ToArray();
    }
    public static TelephoneDecision Parse(string text)
    {
        if(string.IsNullOrWhiteSpace(text)||Encoding.UTF8.GetByteCount(text)>12000)throw new FormatException("Invalid telephone response.");
        string? say=null,note=null,outcome=null,reason=null;var needs=new List<string>();
        foreach(var line in text.Replace("\r\n","\n").Split('\n',StringSplitOptions.RemoveEmptyEntries|StringSplitOptions.TrimEntries))
        {
            var f=ParseLine(line);
            if(f.Any(x=>x.Contains('\0')))throw new FormatException("Invalid record.");
            switch(f[0])
            {
                case "SAY" when f.Length==2&&say==null&&f[1].Length is >0 and <=600:say=f[1];break;
                case "NOTE" when f.Length==2&&note==null&&f[1].Length<=3000:note=f[1];break;
                case "STATE" when f.Length==3&&outcome==null&&(f[1] is "CONTINUE" or "DONE" or "BLOCKED")&&f[2].Length<=500:
                    outcome=f[1];reason=f[2];break;
                case "NEED" when f.Length==2&&needs.Count<2&&f[1].Length is >0 and <=80&&
                    f[1]!="*"&&!f[1].Any(c=>char.IsControl(c)||c is '<' or '>' or '|'):
                    needs.Add(f[1]);break;
                default:throw new FormatException("Unrecognized or duplicate telephone record.");
            }
        }
        if(say==null||note==null||outcome==null||reason==null||
            (outcome!="CONTINUE"&&(string.IsNullOrWhiteSpace(reason)||needs.Count!=0)))
            throw new FormatException("Incomplete telephone decision.");
        return new(say,note,outcome,reason,needs.ToArray());
    }
    public static bool Consent(string text)
    {
        var s=text.Trim().TrimEnd('.','!','?').ToLowerInvariant();
        return s is "yes" or "yes please" or "yes, please" or "yes that's fine" or "yes, that's fine"
            or "i agree" or "yes i agree" or "yes, i agree" or "sure" or "okay" or "ok";
    }
}

// Remote PCM only, 8 kHz signed little-endian. One bounded turn per actual
// acoustic pause. A hard length limit fails closed rather than pretending
// the participant has finished talking. No raw samples persisted.
public sealed class TelephoneTurnGate
{
    const int Rate=8000,MinSpeech=Rate*160/1000,Silence=Rate*1000/1000,Max=Rate*25;
    readonly MemoryStream segment=new();
    int voiced,quiet;
    bool started;
    public void Reset(){segment.SetLength(0);voiced=quiet=0;started=false;}
    public byte[]? Push(byte[] pcm)
    {
        if(pcm.Length==0||pcm.Length%2!=0||pcm.Length>1280)throw new ArgumentException("Invalid telephone PCM.");
        double sum=0;int samples=pcm.Length/2;
        for(int i=0;i<pcm.Length;i+=2){double n=BinaryPrimitives.ReadInt16LittleEndian(pcm.AsSpan(i,2))/32768.0;sum+=n*n;}
        bool speech=Math.Sqrt(sum/samples)>=0.012;
        if(!started&&!speech)return null;
        if(speech){started=true;voiced+=samples;quiet=0;}else quiet+=samples;
        segment.Write(pcm);
        if(segment.Length>Max*2){Reset();throw new IOException("No conversational pause within 25 seconds; turn not committed.");}
        if(quiet<Silence)return null;
        byte[]? result=voiced>=MinSpeech?segment.ToArray():null;Reset();return result;
    }
}
