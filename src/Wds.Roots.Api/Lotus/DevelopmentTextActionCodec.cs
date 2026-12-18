using System.Globalization;

namespace Wds.Roots.Api.Lotus;

// Model-facing protocol: ordinary source bytes, no JSON escaping, one
// explicitly framed action. The native transport still verifies its final
// result against the streamed bytes before this parser can authorize a tool.
public static class DevelopmentTextActionCodec
{
    const string End="@@END";
    static InvalidDataException Invalid()=>new("Expected one @@ action ending with @@END on its own line.");
    // Call only after the provider reports a successful natural stop.
    // A missing terminator on a summary is not a partial file edit.
    // Never infer completion for CREATE, REPLACE, VALIDATE or other tools.
    public static DevelopmentAction ParseCompleted(string value,bool allowPlan=false)
    {
        try{return Parse(value);}
        catch(InvalidDataException){
            if(value.Length>26000||value.Contains('\0'))throw;
            var text=value.Replace("\r\n","\n").Trim();
            // Natural EOS may follow a summary with its FINISH marker at
            // either boundary. Accept only one explicit completion marker,
            // never infer a write, completion from arbitrary prose, or a
            // second tool action. The original summary limits still apply.
            if(text.EndsWith("\n@@END",StringComparison.Ordinal))text=text[..^6].TrimEnd();
            int newline=text.IndexOf('\n');
            if(newline<0)throw;
            string first=text[..newline];
            int lastNewline=text.LastIndexOf('\n');
            string last=text[(lastNewline+1)..];
            bool SummaryMarker(string marker)=>marker=="@@FINISH"||(allowPlan&&marker=="@@PLAN");
            string header,body;
            if(SummaryMarker(first)){header=first;body=text[(newline+1)..];}
            else if(SummaryMarker(last)){header=last;body=text[..lastNewline].TrimEnd();}
            else throw;
            if(string.IsNullOrWhiteSpace(body)||body.Length>1600||body.Contains("@@",StringComparison.Ordinal))throw;
            return Parse(header+"\n"+body+"\n@@END");
        }
    }
    // Read-only synthesis has no side effects. Natural EOS is already
    // checked by the native transport. Accept ordinary prose or a plan
    // with an optional trailing @@END, even if the model omitted @@PLAN.
    // Never use this fallback in a writable phase.
    public static DevelopmentAction ParseSynthesis(string value)
    {
        try{
            var parsed=ParseCompleted(value,allowPlan:true);
            if(parsed.Action is "read" or "list" or "search" or "finish")return parsed;
        }catch(InvalidDataException){}
        // Models occasionally concatenate read headers and a speculative plan.
        // Recover only the FIRST read, never execute or trust later actions.
        // The workspace still authorizes the path and enforces its bounds.
        if(TryRecoverRead(value,out var read))return read!;
        var text=value.Replace("\r\n","\n").Trim();
        if(text.EndsWith("\n@@END",StringComparison.Ordinal))text=text[..^6].TrimEnd();
        if(text.Length is <1 or >1600||text.Contains('\0')||
            text.Split('\n').Any(l=>l.TrimStart().StartsWith("@@",StringComparison.Ordinal))||
            text.StartsWith("{" ,StringComparison.Ordinal)||text.StartsWith("\x60\x60\x60",StringComparison.Ordinal))
            throw Invalid();
        return new("finish",Summary:text);
    }
    public static bool TryRecoverRead(string value,out DevelopmentAction? action)
    {
        action=null;
        if(value.Length>26000||value.Contains('\0'))return false;
        var text=value.TrimStart();
        if(!text.StartsWith("@@READ ",StringComparison.Ordinal))return false;
        int newline=text.IndexOfAny(new[]{'\r','\n'});
        int marker=text.IndexOf("@@",2,StringComparison.Ordinal);
        int end=text.Length;
        if(newline>=0)end=Math.Min(end,newline);
        if(marker>=0)end=Math.Min(end,marker);
        string argument=text[7..end].Trim();
        var args=argument.Split(' ',3,StringSplitOptions.RemoveEmptyEntries);
        // Laguna sometimes emits a path-only read, even with the END
        // marker attached. A single bounded read is safe; workspace scope
        // and unchanged-read suppression are still enforced by the host.
        // Do not reinterpret a malformed numeric range as a filename.
        string tail=text[end..].Trim();
        if(argument.Length is >0 and <=512&&args.Length>0&&
            !char.IsDigit(args[0][0])&&args[0][0]!='-'&&args[0][0]!='+'&&
            !argument.Contains("@@",StringComparison.Ordinal)&&
            (tail.Length==0||tail==End)){
            action=new("read",Path:argument,Start:1,Count:60);
            return true;
        }
        if(args.Length!=3||args[2].Length is <1 or >512||
           !int.TryParse(args[0],NumberStyles.None,CultureInfo.InvariantCulture,out int start)||start<1||
           !int.TryParse(args[1],NumberStyles.None,CultureInfo.InvariantCulture,out int count)||count<1)
            return false;
        action=new("read",Path:args[2],Start:start,Count:Math.Min(count,60));
        return true;
    }
    public static DevelopmentAction Parse(string value)
    {
        if(value.Length>26000||value.Contains('\0'))throw Invalid();
        var lines=value.Replace("\r\n","\n").Split('\n');
        int first=0,last=lines.Length-1;
        while(first<=last&&string.IsNullOrWhiteSpace(lines[first]))first++;
        while(last>=first&&string.IsNullOrWhiteSpace(lines[last]))last--;
        if(last<=first||lines[last]!=End||lines.Skip(first+1).Take(last-first-1).Contains(End))
            throw Invalid();
        string header=lines[first];
        int split=header.IndexOf(' ');
        string command=split<0?header:header[..split];
        string arg=split<0?"":header[(split+1)..].Trim();
        string Body(int start,int end)=>string.Join("\n",lines[start..end]);
        string body=Body(first+1,last);
        void NoBody(){if(last!=first+1)throw Invalid();}
        void Require(bool yes){if(!yes)throw Invalid();}
        string PathArg(){Require(arg.Length is >0 and <=512);return arg;}
        string Query(){Require(arg.Length is >0 and <=500);return arg;}
        switch(command){
            case "@@CREATE":
                Require(body.Length<=12000);
                return new("create",Path:PathArg(),Text:body+"\n");
            case "@@REPLACE":
                // Raw old/new blocks; each delimiter occupies its own line.
                // The workspace verifies the hash and unique exact match.
                Require(first+4<last&&lines[first+1].StartsWith("@@REV ",StringComparison.Ordinal)&&lines[first+2]=="@@OLD");
                int middle=Array.IndexOf(lines,"@@NEW",first+3,last-first-3);
                Require(middle>first+3&&Array.IndexOf(lines,"@@NEW",middle+1,last-middle-1)<0);
                string revision=lines[first+1][6..].Trim();
                Require(PoeticCache.IsDigest(revision));
                string old=Body(first+3,middle),next=Body(middle+1,last);
                Require(old.Length is >0 and <=10000&&next.Length<=12000);
                return new("replace",Path:PathArg(),Revision:revision,OldText:old,NewText:next);
            case "@@READ":
                NoBody();
                var args=arg.Split(' ',3,StringSplitOptions.RemoveEmptyEntries);
                Require(args.Length==3);
                if(!int.TryParse(args[0],NumberStyles.None,CultureInfo.InvariantCulture,out int start)||
                   !int.TryParse(args[1],NumberStyles.None,CultureInfo.InvariantCulture,out int count)||
                   start<1||count is <1 or >60||args[2].Length>512||args[2].Contains("@@",StringComparison.Ordinal))throw Invalid();
                return new("read",Path:args[2],Start:start,Count:count);
            case "@@LIST":NoBody();return new("list",Prefix:arg.Length==0?".":PathArg(),Count:16);
            case "@@SEARCH":NoBody();return new("search",Query:Query());
            case "@@REPLAN":
                // Both a header argument and a separately framed reason
                // are common. They cannot be combined or contain actions.
                if(arg.Length>0){NoBody();return new("replan",Query:Query());}
                Require(body.Length is >0 and <=500&&!string.IsNullOrWhiteSpace(body)&&!body.Contains("@@",StringComparison.Ordinal));
                return new("replan",Query:body.Trim());
            case "@@VALIDATE":NoBody();Require(arg.Length==0);return new("validate");
            case "@@FINISH":
            case "@@PLAN":
                Require(arg.Length==0&&!string.IsNullOrWhiteSpace(body)&&body.Length<=1600);
                return new("finish",Summary:body);
            default:throw Invalid();
        }
    }
}
