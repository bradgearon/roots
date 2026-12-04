package com.wds.sixstars.contextoverlay;

import android.content.Context;
import com.wds.sixstars.contextoverlay.expression.ExpressionRecipes;
import com.wds.sixstars.contextoverlay.expression.NativeExpression;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import org.json.JSONObject;

/** The five original-work recipes run entirely on the local Expression engine.
 * No model prompt, remote inference, storage, or publishing is involved. */
final class XTweetOriginals {
    static final List<String> STYLES=List.of("metaphor","personification","contrast","aphorism","wit");
    record Work(String style,String text,String subject,String verb,String object,String growth) {}
    private XTweetOriginals(){}
    static String label(String style){
        return switch(style){
            case "metaphor" -> "Metaphorical image";
            case "personification" -> "Personification";
            case "contrast" -> "Unexpected contrast";
            case "aphorism" -> "Philosophical reflection";
            case "wit" -> "Wit";
            default -> "Original expression";
        };
    }
    static List<Work> generate(Context context,String source,int variation)throws Exception{
        String cleaned=PostLanguage.clean(source);
        if(cleaned.isBlank())throw new IllegalArgumentException("No English words available to grow.");
        String version=ExpressionResourceStore.version(context);
        if(NativeExpression.DEMO_VERSION.equals(version))
            throw new IllegalStateException("The English dictionary is not installed. Rebuild the app with Expression resources.");
        String wire=ExpressionResourceStore.compose(context,ExpressionRecipes.tweetOriginals(variation),
            ExpressionRecipes.text(cleaned),version);
        return parse(wire,cleaned,version);
    }
    static List<Work> parse(String wire,String source,String version)throws Exception{
        JSONObject result=new JSONObject(wire);
        if(result.optInt("version")!=1||!version.equals(result.optString("resourceVersion")))
            throw new IllegalStateException("Expression resource version mismatch.");
        var candidates=result.getJSONArray("candidates");
        if(candidates.length()==0)
            throw new IllegalArgumentException("Couldn't identify a noun and verb in this post. Try a more complete English sentence.");
        if(candidates.length()!=5||result.optBoolean("truncated"))
            throw new IllegalStateException("The expression recipe did not complete all five branches.");
        List<Work> works=new ArrayList<>(5);
        Set<String> seen=new HashSet<>();
        String rootSubject=null,rootVerb=null;
        for(int i=0;i<candidates.length();i++){
            JSONObject row=candidates.getJSONObject(i);
            JSONObject slots=row.getJSONObject("slots");
            String style=slots.optString("expression.style"),text=row.getString("text");
            String subject=slots.optString("root.subject"),verb=slots.optString("root.verb");
            if(!STYLES.get(i).equals(style)||text.isBlank()||text.length()>512||
                subject.isBlank()||verb.isBlank()||!seen.add(TextFingerprint.normalized(text))||
                TextFingerprint.normalized(source).equalsIgnoreCase(TextFingerprint.normalized(text))||
                !"true".equals(slots.optString("figurative")))
                throw new IllegalStateException("Invalid or duplicate original expression.");
            if(i==0){rootSubject=subject;rootVerb=verb;}
            else if(!rootSubject.equals(subject)||!rootVerb.equals(verb))
                throw new IllegalStateException("Expression branches disagree on their roots.");
            String growth=switch(style){
                case "contrast" -> slots.optString("growth.subject");
                case "aphorism" -> slots.optString("growth.verb");
                default -> slots.optString("root.image");
            };
            if(growth.isBlank()||growth.equals(subject)||growth.equals(verb))growth=slots.optString("root.image");
            works.add(new Work(style,text,subject,verb,slots.optString("root.object"),growth));
        }
        return List.copyOf(works);
    }
}
