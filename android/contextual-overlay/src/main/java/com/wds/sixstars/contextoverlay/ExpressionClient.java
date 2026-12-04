package com.wds.sixstars.contextoverlay;

import android.content.Context;
import android.os.SystemClock;
import com.wds.sixstars.contextoverlay.expression.NativeExpression;
import java.io.IOException;
import java.util.List;
import org.json.JSONObject;

/** Select local native execution or an explicitly chosen authenticated Axon.
 * There is intentionally no silent remote fallback for private writing. */
final class ExpressionClient {
    static final String OP="lotus.expression.compose.v1";
    private final AxonDeviceService devices;
    private final Context app;
    ExpressionClient(Context context){app=context.getApplicationContext();devices=new AxonDeviceService(app);}
    List<AxonDeviceService.Peer> peers(){return devices.peers();}
    JSONObject compose(String recipe,String input,String version,String target)throws Exception{
        NativeExpression.validate(recipe,input,version);
        JSONObject result;
        if(target==null)result=new JSONObject(ExpressionResourceStore.compose(app,recipe,input,version));
        else{
            var payload=new JSONObject().put("recipe",recipe).put("frame",input).put("resourceVersion",version);
            result=devices.request(AxonDeviceService.Desire.to(AxonDeviceService.Capability.EXPRESSION,target,OP,
                SystemClock.elapsedRealtime()+65_000),payload);
        }
        if(result.optInt("version")!=1||!version.equals(result.optString("resourceVersion"))||
            result.optJSONArray("candidates")==null||result.getJSONArray("candidates").length()>32)
            throw new IOException("Expression result version or shape mismatch.");
        for(int i=0;i<result.getJSONArray("candidates").length();i++){
            JSONObject c=result.getJSONArray("candidates").getJSONObject(i);
            if(!(c.opt("text") instanceof String)||c.optJSONObject("metrics")==null||c.optJSONObject("slots")==null||
                c.optJSONArray("trace")==null)
                throw new IOException("Invalid expression candidate.");
        }
        return result;
    }
}
