package com.wds.sixstars.contextoverlay;

import android.content.Context;
import android.content.SharedPreferences;
import android.util.Base64;
import org.json.JSONObject;
import org.json.JSONArray;
import java.util.LinkedHashSet;
import java.util.Set;
import java.security.MessageDigest;
import java.nio.charset.StandardCharsets;

/** A cached, certificate-verified locator is only a dial hint, not a current
 * liveness assertion or an authorization. The native Iroh identity and inner
 * pinned TLS/token are checked on every new connection. */
final class PairedTranslationRoutes {
    private static String cachedSlot="";
    private static TranslationRouteRecord.Route cachedRoute;
    private static SharedPreferences prefs(Context c){return c.getSharedPreferences("roots_paired_routes",Context.MODE_PRIVATE);}
    private static String slot(String key)throws Exception{
        return TranslationRouteRecord.hex(MessageDigest.getInstance("SHA-256").digest(key.getBytes(StandardCharsets.US_ASCII)));
    }
    static synchronized void accept(Context c,String key,JSONObject binding){
        if(binding==null||!new OverlayPreferences(c).externalTranslationEnabled()||!key.equals(OverlayTranslationKeyStore.read(c)))return;
        try{
            String id=slot(key);
            if(!binding.optBoolean("granted",false)){
                prefs(c).edit().remove(id+".route").remove(id+".verified").remove(id+".seeds").apply();
                cachedSlot=id;cachedRoute=null;return;
            }
            var edit=prefs(c).edit();
            JSONArray array=binding.optJSONArray("bootstrap");
            if(array!=null&&array.length()<=8){
                Set<String> valid=new LinkedHashSet<>();
                for(int i=0;i<array.length();i++){String a=array.optString(i);if(seedValid(a))valid.add(a);}
                edit.putString(id+".seeds",String.join("\n",valid));
            }
            String raw=binding.isNull("route")?"":binding.optString("route","");
            if(raw.length()>0&&raw.length()<=11000){
                byte[] bytes=Base64.decode(raw,Base64.NO_WRAP);
                long now=System.currentTimeMillis();
                var next=TranslationRouteRecord.verify(bytes,key,now);
                var old=cached(c,key);
                if(old==null||next.issued()>=old.issued()){
                    edit.putString(id+".route",raw).putLong(id+".verified",now);
                    cachedSlot=id;cachedRoute=next;
                }
            }
            edit.apply();
        }catch(Exception ignored){}
    }
    static synchronized TranslationRouteRecord.Route cached(Context c,String key){
        try{
            String id=slot(key);
            if(id.equals(cachedSlot))return cachedRoute;
            cachedSlot=id;cachedRoute=null;
            String raw=prefs(c).getString(id+".route","");
            long seen=prefs(c).getLong(id+".verified",0);
            if(raw.isEmpty()||raw.length()>11000||seen<=0||seen>System.currentTimeMillis()+5000)return null;
            // Verify that this record was valid when received. An expired
            // cached address may still be dialed, never represented as fresh.
            return cachedRoute=TranslationRouteRecord.verify(Base64.decode(raw,Base64.NO_WRAP),key,seen);
        }catch(Exception invalid){return null;}
    }
    static synchronized String axon(Context c,String key){
        try{return prefs(c).getString(slot(key)+".axon","");}catch(Exception e){return "";}
    }
    static synchronized void acceptAxon(Context c,String key,JSONObject frame){
        if(!key.equals(OverlayTranslationKeyStore.read(c)))return;
        try{
            String id=slot(key),address=frame.optString("axon","");
            JSONObject binding=frame.optJSONObject("binding");
            if(binding!=null&&!binding.optBoolean("granted",false)){prefs(c).edit().remove(id+".axon").apply();return;}
            if(binding!=null&&binding.optBoolean("granted")&&address.matches("root://id/"+key.substring(65)+"/axon/[0-9a-f]{64}"))
                prefs(c).edit().putString(id+".axon",address).apply();
        }catch(Exception ignored){}
    }
    static synchronized void clear(Context c){cachedSlot="";cachedRoute=null;prefs(c).edit().clear().apply();}
    static synchronized String seeds(Context c,String key){
        Set<String> result=new LinkedHashSet<>();
        String saved="";
        try{saved=prefs(c).getString(slot(key)+".seeds","");}catch(Exception ignored){}
        for(String row:(ExternalDirectory.seeds(c)+"\n"+saved).split("\\R"))
            if(result.size()<8&&seedValid(row.trim()))result.add(row.trim());
        return String.join("\n",result);
    }
    static boolean seedValid(String value){return value!=null&&value.length()<=512&&value.startsWith("/")&&
        value.matches("[A-Za-z0-9._:/-]+")&&value.matches(".*/p2p/[A-Za-z0-9]+");}
    static boolean available(Context c,String key){return !key.isEmpty()&&(cached(c,key)!=null||!seeds(c,key).isBlank());}
}
