package com.wds.sixstars.contextoverlay;

import android.content.Context;
import android.content.SharedPreferences;
import org.json.JSONArray;
import org.json.JSONObject;
import java.util.*;

/** Local index of authorized Lotus addresses. This is not a journal cache:
 * opening a Lotus still checks membership against its canonical leader. */
final class CognitiveLotusIndex {
    record Item(String address,String title,String status,long seen){}
    private static final int LIMIT=512;
    private static final Object LOCK=new Object();
    private final SharedPreferences prefs;
    CognitiveLotusIndex(Context context){
        prefs=context.getApplicationContext().getSharedPreferences("roots_cognitive_lotus_index",Context.MODE_PRIVATE);
    }
    private static boolean valid(Item i){
        try{CognitiveLotusClient.primary(i.address());return !i.title().isBlank()&&i.title().length()<=160&&i.status().length()<=64;}
        catch(Exception e){return false;}
    }
    private LinkedHashMap<String,Item> read(){
        var result=new LinkedHashMap<String,Item>();
        try{
            String raw=prefs.getString("items","[]");if(raw.length()>512_000)return result;
            JSONArray a=new JSONArray(raw);
            for(int i=0;i<Math.min(a.length(),LIMIT);i++){
                JSONObject o=a.getJSONObject(i);
                Item item=new Item(o.getString("address"),o.getString("title"),o.optString("status","Saved"),o.optLong("seen"));
                if(valid(item))result.put(item.address(),item);
            }
        }catch(Exception ignored){}
        return result;
    }
    private void write(Map<String,Item> items){
        try{
            JSONArray a=new JSONArray();
            var ordered=new ArrayList<>(items.values());
            ordered.sort(Comparator.comparingLong(Item::seen).reversed().thenComparing(Item::address));
            for(Item i:ordered.subList(0,Math.min(ordered.size(),LIMIT)))
                a.put(new JSONObject().put("address",i.address()).put("title",i.title()).put("status",i.status()).put("seen",i.seen()));
            prefs.edit().putString("items",a.toString()).apply();
        }catch(Exception ignored){}
    }
    List<Item> items(){synchronized(LOCK){
        var result=new ArrayList<>(read().values());result.sort(Comparator.comparingLong(Item::seen).reversed().thenComparing(Item::address));return result;
    }}
    void remember(String address,String title,String status){
        Item i=new Item(address,title,status,System.currentTimeMillis());if(!valid(i))return;
        synchronized(LOCK){var m=read();var old=m.get(address);if(old!=null&&old.title().equals(title)&&old.status().equals(status))return;m.put(address,i);write(m);}
    }
    // Only replace entries for a leader after successfully fetching its
    // entire catalog. Unreachable peers never erase saved addresses.
    void replaceLeader(String leader,List<Item> catalog){
        synchronized(LOCK){
            var m=read();
            m.values().removeIf(i->CognitiveLotusClient.primary(i.address()).equals(leader));
            for(Item i:catalog)if(valid(i)&&CognitiveLotusClient.primary(i.address()).equals(leader))m.put(i.address(),i);
            write(m);
        }
    }
}
