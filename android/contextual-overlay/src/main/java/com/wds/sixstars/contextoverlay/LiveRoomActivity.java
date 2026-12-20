package com.wds.sixstars.contextoverlay;

import android.app.Activity;
import android.app.AlertDialog;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.widget.*;
import java.util.UUID;
import java.util.concurrent.Executors;
import java.util.concurrent.ExecutorService;
import org.json.JSONObject;

/** Mesh-bound live MEOW room; all calls go through the existing
 * Axon device resolver. Snapshot polling is bounded and foreground only. */
public final class LiveRoomActivity extends Activity {
    final ExecutorService io=Executors.newSingleThreadExecutor();
    final Handler ui=new Handler(Looper.getMainLooper());
    AxonDeviceService devices;
    EditText address,input;
    TextView status,transcript,send;
    ScrollView scroll;
    String active="",last="",pendingId="",pendingText="",pendingAddress="";
    boolean resumed,reading,sending,closed;
    final Runnable refresh=()->refresh();
    @Override public void onCreate(Bundle saved){
        super.onCreate(saved);devices=new AxonDeviceService(this);
        var shell=RootsUi.shell(this);
        shell.addView(RootsUi.header(this,"Live Rooms","Roots Mesh · MEOW"));
        address=new EditText(this);address.setSingleLine(true);address.setHint("root://id/.../lotus/...");
        shell.addView(address);shell.addView(RootsUi.action(this,"Discover live rooms",this::discover));
        shell.addView(RootsUi.action(this,"Join / reconnect",()->{
            if(sending||!pendingId.isEmpty()){status.setText("Resolve the pending send before switching rooms.");return;}
            try{String next=address.getText().toString().trim();CognitiveLotusClient.primary(next);
                join(next);}
            catch(Exception e){status.setText(e.getMessage());}
        }));
        status=RootsUi.text(this,"Choose a bound desktop or paste a room address",14,RootsUi.MUTED,false);shell.addView(status);
        transcript=RootsUi.text(this,"",15,RootsUi.TEXT,false);transcript.setTextIsSelectable(true);
        scroll=new ScrollView(this);scroll.addView(transcript);shell.addView(scroll,new LinearLayout.LayoutParams(-1,0,1));
        input=new EditText(this);input.setHint("Message or live correction");input.setMaxLines(4);shell.addView(input);
        send=RootsUi.action(this,"Send",this::send);shell.addView(send);setContentView(shell);
    }
    JSONObject call(String pin,String op,JSONObject body)throws Exception{
        return devices.request(AxonDeviceService.Desire.to(AxonDeviceService.Capability.COGNITIVE,pin,
            "lotus.cognitive.room."+op+".v1",SystemClock.elapsedRealtime()+65000),body);
    }
    void discover(){
        if(sending||!pendingId.isEmpty()){status.setText("Resolve the pending send first.");return;}
        var peers=devices.peers();if(peers.isEmpty()){status.setText("Bind a Roots desktop first.");return;}
        String[] labels=peers.stream().map(p->p.label()).toArray(String[]::new);
        new AlertDialog.Builder(this).setTitle("Bound desktop").setItems(labels,(d,which)->{
            String pin=peers.get(which).pin();io.execute(()->{
                try{
                    var reply=call(pin,"list",new JSONObject());if(!pin.equals(reply.getString("primary")))throw new IllegalStateException("Room leader mismatch");
                    var items=reply.getJSONArray("items");String[] names=new String[items.length()],addresses=new String[items.length()];
                    for(int i=0;i<items.length();i++){var item=items.getJSONObject(i);addresses[i]=item.getString("address");
                        if(!pin.equals(CognitiveLotusClient.primary(addresses[i])))throw new IllegalStateException("Room address mismatch");
                        names[i]=item.getString("title")+" · "+item.getString("status");}
                    ui.post(()->{if(closed)return;if(names.length==0){status.setText("No live rooms on this desktop.");return;}
                        new AlertDialog.Builder(this).setTitle("Live Rooms").setItems(names,(dialog,index)->{
                            address.setText(addresses[index]);join(addresses[index]);
                        }).show();});
                }catch(Exception e){ui.post(()->{if(!closed)status.setText("Discovery unavailable: "+e.getClass().getSimpleName());});}
            });
        }).show();
    }
    void join(String target){
        status.setText("Joining through Roots Mesh...");
        io.execute(()->{
            try{
                var r=call(CognitiveLotusClient.primary(target),"join",new JSONObject().put("address",target));
                if(!target.equals(r.getString("address")))throw new IllegalStateException("Room address mismatch");
                ui.post(()->{if(!closed){active=target;last="";transcript.setText("");refresh();}});
            }catch(Exception e){ui.post(()->{if(!closed)status.setText("Unable to join room: "+e.getClass().getSimpleName());});}
        });
    }
    void refresh(){
        ui.removeCallbacks(refresh);if(!resumed||closed||reading||active.isEmpty())return;
        String target=active;reading=true;io.execute(()->{
            try{var r=call(CognitiveLotusClient.primary(target),"open",new JSONObject().put("address",target));
                if(!target.equals(r.getString("address")))throw new IllegalStateException("Room address mismatch");
                String text=r.getString("transcript"),state=r.getString("status"),title=r.getString("title");
                ui.post(()->{if(!closed&&target.equals(active)){
                    status.setText(title+" · "+state+(pendingId.isEmpty()?"":" · send awaiting receipt"));
                    if(!last.equals(text)){boolean bottom=scroll.getScrollY()+scroll.getHeight()>=transcript.getHeight()-40;
                        transcript.setText(text);last=text;if(bottom)scroll.post(()->scroll.fullScroll(ScrollView.FOCUS_DOWN));}
                }});
            }catch(Exception e){ui.post(()->{if(!closed&&target.equals(active))status.setText("Room disconnected · retrying");});}
            finally{ui.post(()->{reading=false;if(resumed&&!closed)ui.postDelayed(refresh,1000);});}
        });
    }
    void send(){
        if(sending||active.isEmpty())return;
        String text=input.getText().toString();if(text.trim().isEmpty())return;
        if(!pendingId.isEmpty()&&(!text.equals(pendingText)||!active.equals(pendingAddress))){
            status.setText("Retry the original message before sending another.");return;
        }
        if(pendingId.isEmpty()){pendingId=UUID.randomUUID().toString();pendingText=text;pendingAddress=active;}
        String id=pendingId,target=active;sending=true;input.setEnabled(false);send.setEnabled(false);
        io.execute(()->{
            try{var r=call(CognitiveLotusClient.primary(target),"message",new JSONObject().put("address",target).put("requestId",id).put("text",text));
                if(!target.equals(r.getString("address"))||!id.equals(r.getString("requestId"))||!"Received".equals(r.getString("status")))
                    throw new IllegalStateException("Room receipt mismatch");
                ui.post(()->{if(closed)return;pendingId="";pendingText="";pendingAddress="";input.setText("");status.setText("Received by room; native application pending.");});
            }catch(Exception e){ui.post(()->{if(!closed)status.setText("Send not confirmed. Tap Send to retry the same request.");});}
            finally{ui.post(()->{if(!closed){sending=false;input.setEnabled(pendingId.isEmpty());send.setEnabled(true);refresh();}});}
        });
    }
    @Override protected void onResume(){super.onResume();resumed=true;refresh();}
    @Override protected void onPause(){resumed=false;ui.removeCallbacks(refresh);super.onPause();}
    @Override protected void onDestroy(){closed=true;ui.removeCallbacksAndMessages(null);io.shutdownNow();super.onDestroy();}
}
