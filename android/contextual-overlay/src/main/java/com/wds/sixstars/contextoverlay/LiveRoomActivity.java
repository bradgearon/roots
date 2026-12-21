package com.wds.sixstars.contextoverlay;

import android.app.Activity;
import android.app.AlertDialog;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.os.Build;
import android.graphics.Insets;
import android.text.InputType;
import android.text.TextUtils;
import android.view.Gravity;
import android.view.View;
import android.view.WindowInsets;
import android.view.WindowManager;
import android.view.inputmethod.EditorInfo;
import android.view.inputmethod.InputMethodManager;
import android.content.Context;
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
    TextView status,transcript,send,title,roomToggle;
    LinearLayout roomControls;
    boolean followTail=true;
    int imeBottom=-1;
    ScrollView scroll;
    String active="",last="",pendingId="",pendingText="",pendingAddress="";
    boolean resumed,reading,sending,closed;
    final Runnable refresh=()->refresh();
    int dp(int value){return RootsUi.dp(this,value);}
    void followTranscript(){
        // Unlike fullScroll(), scrolling directly never transfers focus to
        // the transcript or steals the active input connection from the IME.
        scroll.post(()->{
            if(!closed&&followTail&&scroll.getChildCount()>0)
                scroll.scrollTo(0,Math.max(0,transcript.getHeight()-scroll.getHeight()));
        });
    }
    void showRoomControls(boolean show){
        roomControls.setVisibility(show?View.VISIBLE:View.GONE);
        roomToggle.setText(show?"Hide rooms":"Rooms");
        if(!show&&address.hasFocus())address.clearFocus();
    }
    void hideAddressKeyboard(){
        if(address.hasFocus()){
            ((InputMethodManager)getSystemService(Context.INPUT_METHOD_SERVICE))
                .hideSoftInputFromWindow(address.getWindowToken(),0);
            address.clearFocus();
        }
    }
    void updateTitle(String value){
        title.setText(value==null||value.isBlank()?"Live Rooms":value);
    }
    @Override public void onCreate(Bundle saved){
        super.onCreate(saved);devices=new AxonDeviceService(this);
        getWindow().setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE|
            WindowManager.LayoutParams.SOFT_INPUT_STATE_ALWAYS_HIDDEN);
        var shell=RootsUi.shell(this);
        // RootsUi.shell is edge-to-edge on modern Android. Its normal
        // system-bar padding ignores the IME; replace it for this activity.
        // Insets overlap, so use the union rather than adding heights.
        if(Build.VERSION.SDK_INT>=30){
            shell.setOnApplyWindowInsetsListener((v,insets)->{
                Insets visible=insets.getInsets(WindowInsets.Type.systemBars()|
                    WindowInsets.Type.displayCutout()|WindowInsets.Type.ime());
                int next=insets.getInsets(WindowInsets.Type.ime()).bottom;
                v.setPadding(visible.left,visible.top,visible.right,visible.bottom);
                if(next!=imeBottom){imeBottom=next;if(scroll!=null&&followTail)followTranscript();}
                return insets;
            });
        }
        shell.setFocusableInTouchMode(true);
        LinearLayout header=new LinearLayout(this);
        header.setGravity(Gravity.CENTER_VERTICAL);
        header.setPadding(dp(12),dp(8),dp(12),dp(8));
        header.setBackgroundColor(RootsUi.CARD);
        TextView back=RootsUi.action(this,"‹",this::finish);
        back.setTextSize(24);back.setContentDescription("Back");
        header.addView(back,new LinearLayout.LayoutParams(dp(48),dp(48)));
        LinearLayout heading=RootsUi.column(this);
        heading.setPadding(dp(12),0,dp(8),0);
        title=RootsUi.text(this,"Live Rooms",21,RootsUi.TEXT,true);
        title.setSingleLine(true);title.setEllipsize(TextUtils.TruncateAt.END);
        heading.addView(title);
        heading.addView(RootsUi.text(this,"Roots Mesh",12,RootsUi.MUTED,false));
        header.addView(heading,new LinearLayout.LayoutParams(0,-2,1));
        roomToggle=RootsUi.action(this,"Hide rooms",()->showRoomControls(roomControls.getVisibility()!=View.VISIBLE));
        header.addView(roomToggle,new LinearLayout.LayoutParams(-2,dp(48)));
        shell.addView(header);

        roomControls=RootsUi.column(this);
        roomControls.setPadding(dp(12),dp(10),dp(12),dp(8));
        address=new EditText(this);address.setSingleLine(true);
        address.setInputType(InputType.TYPE_CLASS_TEXT|InputType.TYPE_TEXT_VARIATION_URI);
        address.setImeOptions(EditorInfo.IME_ACTION_GO);
        address.setTextSize(14);address.setHint("root://id/.../lotus/...");
        RootsUi.styleInputs(this,address);
        roomControls.addView(address,new LinearLayout.LayoutParams(-1,-2));
        address.setOnEditorActionListener((v,action,event)->{
            if(action==EditorInfo.IME_ACTION_GO){joinTypedAddress();return true;}return false;
        });
        LinearLayout actions=new LinearLayout(this);
        LinearLayout.LayoutParams discoverParams=new LinearLayout.LayoutParams(0,-2,1);
        discoverParams.rightMargin=dp(8);
        actions.addView(RootsUi.action(this,"Discover rooms",this::discover),discoverParams);
        actions.addView(RootsUi.action(this,"Join / reconnect",this::joinTypedAddress),new LinearLayout.LayoutParams(0,-2,1));
        LinearLayout.LayoutParams ap=new LinearLayout.LayoutParams(-1,-2);ap.topMargin=dp(8);
        roomControls.addView(actions,ap);shell.addView(roomControls);
        status=RootsUi.text(this,"Choose a desktop or enter a room address",13,RootsUi.MUTED,false);
        status.setPadding(dp(16),dp(8),dp(16),dp(8));shell.addView(status);

        transcript=RootsUi.text(this,"",16,RootsUi.TEXT,false);
        transcript.setTextIsSelectable(true);
        transcript.setLineSpacing(dp(3),1.05f);
        transcript.setPadding(dp(16),dp(12),dp(16),dp(16));
        scroll=new ScrollView(this);scroll.setFillViewport(true);
        scroll.addView(transcript,new ScrollView.LayoutParams(-1,-2));
        shell.addView(scroll,new LinearLayout.LayoutParams(-1,0,1));
        scroll.setOnScrollChangeListener((v,x,y,oldX,oldY)->{
            // Explicitly scrolling away from the end pauses auto-follow.
            if(y!=oldY)followTail=transcript.getHeight()-scroll.getHeight()-y<=dp(48);
        });

        LinearLayout composer=RootsUi.column(this);
        composer.setBackgroundColor(RootsUi.CARD);
        composer.setPadding(dp(12),dp(8),dp(12),dp(10));
        TextView caption=RootsUi.text(this,"Message",12,RootsUi.MUTED,true);
        caption.setPadding(dp(4),0,0,dp(5));composer.addView(caption);
        LinearLayout row=new LinearLayout(this);row.setGravity(Gravity.BOTTOM);
        input=new EditText(this);
        input.setInputType(InputType.TYPE_CLASS_TEXT|InputType.TYPE_TEXT_FLAG_MULTI_LINE|
            InputType.TYPE_TEXT_FLAG_CAP_SENTENCES);
        input.setSingleLine(false);
        input.setHorizontallyScrolling(false);
        input.setGravity(Gravity.TOP|Gravity.START);
        input.setImeOptions(EditorInfo.IME_FLAG_NO_EXTRACT_UI|EditorInfo.IME_ACTION_NONE);
        input.setTextSize(16);
        input.setHint("Write a message or live correction");
        RootsUi.styleInputs(this,input);
        input.setBackground(RootsUi.rounded(this,0xFF0A1D23,16,RootsUi.STROKE));
        input.setPadding(dp(14),dp(12),dp(14),dp(12));
        input.setMinLines(1);input.setMaxLines(4);input.setMinHeight(dp(52));
        input.setVerticalScrollBarEnabled(true);
        input.setTextColor(RootsUi.TEXT);
        input.setOnFocusChangeListener((v,focused)->{
            input.setBackground(RootsUi.rounded(this,0xFF0A1D23,16,focused?RootsUi.ACCENT:RootsUi.STROKE));
            input.setPadding(dp(14),dp(12),dp(14),dp(12));
        });
        LinearLayout.LayoutParams inputParams=new LinearLayout.LayoutParams(0,-2,1);
        inputParams.rightMargin=dp(8);row.addView(input,inputParams);
        send=RootsUi.action(this,"Send",this::send);
        send.setTextColor(RootsUi.BG);send.setBackground(RootsUi.rounded(this,RootsUi.ACCENT,16,0));
        row.addView(send,new LinearLayout.LayoutParams(dp(64),dp(52)));
        composer.addView(row);shell.addView(composer);
        setContentView(shell);shell.requestFocus();shell.requestApplyInsets();
    }
    void joinTypedAddress(){
        if(sending||!pendingId.isEmpty()){status.setText("Resolve the pending send before switching rooms.");return;}
        try{String next=address.getText().toString().trim();CognitiveLotusClient.primary(next);join(next);}
        catch(Exception e){status.setText(e.getMessage());}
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
        hideAddressKeyboard();
        status.setText("Joining through Roots Mesh...");
        io.execute(()->{
            try{
                var r=call(CognitiveLotusClient.primary(target),"join",new JSONObject().put("address",target));
                if(!target.equals(r.getString("address")))throw new IllegalStateException("Room address mismatch");
                String roomTitle=r.getString("title");
                ui.post(()->{if(!closed){active=target;last="";followTail=true;transcript.setText("");
                    updateTitle(roomTitle);showRoomControls(false);refresh();}});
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
                    updateTitle(title);
                    status.setText(state+(pendingId.isEmpty()?"":" · send awaiting receipt"));
                    status.setTextColor("Ready".equals(state)||"Generating".equals(state)?RootsUi.ACCENT:RootsUi.MUTED);
                    if(!last.equals(text)){
                        boolean bottom=followTail||scroll.getScrollY()+scroll.getHeight()>=transcript.getHeight()-dp(48);
                        transcript.setText(text);last=text;followTail=bottom;
                        if(bottom)followTranscript();
                    }
                }});
            }catch(Exception e){ui.post(()->{if(!closed&&target.equals(active))status.setText("Room disconnected · retrying");});}
            finally{ui.post(()->{reading=false;if(resumed&&!closed)ui.postDelayed(refresh,1000);});}
        });
    }
    void send(){
        if(sending)return;
        if(active.isEmpty()){status.setText("Join a room before sending.");return;}
        String text=input.getText().toString();if(text.trim().isEmpty()&&pendingId.isEmpty())return;
        if(!pendingId.isEmpty()){
            if(!active.equals(pendingAddress)){status.setText("Reconnect to the original room to retry.");return;}
            text=pendingText;
        }else{pendingId=UUID.randomUUID().toString();pendingText=text;pendingAddress=active;}
        final String outgoing=text;
        String id=pendingId,target=active;sending=true;send.setEnabled(false);send.setAlpha(0.55f);
        // Keep the editor and its input connection active while sending.
        // A new draft is not cleared by an older receipt.
        io.execute(()->{
            try{var r=call(CognitiveLotusClient.primary(target),"message",new JSONObject().put("address",target).put("requestId",id).put("text",outgoing));
                if(!target.equals(r.getString("address"))||!id.equals(r.getString("requestId"))||!"Received".equals(r.getString("status")))
                    throw new IllegalStateException("Room receipt mismatch");
                ui.post(()->{if(closed)return;pendingId="";pendingText="";pendingAddress="";if(input.getText().toString().equals(outgoing))input.setText("");status.setText("Received by room; native application pending.");});
            }catch(Exception e){ui.post(()->{if(!closed)status.setText("Send not confirmed. Tap Send to retry the same request.");});}
            finally{ui.post(()->{if(!closed){sending=false;send.setEnabled(true);send.setAlpha(1f);send.setText(pendingId.isEmpty()?"Send":"Retry");refresh();}});}
        });
    }
    @Override protected void onResume(){super.onResume();resumed=true;refresh();}
    @Override protected void onPause(){resumed=false;ui.removeCallbacks(refresh);super.onPause();}
    @Override protected void onDestroy(){closed=true;ui.removeCallbacksAndMessages(null);io.shutdownNow();super.onDestroy();}
}
