package com.wds.sixstars.contextoverlay;
import java.util.*;

/** Chronological projections of fictional IDs, not copies of full posts. */
final class SpatialFeedSpace {
    static final int HOME=0,AUTHOR=1,COMMUNITY=2,TOPIC=3,CONCEPT=4;
    static final int SOCIAL=1,CONTENT=2,LEFT=-1,RIGHT=1;
    record Key(int kind,String value){}
    static final Key ROOT=new Key(HOME,"");
    record State(Key key,int first,int offset){}
    record Trail(State prior,int axis,int direction){}
    record Target(State state,boolean returning){}
    static final class Space {
        final Key key; private final int[] ids;
        Space(Key key,int[] ids){this.key=key;this.ids=ids;}
        int size(){return ids==null?SpatialSampleStore.COUNT:ids.length;}
        int idAt(int p){return ids==null?p:ids[p];}
        List<SpatialSampleStore.Post> page(int section){
            int start=section*SpatialSampleStore.PAGE;
            if(section<0||start>=size())return Collections.emptyList();
            ArrayList<SpatialSampleStore.Post> result=new ArrayList<>(SpatialSampleStore.PAGE);
            for(int p=start;p<Math.min(size(),start+SpatialSampleStore.PAGE);p++)result.add(SpatialSampleStore.get(idAt(p)));
            return Collections.unmodifiableList(result);
        }
    }
    static final Space HOME_SPACE=new Space(ROOT,null);
    static final class Index {
        private final Map<Key,Space> spaces;
        private Index(Map<Key,Space> spaces){this.spaces=spaces;}
        Space get(Key key){return key.equals(ROOT)?HOME_SPACE:spaces.get(key);}
        static Index build(){
            Map<Key,IntBuffer> building=new HashMap<>();
            for(int id=0;id<SpatialSampleStore.COUNT;id++){
                if((id&127)==0&&Thread.currentThread().isInterrupted())throw new java.util.concurrent.CancellationException();
                var p=SpatialSampleStore.identity(id);
                add(building,new Key(AUTHOR,p.handle()),id);
                add(building,new Key(COMMUNITY,p.community()),id);
                add(building,new Key(TOPIC,p.topic()),id);
                add(building,new Key(CONCEPT,p.bridge()),id);
            }
            Map<Key,Space> done=new HashMap<>();
            for(var e:building.entrySet())done.put(e.getKey(),new Space(e.getKey(),e.getValue().finish()));
            return new Index(Collections.unmodifiableMap(done));
        }
        private static void add(Map<Key,IntBuffer> map,Key key,int id){map.computeIfAbsent(key,k->new IntBuffer()).add(id);}
        List<Key> related(Key current,SpatialSampleStore.Identity anchor,int axis,int direction){
            Key narrow=axis==SOCIAL?new Key(AUTHOR,anchor.handle()):new Key(TOPIC,anchor.topic());
            Key broad=axis==SOCIAL?new Key(COMMUNITY,anchor.community()):new Key(CONCEPT,anchor.bridge());
            ArrayList<Key> candidates=new ArrayList<>();
            candidates.add(direction==LEFT?narrow:broad);candidates.add(direction==LEFT?broad:narrow);
            // Additional overlapping spaces derived from the current projection, never fabricated connections.
            Space source=get(current);
            if(source!=null&&source.size()>0){
                int step=Math.max(1,source.size()/64);
                for(int p=0;p<source.size()&&p/step<64;p+=step){
                    var id=SpatialSampleStore.identity(source.idAt(p));
                    Key a=axis==SOCIAL?new Key(AUTHOR,id.handle()):new Key(TOPIC,id.topic());
                    Key c=axis==SOCIAL?new Key(COMMUNITY,id.community()):new Key(CONCEPT,id.bridge());
                    if(!candidates.contains(a))candidates.add(a);
                    if(!candidates.contains(c))candidates.add(c);
                }
            }
            candidates.removeIf(k->k.equals(current)||get(k)==null);return candidates;
        }
    }
    private static final class IntBuffer {
        int[] data=new int[32];int count;
        void add(int id){if(count==data.length)data=Arrays.copyOf(data,count*2);data[count++]=id;}
        int[] finish(){return Arrays.copyOf(data,count);}
    }
    static Target target(Index index,Key current,SpatialSampleStore.Identity anchor,int axis,int direction,List<Trail> history){
        Trail last=history.isEmpty()?null:history.get(history.size()-1);
        if(last!=null&&last.axis()==axis&&last.direction()==-direction)return new Target(last.prior(),true);
        List<Key> candidates=index.related(current,anchor,axis,direction);
        Set<Key> visited=new HashSet<>();for(Trail trail:history)visited.add(trail.prior().key());
        for(Key key:candidates)if(!visited.contains(key))return new Target(new State(key,0,0),false);
        return candidates.isEmpty()?null:new Target(new State(candidates.get(0),0,0),false);
    }
    static float advance(float progress,float delta,int direction,int width){
        return Math.max(0,Math.min(width,progress+delta*direction));
    }
    static int boundary(float progress,int width){return Math.min(Math.max(0,width),Math.round(progress));}
    static boolean revealed(float x,float progress,int width,int direction){
        int edge=boundary(progress,width);
        return direction==LEFT?x<edge:x>=width-edge;
    }
}
