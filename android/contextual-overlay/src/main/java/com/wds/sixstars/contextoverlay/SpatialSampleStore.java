package com.wds.sixstars.contextoverlay;

import java.util.*;

/** Entirely fictional, deterministic, random-access dataset. Never reads the Tree or network. */
final class SpatialSampleStore {
    static final int COUNT=24000, PAGE=30, CACHE_PAGES=7;
    static final long EPOCH=1796745600000L;
    record Post(int id,long observedMs,String author,String handle,String community,String topic,
                String body,String language,String localized,String understanding,int likes,int replies,int reposts) {
        String key(){return "sample:spatial:"+id;}
        String display(){return localized.isEmpty()?body:localized;}
    }
    record Match(Post post,String reason,double score){}
    record Neighbors(List<Match> community,List<Match> content){}
    private record Theme(String label,String[] groups,String[] bridges,String[] voices,String[] observations,String[] questions){}
    private static final Theme[] THEMES={
      new Theme("Night poetry",new String[]{"Moonlit writers","Independent artists"},new String[]{"Memory","Light","Solitude"},
        new String[]{"The last train","A rain-dark window","A streetlamp at midnight","The empty station","A letter never sent"},
        new String[]{"made the city feel like a poem with its final line missing.","seemed to hold a little of yesterday in its reflection.","reminded me that solitude can be spacious rather than empty.","left a pale line of light on the wet pavement.","felt like a small invitation to pay attention."},
        new String[]{"What image stays with you after a poem ends?","Can silence be a kind of company?","I want to write this without naming the emotion."}),
      new Theme("Ambient composition",new String[]{"Independent artists","Sound workshop"},new String[]{"Light","Silence","Memory"},
        new String[]{"A bowed vibraphone","A cello harmonic","A distant piano","A tape loop","A slow synth chord"},
        new String[]{"changed character when I let the decay finish.","worked better without the second melody.","seemed to create space rather than fill it.","made the unresolved note feel strangely welcoming.","sounded like the first light before sunrise."},
        new String[]{"How long would you let that note breathe?","I am trying to leave room for the listener.","The quiet part may be the most important part."}),
      new Theme("Urban gardening",new String[]{"Slow city","Field naturalists"},new String[]{"Growth","Care","Weather"},
        new String[]{"The basil on the balcony","A seed tray","A volunteer sunflower","The rain barrel","The little fig tree"},
        new String[]{"surprised me after a week of cold nights.","made me rethink how much water the soil really needs.","brought a tiny visitor this morning.","did better once I stopped fussing over it.","is turning this ordinary corner into a small ecosystem."},
        new String[]{"What is growing where you live?","I am keeping notes instead of chasing perfect results.","Small gardens teach patience."}),
      new Theme("Distributed systems",new String[]{"Local-first builders","Open source lab"},new String[]{"Networks","Growth","Memory"},
        new String[]{"The peer cache","A small local index","The retry queue","Our offline journal","A replicated log"},
        new String[]{"behaved much better once we separated discovery from transfer.","made the cold-start problem easier to measure.","exposed a subtle ordering bug during reconnection.","worked without keeping the entire history in RAM.","reminded me to make the failure path boring."},
        new String[]{"What happens when the last peer disappears?","Measure the slow path, not just the happy path.","I am testing this with a deliberately unreliable link."}),
      new Theme("Street photography",new String[]{"Slow city","Independent artists"},new String[]{"Light","Weather","Memory"},
        new String[]{"The reflection in a bus shelter","A shop window","The fog over the bridge","A bicycle in the rain","An empty cafe"},
        new String[]{"looked completely different when I moved two steps sideways.","had more character before I corrected the shadows.","made a familiar street feel unfamiliar.","caught the light for only a few seconds.","felt like a scene from a film nobody has made."},
        new String[]{"What would you leave outside the frame?","No filter could improve that particular light.","I am collecting ordinary moments this month."}),
      new Theme("Neuroscience notes",new String[]{"Open science circle","Local-first builders"},new String[]{"Networks","Memory","Growth"},
        new String[]{"A recurrent circuit","A short sensory trace","The glial response","A population of neurons","A sparse activity pattern"},
        new String[]{"made me question the difference between storage and reconstruction.","is easier to reason about when the measurement is explicit.","suggested another experiment rather than a conclusion.","was more interesting after we plotted the variability.","reminded me how much the surrounding environment matters."},
        new String[]{"Which observation would distinguish the two explanations?","The model is useful, but it is not the tissue.","I would love to see the raw traces before interpreting this."}),
      new Theme("Gentle cooking",new String[]{"Slow city","Kitchen exchange"},new String[]{"Care","Growth","Memory"},
        new String[]{"The roasted tomatoes","A pot of ginger broth","The first loaf","A spoonful of honey","The herbs from the garden"},
        new String[]{"needed less intervention than I expected.","made the kitchen smell like a place I remembered.","turned a simple meal into something worth sharing.","was better after resting for a while.","made me think about what makes food comforting."},
        new String[]{"What would you serve beside it?","I am writing the recipe down for a friend.","Simple ingredients can be surprisingly expressive."}),
      new Theme("Field astronomy",new String[]{"Field naturalists","Open science circle"},new String[]{"Light","Silence","Weather"},
        new String[]{"The moon through thin cloud","A meteor trail","The first view of Saturn","The winter sky","A long exposure"},
        new String[]{"was worth waiting outside for.","looked different after my eyes adjusted.","made the scale of the evening feel unfamiliar.","disappeared just as I reached for the camera.","made the city lights seem unusually close."},
        new String[]{"What did you see in the sky tonight?","I am learning to observe before photographing.","A little darkness changes what is visible."}),
      new Theme("Repair culture",new String[]{"Open source lab","Slow city"},new String[]{"Care","Networks","Growth"},
        new String[]{"A broken radio","The old keyboard","A worn-out hinge","A secondhand amplifier","A stubborn bicycle"},
        new String[]{"only needed one small part rather than a replacement.","was designed to be opened, which feels rare now.","taught me more about the mechanism than a new one would.","worked again after I cleaned the contacts.","made the case for keeping good repair notes."},
        new String[]{"Does anyone remember this design?","I am documenting the fix for the next person.","Repair is a kind of conversation with the maker."}),
      new Theme("Philosophy of attention",new String[]{"Moonlit writers","Open science circle"},new String[]{"Solitude","Silence","Care"},
        new String[]{"An unhurried conversation","The space between two thoughts","A walk without headphones","A quiet morning","A friend's question"},
        new String[]{"made me notice the difference between presence and information.","felt more meaningful than another hour of scrolling.","reminded me that attention is something we can offer.","seemed to open a new way of understanding the same thing.","made the ordinary feel less automatic."},
        new String[]{"What makes a moment feel fully inhabited?","Not everything needs an immediate response.","I want to notice what I usually pass by."})
    };
    private static final String[] NAMES={"Mira Vale","Ren Sato","Iona Reed","Tomas Aster","Aya Linden","Niko Moss","Lena Fern","Eli Rowan","June Bell","Noah Flint","Sora Finch","Ada Brook","Emi Wells","Kai Hart","Nina Clay","Owen Birch","Maya Lake","Leo Ash","Rin Grove","Iris Dawn","Hugo Rain","Yuna Field","Sam Wren","Tess Alder","Finn Cedar","Mina Sol","Arun Stone","Cleo Rivers","Jo Vale","Luca Frost"};
    // Handwritten entry sequence: concrete posts across distinct but connected communities.
    private static final String[] OPENING={
      "The moon was reflected in the train window, so for a few seconds there were two of them. I wonder which one my poem is about.",
      "I removed the final cello note from my piece this morning. The silence it left feels much more like the ending I was trying to write.",
      "A neighbor left a packet of seeds outside my door with no note. By spring we might have the same flowers on opposite sides of the street.",
      "A local-first application should feel as useful on a train with no signal as it does at home. Today I finally got the journal to open without waiting for the mesh.",
      "Photographed a puddle outside the station before sunrise. It was the only place on the street where you could see the whole sky.",
      "A useful question for today's neural recording: does the pattern survive because the individual cells remember it, or because their relationships reconstruct it?",
      "I made a pot of tomato broth for the neighbor who gave me those seeds. There is something lovely about exchanging things that took time to grow.",
      "I stood outside long enough for my eyes to adjust. The dark space between the stars became less empty. I wish I could put that change into a photograph.",
      "The old radio came back to life after replacing one capacitor. The sound is imperfect, but I like hearing a machine continue a conversation it began decades ago.",
      "A friend listened while I tried to explain something I couldn't quite put into words. I think the attention mattered more than the answer."
    };
    private static final String[] CONTEXT={
      "I put a note about it in my journal.","This is a small detail from today's experiment.",
      "It was not what I expected this morning.","I came back to it after dinner and noticed something different.",
      "I would like to revisit this in a few weeks.","There is probably a better way to describe it.",
      "A friend asked me about this earlier.","I almost overlooked it on the first attempt.",
      "I am curious what other people would notice.","It took several tries to get to this point.",
      "This feels more useful than my original plan.","I saved a rough note rather than polishing it.",
      "The first attempt was completely different.","I wish I had noticed this sooner.",
      "A tiny detail, but worth remembering.","I am keeping the original version for comparison."
    };
    private static final String[][] JP={
      {"雨上がりの街灯が、昨日の記憶を少しだけ残している気がした。","The streetlamp after the rain seemed to hold a little of yesterday."},
      {"音が消えるまで待ってみたら、静けさも曲の一部だった。","When I waited for the sound to disappear, the silence became part of the music."},
      {"小さな芽を見つけた。急がなくても、ちゃんと育っている。","I found a tiny sprout. It is growing without needing to hurry."}};
    private static final String[][] FR={
      {"La lumière dans la vitre change tout le paysage.","The light in the window changes the entire landscape."},
      {"Un peu de silence laisse respirer la mélodie.","A little silence lets the melody breathe."}};
    private static int pick(int id,int salt,int n){long x=(id+1L)*0x9e3779b97f4a7c15L+salt*0x632be59bd9b4e019L;x^=x>>>30;x*=0xbf58476d1ce4e5b9L;x^=x>>>27;x*=0x94d049bb133111ebL;x^=x>>>31;return (int)Math.floorMod(x,(long)n);}
    private static String take(String[] values,int id,int salt){return values[pick(id,salt,values.length)];}
    record Identity(int person,int theme,String handle,String community,String topic,String bridge){}
    private static final String[] HANDLES=Arrays.stream(NAMES).map(n->"@sample_"+n.toLowerCase(Locale.ROOT).replace(' ','_')).toArray(String[]::new);
    static Identity identity(int id){
        if(id<0||id>=COUNT)throw new IndexOutOfBoundsException();
        int person=id<OPENING.length?id:pick(id,1,NAMES.length),primary=person%THEMES.length;
        int themeId=id>=OPENING.length&&pick(id,2,5)==0?(primary+1+pick(id,3,THEMES.length-1))%THEMES.length:primary;
        Theme theme=THEMES[themeId],home=THEMES[primary];
        return new Identity(person,themeId,HANDLES[person],take(home.groups,person,4),theme.label,take(theme.bridges,id,5));
    }
    static Post get(int id){
        Identity identity=identity(id);
        int person=identity.person(),themeId=identity.theme();Theme theme=THEMES[themeId];
        String community=identity.community(),bridge=identity.bridge();
        String body=take(theme.voices,id,6)+" "+take(theme.observations,id,7)+" "+take(theme.questions,id,8);
        if(id<OPENING.length)body=OPENING[id];
        else if(pick(id,13,4)!=0)body+=" "+take(CONTEXT,id,14);
        String language="en", localized="";
        if(id>=OPENING.length&&pick(id,9,8)==0&&(themeId==0||themeId==1||themeId==2)){
            String[] pair=JP[themeId];body=pair[0];localized=pair[1];language="ja";
        }else if(id>=OPENING.length&&pick(id,9,9)==0&&(themeId==4||themeId==1)){
            String[] pair=FR[themeId==4?0:1];body=pair[0];localized=pair[1];language="fr";
        }
        String author=NAMES[person],handle=identity.handle();
        return new Post(id,EPOCH-id*173000L-pick(id,15,120000),author,handle,community,theme.label,body,language,localized,bridge,
                pick(id,10,400),pick(id,11,30),pick(id,12,60));
    }
    static List<Post> page(int section){
        if(section<0||section>=(COUNT+PAGE-1)/PAGE)return Collections.emptyList();
        ArrayList<Post> out=new ArrayList<>(PAGE);
        for(int id=section*PAGE;id<Math.min(COUNT,(section+1)*PAGE);id++)out.add(get(id));
        return Collections.unmodifiableList(out);
    }
    /** Compact synthetic graph: recurring authors, communities, topics and shared conceptual bridges.
     * Candidate retrieval is bounded and independent of the vertical cache. No invented links to real accounts. */
    static Neighbors neighbors(Post anchor){
        ArrayList<Match> community=new ArrayList<>(),content=new ArrayList<>();
        // Co-prime stride walks a representative slice of the corpus without allocating it.
        for(int i=1;i<=720;i++){
            if(Thread.currentThread().isInterrupted())return new Neighbors(Collections.emptyList(),Collections.emptyList());
            Post p=get((anchor.id()+i*997)%COUNT);
            if(p.id()==anchor.id())continue;
            boolean author=p.handle().equals(anchor.handle()), group=p.community().equals(anchor.community());
            boolean topic=p.topic().equals(anchor.topic()), bridge=p.understanding().equals(anchor.understanding());
            if(author||group)community.add(new Match(p,author?"Same author":"Shared community",(author?4:0)+(group?3:0)+(topic?0:1)));
            if(topic||bridge)content.add(new Match(p,topic?"Shared topic":"Concept · "+p.understanding(),(topic?4:0)+(bridge?3:0)+(group?0:1)));
        }
        return new Neighbors(diverse(community,true),diverse(content,false));
    }
    private static List<Match> diverse(ArrayList<Match> items,boolean social){
        items.sort(Comparator.comparingDouble(Match::score).reversed().thenComparingInt(m->m.post().id()));
        ArrayList<Match> out=new ArrayList<>(20);HashMap<String,Integer> used=new HashMap<>();HashSet<String> bodies=new HashSet<>();
        for(Match m:items){
            String key=social?m.post().handle():m.post().topic();
            if(used.getOrDefault(key,0)>=(social?4:7)||!bodies.add(m.post().display()))continue;
            out.add(m);used.merge(key,1,Integer::sum);if(out.size()==20)break;
        }
        // Even a narrow topic can have many legitimate observations; fill spare slots, not fabricated edges.
        for(Match m:items){if(out.size()==20)break;if(bodies.add(m.post().display()))out.add(m);}
        return Collections.unmodifiableList(out);
    }
}
