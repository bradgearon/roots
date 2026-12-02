// Portable transcript qualification; no Windows APIs or Bluetooth device.
#include "../hfp_session.h"
#include <cassert>
#include <iostream>
using roots::hfp::Config;
using roots::hfp::Session;
static void next(Session& s,std::string_view command){
    auto actual=s.nextCommand();assert(actual&&*actual==command);assert(s.waiting());
}
static void ok(Session& s){s.consume("OK");assert(!s.waiting());}
static void fails(auto fn){bool caught=false;try{fn();}catch(const std::exception&){caught=true;}assert(caught);}
static void indicators(Session& s){
    next(s,"AT+CIND=?");
    s.consume("+CIND: (\"call\",(0,1)),(\"callsetup\",(0-3)),(\"service\",(0-1)),(\"signal\",(0-5)),(\"roam\",(0,1)),(\"battchg\",(0-5)),(\"callheld\",(0-2))");
    ok(s);
    next(s,"AT+CIND?");
    s.consume("+CIND: 0,0,0,0,0,2,0");
    // Realistic event interleaving: must not lose a call transition before OK.
    s.consume("+CIEV: 1,1");ok(s);assert(s.activeCall());
    assert(s.indicator("service")==0u&&s.indicator("battchg")==2u);
}
static void modern(){
    Session s;next(s,"AT+BRSF=16");
    fails([&]{(void)s.nextCommand();});
    s.consume("+BRSF: 3951");ok(s);assert(s.agFeatures()==3951&&s.codec()==1u);
    indicators(s);
    next(s,"AT+CMER=3,0,0,1,0");ok(s);assert(s.slcComplete()&&!s.ready());
    next(s,"AT+CMEE=1");s.consume("ERROR");assert(!s.waiting());
    next(s,"AT+VGM=15");ok(s);
    next(s,"AT+VGS=8");s.consume("+VGS: 4");ok(s);
    assert(s.ready()&&!s.nextCommand()&&s.speakerGain()==4);
    s.consume("+VGM: 0");assert(s.micGain()==0);
    s.consume("+VGM: 16");assert(s.micGain()==0);
    s.consume("+CIEV: 1,9");assert(s.activeCall());
    s.consume("+CIEV: 2,3");assert(s.indicator("callsetup")==3u);
    s.consume("+CIEV: 1,0");assert(!s.activeCall());
    assert(s.consume("+CLIP: \"private\"").empty());
    fails([&]{s.consume("+BCS: 2");});
}
static void legacy(){
    Config c;c.minimal=true;Session s(c);next(s,"AT+BRSF=0");
    s.consume("+BRSF: 3951");ok(s);indicators(s);
    next(s,"AT+CMER=3,0,0,1");ok(s);assert(s.ready()&&s.slcComplete());
    assert(!s.nextCommand());s.consume("+VGS: 1");assert(s.speakerGain()==8);
}
static void fallback(){
    Session s;next(s,"AT+BRSF=16");s.consume("+BRSF: 0");ok(s);indicators(s);
    next(s,"AT+CMER=3,0,0,1,0");s.consume("ERROR");assert(!s.slcComplete());
    next(s,"AT+CMER=3,0,0,1");ok(s);
    next(s,"AT+VGM=15");s.consume("ERROR");
    next(s,"AT+VGS=8");s.consume("ERROR");assert(s.ready()&&s.slcComplete());
}
static void codecs(bool peer){
    Config c;c.negotiateCvsd=true;Session s(c);
    next(s,"AT+BRSF=144");s.consume(peer?"+BRSF: 512":"+BRSF: 0");ok(s);
    assert(s.codecNegotiated()==peer);
    if(peer){next(s,"AT+BAC=1");ok(s);assert(!s.codec());}
    indicators(s);next(s,"AT+CMER=3,0,0,1,0");ok(s);
    next(s,"AT+VGM=15");ok(s);next(s,"AT+VGS=8");ok(s);
    if(peer){
        s.consume("+BCS: 2");next(s,"AT+BAC=1");ok(s);assert(!s.codec());
        s.consume("+BCS: 1");next(s,"AT+BCS=1");ok(s);assert(s.codec()==1u);
        s.consume("+BCS: 3");fails([&]{(void)s.nextCommand();});
    }else assert(s.codec()==1u);
}
static void invalid(){
    Session s;next(s,"AT+BRSF=16");fails([&]{s.consume("OK");});
    Session a;next(a,"AT+BRSF=16");fails([&]{a.consume("+BRSF: -1");});
    Session b;next(b,"AT+BRSF=16");b.consume("+BRSF: 0");ok(b);
    next(b,"AT+CIND=?");fails([&]{b.consume("+CIND: (\"call\",(0,1)),(\"call\",(0,1))");});
    Session d;next(d,"AT+BRSF=16");d.consume("+BRSF: 0");ok(d);
    next(d,"AT+CIND=?");d.consume("+CIND: (\"call\",(0,1)),(\"service\",(0,1))");ok(d);
    next(d,"AT+CIND?");fails([&]{d.consume("+CIND: 1");});
    assert(roots::hfp::applyGain(-32768,15)==-32768);
    assert(roots::hfp::applyGain(32767,0)==0);
    assert(roots::hfp::applyGain(30000,5)==10000);
}
int main(){
    modern();legacy();fallback();codecs(true);codecs(false);invalid();
    std::cout<<"HFP protocol transcript tests passed\n";
}
