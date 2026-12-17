#!/usr/bin/env python3
import pathlib
import sys
import threading
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/"native/memory-fabric"))
from live_knowledge_broker import Broker

def rejected(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError("expected broker refusal")

b=Broker()
s=b.open()
rejected(lambda:b.open())
rejected(lambda:b.get("wrong"))
assert s.publish("local:service","before")==1
s.attach()
rejected(s.attach)
seen=[]
ready=threading.Event()
def publish(source,text):
    seen.append((source,text))
    ready.set()
    return True
worker=threading.Thread(target=s.retrieve,args=(publish,))
worker.start()
assert ready.wait(2)
ready.clear()
assert s.publish("axon:peer","during")==2
assert ready.wait(2)
b.close(s);worker.join(2)
assert not worker.is_alive() and seen==[("local:service","before"),("axon:peer","during")]
rejected(lambda:s.publish("axon:peer","late"))
rejected(lambda:b.get(s.id))
new=b.open()
assert new.id!=s.id
rejected(lambda:new.publish("service","x"*16385))
b.close(new)
print("rax_live_knowledge_broker=passed")
