"""Private request-scoped ingress between authorized services and a RAX owner.

No URLs, credentials, remote peer discovery, or model-controlled actions.
The authenticated caller supplies already retrieved evidence.
"""
import collections
import threading
import time
import uuid

class Session:
    def __init__(self, ttl):
        self.id = uuid.uuid4().hex
        self.deadline = time.monotonic() + ttl
        self.condition = threading.Condition()
        self.queue = collections.deque()
        self.closed = False
        self.attached = False
        self.bytes = 0
        self.accepted = 0

    def live(self):
        return not self.closed and time.monotonic() < self.deadline

    def publish(self, source, content):
        if not isinstance(source, str) or not isinstance(content, str):
            raise ValueError("knowledge must be source-labelled text")
        a, b = source.encode("utf-8"), content.encode("utf-8")
        if not 0 < len(a) <= 512 or not 0 < len(b) <= 16384 or b"\0" in a or b"\0" in b:
            raise ValueError("knowledge extent")
        with self.condition:
            if not self.live():
                raise ValueError("knowledge request expired or closed")
            if self.accepted >= 64 or self.bytes + len(a) + len(b) > 256 * 1024:
                raise ValueError("knowledge request budget")
            self.queue.append((source, content))
            self.bytes += len(a) + len(b)
            self.accepted += 1
            self.condition.notify()
            return self.accepted

    def attach(self):
        with self.condition:
            if not self.live() or self.attached:
                raise ValueError("knowledge request unavailable")
            self.attached = True

    def retrieve(self, publish):
        while True:
            with self.condition:
                while self.live() and not self.queue:
                    self.condition.wait(min(0.25, max(0, self.deadline-time.monotonic())))
                if not self.live():
                    return
                source, content = self.queue.popleft()
            if not publish(source, content):
                return

    def close(self):
        with self.condition:
            self.closed = True
            self.queue.clear()
            self.condition.notify_all()

class Broker:
    def __init__(self):
        self.lock = threading.Lock()
        self.current = None

    def open(self, ttl=120):
        if type(ttl) is not int or not 1 <= ttl <= 600:
            raise ValueError("knowledge deadline")
        with self.lock:
            if self.current and self.current.live():
                raise ValueError("another knowledge request is open")
            if self.current:
                self.current.close()
            self.current = Session(ttl)
            return self.current

    def get(self, request):
        if not isinstance(request, str):
            raise ValueError("knowledge request identity")
        with self.lock:
            if not self.current or self.current.id != request or not self.current.live():
                raise ValueError("unknown or retired knowledge request")
            return self.current

    def close(self, session):
        session.close()
        with self.lock:
            if self.current is session:
                self.current = None
