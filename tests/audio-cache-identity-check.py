"""Small offline regression for cached SHA-256 identity and invalidation."""
import hashlib
import importlib.util
import pathlib
import tempfile
from unittest.mock import patch

spec=importlib.util.spec_from_file_location("audio_identity",pathlib.Path(__file__).with_name("audio-cache-identity.py"))
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
with tempfile.TemporaryDirectory() as tmp:
    root=pathlib.Path(tmp);source=root/"source.bin";cache=root/"cache"
    source.write_bytes(b"initial")
    source=source.resolve(strict=True)
    expected=hashlib.sha256(b"initial").hexdigest()
    assert module.Fingerprints(cache).digest(source)==expected
    original=pathlib.Path.open
    def deny_source(self,*a,**kw):
        if self.resolve()==source: raise AssertionError("cached source reread")
        return original(self,*a,**kw)
    with patch.object(pathlib.Path,"open",deny_source):
        assert module.Fingerprints(cache).digest(source)==expected
        try:
            module.Fingerprints(cache,strict=True).digest(source)
        except AssertionError as e:
            assert str(e)=="cached source reread"
        else: raise AssertionError("strict mode failed to rehash")
    source.write_bytes(b"updated checkpoint")
    assert module.Fingerprints(cache).digest(source)==hashlib.sha256(b"updated checkpoint").hexdigest()
    assert module.Fingerprints(cache,strict=True).digest(source)==hashlib.sha256(b"updated checkpoint").hexdigest()
print("audio_cache_identity_validated=yes cache_reuse=yes changed_file_rehashed=yes strict_rehash=yes")
