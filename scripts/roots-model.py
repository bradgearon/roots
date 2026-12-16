#!/usr/bin/env python3
"""One local model plan: qualify, optionally encode RCT, prepare arrays, replay.
No automatic lossy conversion. A plan is local trusted configuration, not a
portable executable or a network authority. Native verification stays enabled.
"""
import argparse
import concurrent.futures
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
import struct

ROOT=Path(__file__).resolve().parents[1]
MIB=1024**2
PROMPT="Write a short C++ hello world."
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
opt=module("roots_optimizer",ROOT/"scripts/roots-optimize.py")
gguf=module("roots_catalog",ROOT/"native/computational-tensor/spark-fixture.py")

def require(ok,message):
    if not ok:raise ValueError(message)

_progress_enabled=os.environ.get("ROOTS_PROGRESS")=="1"
_progress_lock=threading.Lock()
def progress(kind,*values):
    if not _progress_enabled:return
    with _progress_lock:
        print("roots_progress\t"+kind+"\t"+"\t".join(str(v).replace("\t"," ").replace("\r"," ").replace("\n"," ") for v in values),flush=True)

def stage(number,title,detail):
    progress("stage",number,10,title,detail)

def sha(path):
    return opt.identity(path,True)["sha256"]

def tracked_hash(path,detail):
    # Preserve the existing identity schema, while exposing actual bytes hashed.
    p=Path(path).resolve(strict=True)
    before=opt.identity(p);h=hashlib.sha256();done=0;last=0
    with p.open("rb") as f:
        for data in iter(lambda:f.read(8*MIB),b""):
            h.update(data);done+=len(data)
            now=time.monotonic()
            if now-last>=.25 or done==before["bytes"]:
                progress("units",done,before["bytes"],detail);last=now
    require(done==before["bytes"] and opt.identity(p)==before,"file changed during hashing")
    return dict(before,sha256=h.hexdigest())

def snapshot_copy(source,destination,size):
    done=0;last=0
    with source.open("rb") as src,destination.open("xb") as dst:
        for data in iter(lambda:src.read(8*MIB),b""):
            dst.write(data);done+=len(data)
            now=time.monotonic()
            if now-last>=.25 or done==size:
                progress("units",done,size,"Copying immutable GGUF snapshot");last=now
    require(done==size,"snapshot extent changed")

def atomic_json(path,value):
    fd,name=tempfile.mkstemp(prefix=path.name+".",dir=path.parent)
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as f:
            json.dump(value,f,indent=2,sort_keys=True);f.write("\n");f.flush();os.fsync(f.fileno())
        os.replace(name,path)
    finally:
        Path(name).unlink(missing_ok=True)

def model_cache():
    if os.environ.get("ROOTS_MODEL_CACHE"):
        return Path(os.environ["ROOTS_MODEL_CACHE"]).expanduser()
    settings=Path.home()/".roots"/"model-settings.json"
    if settings.is_file():
        return Path(json.loads(settings.read_text(encoding="utf-8"))["cache"])
    return ROOT/"build/model-cache"

def cache_setting(a):
    if a.directory is not None:
        settings=Path.home()/".roots"/"model-settings.json"
        settings.parent.mkdir(parents=True,exist_ok=True)
        cache=a.directory.expanduser().resolve()
        cache.mkdir(parents=True,exist_ok=True)
        atomic_json(settings,{"cache":str(cache)})
    print(str(model_cache()))
    return 0

def model_work_root(cache):
    cache=cache.expanduser().resolve()
    configured=os.environ.get("ROOTS_MODEL_WORK")
    return Path(configured).expanduser().resolve() if configured else cache.parent/(cache.name+".work")

def bundle_name(name):
    require(bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}",name)),"model name must be 1..96 letters, digits, dots, underscores or hyphens")
    return name.casefold()

def default_bundle_name(source):
    stem=re.sub(r"[^A-Za-z0-9_.-]+","-",Path(source).stem).strip(".-_")
    require(stem,"supply --name for this model")
    return stem[:80]+"-"+hashlib.sha256(stem.encode()).hexdigest()[:8] if len(stem)>96 else stem

def package_entries(package):
    # The package manifest, not the directory listing, determines the
    # executable payload. Never archive calibration, logs or unused matrices.
    manifest=package/"package.rct"
    require(manifest.stat().st_size<=8*MIB,"RCT manifest extent")
    with manifest.open("r",encoding="ascii") as stream:
        header=stream.readline().split()
        require(len(header)==7 and header[0] in ("RPK1","RPK2"),"RCT package manifest")
        count=int(header[6]);base_size=int(header[2]);selection_size=int(header[4])
        require(1<=count<=2048 and 0<base_size<=64*1024**3 and 0<selection_size<=MIB,"RCT manifest geometry")
        entries={"base.gguf":base_size,"selection.txt":selection_size,"package.rct":manifest.stat().st_size}
        for _ in range(count):
            fields_=stream.readline().split()
            require(len(fields_)==3,"RCT matrix manifest")
            i,n=int(fields_[0]),int(fields_[1])
            name=f"weights/{i}.rwm"
            require(0<=i<2048 and 0<n<=256*MIB and name not in entries,"RCT matrix extent")
            entries[name]=n
    compact=package/"compact.zero-blocks"
    if compact.is_file():
        require(0<compact.stat().st_size<=8*MIB,"compact block table extent")
        entries["compact.zero-blocks"]=compact.stat().st_size
    for name,n in entries.items():
        require((package/name).is_file() and (package/name).stat().st_size==n,"RCT package entry extent: "+name)
    return entries

def bundle_metadata(path):
    with zipfile.ZipFile(path,"r") as archive:
        info=archive.getinfo("model.plan.json")
        require(info.file_size<=4*MIB,"RCT bundle plan extent")
        data=json.loads(archive.read(info))
        require(data.get("bundle_schema")==1 and data["config"]["format"]=="rct","RCT bundle format")
        return data

def link_or_copy(source,destination):
    # Completed immutable compiler artifacts can share their filesystem
    # allocation. Cross-volume recovery still works by copying.
    try:os.link(source,destination)
    except OSError:shutil.copyfile(source,destination)

def remember_bundle_package(cache,plan,package):
    # A locally compiled package already exists on disk. Keep its location
    # outside the publication directory so the first launch can reuse it
    # without a second full model copy. The bundle is still independently
    # recoverable if that workspace is removed.
    directory=model_work_root(cache)/"runtime-sources"
    try:
        directory.mkdir(parents=True,exist_ok=True)
        atomic_json(directory/(plan["package_sha256"]+".json"),{"package":str(package)})
    except OSError as ex:
        print("roots_model_source_cache_unavailable="+str(ex),file=sys.stderr,flush=True)

def publish_bundle(cache,name,plan):
    cache=cache.expanduser().resolve();cache.mkdir(parents=True,exist_ok=True)
    source=plan["config"]["source"]["path"]
    name=bundle_name(name or default_bundle_name(source))
    target=cache/(name+".rct")
    package=Path(plan["package"]).resolve(strict=True)
    require(sha(package/"package.rct")==plan["package_sha256"],"RCT package manifest identity")
    if target.exists():
        previous=bundle_metadata(target)
        require(previous["config"]["source"].get("sha256")==plan["config"]["source"].get("sha256"),
            "model name already belongs to different source weights; choose --name")
        if previous["package_sha256"]==plan["package_sha256"] and previous["config"]==plan["config"] and previous["args"]==plan["args"]:
            remember_bundle_package(cache,plan,package)
            return target
    try:entries=package_entries(package)
    except (OSError,ValueError):
        # The successful compiler workspace may no longer contain RWM files.
        # Reuse an existing bundle only for explicit republication, never
        # reencode the model to change its name.
        for existing in cache.glob("*.rct"):
            try:
                old=bundle_metadata(existing)
                if old["package_sha256"]==plan["package_sha256"] and old["config"]==plan["config"] and old["args"]==plan["args"]:
                    restored=json.loads(materialize_bundle(existing,cache).read_text(encoding="utf-8"))
                    package=Path(restored["package"]);entries=package_entries(package);break
            except (OSError,ValueError,KeyError,zipfile.BadZipFile):continue
        else:raise
    chosen=[x for x in plan["candidates"] if x["label"]==plan["route"] and x["args"]==plan["args"] and x["package"]==plan["package"] and not x.get("benchmark_only")]
    require(len(chosen)==1,"RCT bundle selected route contract")
    # Only the selected executable route is needed. Absolute paths in
    # config remain provenance, not embedded package dependencies.
    data=dict(plan,bundle_schema=1,model_name=name,package="package",
        candidates=[dict(chosen[0],package="package")],bundle_entries=entries)
    payload=json.dumps(data,sort_keys=True,ensure_ascii=False).encode("utf-8")
    require(len(payload)<=4*MIB,"RCT bundle plan extent")
    fd,temp=tempfile.mkstemp(prefix="."+name+"-",suffix=".tmp",dir=cache);os.close(fd)
    try:
        # Store already-compressed data verbatim. ZIP64 supplies a directory
        # and large-file offsets, not a second compression codec.
        with zipfile.ZipFile(temp,"w",compression=zipfile.ZIP_STORED,allowZip64=True) as archive:
            archive.writestr("model.plan.json",payload)
            for member in entries:
                archive.write(package/member,"package/"+member)
        with open(temp,"r+b") as stream:os.fsync(stream.fileno())
        os.replace(temp,target)
    finally:
        Path(temp).unlink(missing_ok=True)
    remember_bundle_package(cache,data,package)
    return target

def materialize_bundle(path,cache):
    path=path.resolve(strict=True)
    data=bundle_metadata(path)
    entries=data["bundle_entries"]
    allowed={"base.gguf","selection.txt","package.rct","compact.zero-blocks"}
    require(isinstance(entries,dict) and 3<=len(entries)<=2052 and
        all(n in entries for n in ("base.gguf","selection.txt","package.rct")) and
        all((n in allowed or re.fullmatch(r"weights/[0-9]{1,4}\.rwm",n)) and
            isinstance(size,int) and 0<size<=64*1024**3 for n,size in entries.items()),"RCT bundle member geometry")
    with zipfile.ZipFile(path,"r") as archive:
        infos=archive.infolist()
        expected={"model.plan.json",*("package/"+n for n in entries)}
        require(len(infos)==len(expected) and {i.filename for i in infos}==expected,"RCT bundle directory")
        require(all(i.compress_type==zipfile.ZIP_STORED and not i.is_dir() for i in infos),"RCT bundle requires stored entries")
        for n,size in entries.items():
            require(archive.getinfo("package/"+n).file_size==size,"RCT bundle member extent")
        # Avoid re-extracting a large immutable bundle on every launch.
        # The native loader still checks the actual package manifest/archives.
        stamp=path.stat()
        key=hashlib.sha256(json.dumps([str(path),stamp.st_size,stamp.st_mtime_ns,data["package_sha256"],
            [(i.filename,i.CRC,i.file_size) for i in infos]],sort_keys=True).encode()).hexdigest()
        work=model_work_root(cache)
        root=work/"runtime";root.mkdir(parents=True,exist_ok=True)
        # Prefer the already compiled local package over copying it out of
        # the container. Never use a missing/mismatched source workspace.
        source_receipt=work/"runtime-sources"/(data["package_sha256"]+".json")
        if source_receipt.is_file():
            try:
                source=Path(json.loads(source_receipt.read_text(encoding="utf-8"))["package"]).resolve(strict=True)
                require(sha(source/"package.rct")==data["package_sha256"] and package_entries(source)==entries,
                    "local package identity")
                local=work/"runtime-plans";local.mkdir(parents=True,exist_ok=True)
                plan=local/(key+".json");package=str(source)
                restored=dict(data,package=package,candidates=[dict(x,package=package) for x in data["candidates"]])
                if not plan.is_file():atomic_json(plan,restored)
                else:
                    prior=json.loads(plan.read_text(encoding="utf-8"))
                    if prior!=restored:atomic_json(plan,restored)
                return plan
            except (ValueError,OSError,KeyError,TypeError):
                pass
        destination=root/key;result=destination/"model.plan.json"
        if result.is_file():
            try:
                existing=json.loads(result.read_text(encoding="utf-8"))
                require(existing["package_sha256"]==data["package_sha256"],"cached bundle identity")
                require(sha(destination/"package/package.rct")==data["package_sha256"],"cached bundle manifest")
                require(package_entries(destination/"package")==entries,"cached bundle extent")
                return result
            except (ValueError,OSError,KeyError,TypeError):
                raise ValueError("cached runtime package invalid; remove "+str(destination)+" and reopen the bundle")
        temp=Path(tempfile.mkdtemp(prefix="unpack-",dir=root))
        try:
            print("roots_model_materialize=yes first_open=yes file="+str(path),file=sys.stderr,flush=True)
            for n in entries:
                out=temp/"package"/n
                out.parent.mkdir(parents=True,exist_ok=True)
                with archive.open("package/"+n) as src,out.open("xb") as dst:
                    shutil.copyfileobj(src,dst,8*MIB)
            require(package_entries(temp/"package")==entries and sha(temp/"package/package.rct")==data["package_sha256"],"RCT bundle package identity")
            package=str(destination/"package")
            restored=dict(data,package=package,candidates=[dict(x,package=package) for x in data["candidates"]])
            atomic_json(temp/"model.plan.json",restored)
            try:temp.rename(destination)
            except OSError:
                if not result.is_file():raise
        finally:
            if temp.exists():shutil.rmtree(temp)
        require(result.is_file(),"RCT runtime package publication")
        return result

def direct_bundle_plan(path,cache):
    """Open packed RWM members by offsets. Only legacy GGUF/manifest
    consumers still need ordinary files; never extract individual matrices."""
    path=path.resolve(strict=True);data=bundle_metadata(path);entries=data["bundle_entries"]
    stamp=path.stat();matrices=[];metadata=[]
    required={"base.gguf","selection.txt","package.rct"}
    require(isinstance(entries,dict) and required<=entries.keys() and 3<=len(entries)<=2052,"RCT direct member inventory")
    with zipfile.ZipFile(path,"r") as archive,path.open("rb") as raw:
        infos=archive.infolist()
        expected={"model.plan.json",*("package/"+n for n in entries)}
        require(len(infos)==len(expected) and {i.filename for i in infos}==expected,"RCT direct bundle directory")
        for n,size in entries.items():
            m=re.fullmatch(r"weights/([0-9]{1,4})\.rwm",n)
            require((m or n in required or n=="compact.zero-blocks") and isinstance(size,int) and 0<size<=64*1024**3,"RCT direct member geometry")
            i=archive.getinfo("package/"+n)
            require(i.compress_type==zipfile.ZIP_STORED and not i.flag_bits&1 and i.file_size==i.compress_size==size,"RCT direct stored extent")
            if not m:metadata.append(n);continue
            require(int(m[1])<2048 and 40<=size<=256*MIB,"RCT direct matrix extent")
            raw.seek(i.header_offset)
            header=raw.read(30)
            require(len(header)==30,"RCT local header extent")
            sig,version,flags,codec,mt,md,crc,cs,us,nlen,elen=struct.unpack("<4s5H3I2H",header)
            require(sig==b"PK\x03\x04" and codec==0 and not flags&1,"RCT local stored header")
            require(raw.read(nlen)==i.filename.encode("utf-8"),"RCT local member name")
            offset=i.header_offset+30+nlen+elen
            require(offset<=stamp.st_size and size<=stamp.st_size-offset,"RCT direct file extent")
            matrices.append(dict(id=int(m[1]),offset=offset,bytes=size))
        require(matrices,"RCT direct bundle contains no matrices")
        key=hashlib.sha256(json.dumps([str(path),stamp.st_size,stamp.st_mtime_ns,data["package_sha256"],
            [(i.filename,i.CRC,i.file_size) for i in infos]],sort_keys=True).encode()).hexdigest()
        work=model_work_root(cache)
        root=work/"direct-runtime";root.mkdir(parents=True,exist_ok=True)
        dest=root/key;result=dest/"model.plan.json"
        def usable(package):
            return (sha(package/"package.rct")==data["package_sha256"] and
                all((package/n).is_file() and (package/n).stat().st_size==entries[n] for n in metadata))
        if result.is_file():
            old=json.loads(result.read_text(encoding="utf-8"))
            if old.get("bundle_index")==str(dest/"bundle-index.json") and (dest/"bundle-index.json").is_file():
                try:
                    if usable(Path(old["package"])):return result
                except (OSError,ValueError,KeyError):pass
            # A removed local compilation workspace must not prevent reopen.
            # Rebuild in a fresh sibling, then use its unique plan path.
            dest=root/(key+"-"+str(time.time_ns()));result=dest/"model.plan.json"
        local=None
        receipt=work/"runtime-sources"/(data["package_sha256"]+".json")
        if receipt.is_file():
            try:
                candidate=Path(json.loads(receipt.read_text(encoding="utf-8"))["package"]).resolve(strict=True)
                if usable(candidate):local=candidate
            except (OSError,ValueError,KeyError,TypeError):pass
        temp=Path(tempfile.mkdtemp(prefix="open-",dir=root))
        try:
            if local is None:
                # This is only the base GGUF and legacy metadata adapter.
                # RWM archives remain in the mapped .rct container.
                for n in metadata:
                    out=temp/"package"/n;out.parent.mkdir(parents=True,exist_ok=True)
                    with archive.open("package/"+n) as src,out.open("xb") as dst:shutil.copyfileobj(src,dst,8*MIB)
                require(usable(temp/"package"),"RCT direct base/manifest identity")
                local=dest/"package"
            require(path.stat().st_size==stamp.st_size and path.stat().st_mtime_ns==stamp.st_mtime_ns,"RCT bundle changed during open")
            index=dest/"bundle-index.json"
            atomic_json(temp/"bundle-index.json",dict(schema=1,bundle=str(path),bytes=stamp.st_size,matrices=matrices))
            restored=dict(data,package=str(local),bundle_index=str(index),
                candidates=[dict(x,package=str(local)) for x in data["candidates"]])
            atomic_json(temp/"model.plan.json",restored)
            try:temp.rename(dest)
            except OSError:
                if not result.is_file():raise
            print(f"roots_rct_direct_bundle=yes matrices={len(matrices)} extracted_matrix_files=0 base_adapter=yes",file=sys.stderr,flush=True)
            return result
        finally:
            if temp.exists():shutil.rmtree(temp)

def bundle_path(cache,name):
    if not name:return None
    explicit=Path(name).expanduser()
    if explicit.suffix.casefold()==".rct" and explicit.is_file():return explicit.resolve()
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}",name):
        p=cache/(name.casefold().removesuffix(".rct")+".rct")
        if p.is_file():return p
    return None

def pack_model(a):
    cache=a.cache.expanduser().resolve()
    require(not (a.model and a.plan),"choose model name or explicit legacy plan")
    existing=bundle_path(cache,a.model)
    if existing and (not a.name or existing.stem==bundle_name(a.name)):
        print(str(existing));return 0
    if a.plan:plan=a.plan.resolve(strict=True)
    elif existing:plan=materialize_bundle(existing,cache)
    else:plan=resolve_model_plan(cache,a.model)
    if plan.suffix.casefold()==".rct":plan=materialize_bundle(plan,cache)
    data=json.loads(plan.read_text(encoding="utf-8"))
    target=publish_bundle(cache,a.name or (a.model if a.model and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}",a.model) else None),data)
    print(str(target));return 0

def alias_file(cache,name):
    require(bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}",name)),"model name must be 1..96 letters, digits, dots, underscores or hyphens")
    return cache/"aliases"/(name.casefold()+".json")

def register_plan(cache,name,plan):
    if not name:return
    path=alias_file(cache,name)
    path.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(path,{"name":name,"plan":str(plan.resolve().relative_to(cache.resolve()))})

def published_plans(cache):
    for path in sorted(cache.glob("*/model.plan.json")):
        try:
            p=json.loads(path.read_text(encoding="utf-8"))
            c=p["config"]
            if c["format"]!="rct" or not (Path(p["package"])/"package.rct").is_file():continue
            yield path,p
        except (ValueError,OSError,KeyError,TypeError):
            continue

def resolve_model_plan(cache,name,native_offsets=False):
    cache=cache.expanduser().resolve()
    opener=direct_bundle_plan if native_offsets else materialize_bundle
    direct=bundle_path(cache,name)
    if direct:return opener(direct,cache)
    if not name:
        bundles=sorted(cache.glob("*.rct"))
        if len(bundles)==1:return opener(bundles[0],cache)
        require(not bundles,"multiple compiled models found; specify a model name")
    if name and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}",name):
        alias=alias_file(cache,name)
        if alias.is_file():
            p=(cache/json.loads(alias.read_text(encoding="utf-8"))["plan"]).resolve()
            require(p.is_relative_to(cache) and p.is_file(),"registered model plan missing")
            return p
    rows=[]
    for path,p in published_plans(cache):
        source=Path(p["config"]["source"]["path"])
        if not name or name.casefold() in (source.name.casefold(),source.stem.casefold()):
            rows.append((path,p,source))
    require(rows,"no published RCT model matches; use roots models or roots compile MODEL --name NAME")
    require(len({str(source).casefold() for _,_,source in rows})==1,"multiple models found; specify an exact registered name")
    return max(rows,key=lambda row:(bool(row[1].get("cold_qualification")),row[0].stat().st_mtime_ns))[0]

def list_models(a):
    cache=a.cache.expanduser().resolve()
    aliases={}
    for path in sorted((cache/"aliases").glob("*.json")):
        try:
            data=json.loads(path.read_text(encoding="utf-8"))
            target=(cache/data["plan"]).resolve()
            if target.is_relative_to(cache):aliases.setdefault(target,[]).append(data["name"])
        except (OSError,ValueError,KeyError,TypeError):continue
    rows=[]
    bundled_sources=set()
    for path in sorted(cache.glob("*.rct")):
        try:
            p=bundle_metadata(path);c=p["config"];bundled_sources.add(c["source"]["path"])
            rows.append(dict(name=path.stem,aliases=[],format="rct",resident_qualified=bool(p.get("cold_qualification")),
                selected_matrices=p.get("quality",{}).get("selected_matrices"),plan=str(path)))
        except (ValueError,OSError,KeyError,TypeError,zipfile.BadZipFile):
            print("roots_model_bundle_invalid="+str(path),file=sys.stderr,flush=True)
    for path,p in published_plans(cache):
        c=p["config"]
        if c["source"]["path"] in bundled_sources:continue
        rows.append(dict(name=Path(c["source"]["path"]).stem,aliases=aliases.get(path.resolve(),[]),
            format="rct",resident_qualified=bool(p.get("cold_qualification")),selected_matrices=p.get("quality",{}).get("selected_matrices"),plan=str(path)))
    if a.json:print(json.dumps(rows))
    else:
        for row in rows:
            names=", ".join(row["aliases"]) or row["name"]
            print(f"{names}  RCT  matrices={row['selected_matrices']}  resident_qualified={row['resident_qualified']}")
        if not rows:print("No published RCT models. Use roots compile MODEL --name NAME.")
    return 0

def native_executable(name,explicit=None):
    if name=="roots-rax-host":
        sys.path.insert(0,str(ROOT/"native/memory-fabric"))
        from rax_host_build import resolve_rax_host
        return resolve_rax_host(explicit)
    if explicit:return Path(explicit).resolve(strict=True)
    suffix=".exe" if os.name=="nt" else ""
    for directory in (ROOT/"build/rct/Release",ROOT/"build/rct",ROOT/"build/rax-live/Release",ROOT/"build/rax-live"):
        candidate=directory/(name+suffix)
        if candidate.is_file():return candidate.resolve()
    value=shutil.which(name+suffix)
    if value:return Path(value).resolve()
    raise ValueError(f"{name} native backend not installed; specify --host or add it to PATH")

def normal_runtime_policy(env,full_audit=False):
    if not full_audit:
        # Opt-in memoization; its qualification can otherwise generate
        # three entire responses before the server accepts a request.
        env.setdefault("ROOTS_RAX_OPERATION_MEMO_MIB","0")
        env.setdefault("ROOTS_RAX_PROMPT_MEMO_MIB","0")
        env.setdefault("ROOTS_RCT_RUNTIME_AUDIT","0")
    return env

def extract_quality_matrices(bundle,package,weights):
    # The native quality probe still takes a directory of RWM files.
    # Derive the exact inventory from selection.txt, not a ZIP name scan.
    data=bundle_metadata(bundle);entries=data["bundle_entries"]
    selection=(package/"selection.txt").read_text(encoding="ascii").splitlines()
    require(selection and selection[0]==f"RWC1 {len(selection)-1}" and 1<=len(selection)-1<=2048,"quality selection inventory")
    expected={}
    for row in selection[1:]:
        fields_=row.split()
        require(len(fields_)==8 and fields_[0].isdigit(),"quality matrix selection record")
        i=int(fields_[0])
        require(0<=i<2048 and i not in expected,"quality matrix ID")
        name=f"weights/{i}.rwm"
        require(name in entries,"RCT bundle missing selected matrix: "+name)
        expected[i]=entries[name]
    require({f"weights/{i}.rwm" for i in expected}=={n for n in entries if n.startswith("weights/")},"quality matrix inventory mismatch")
    with zipfile.ZipFile(bundle,"r") as archive:
        names=[i.filename for i in archive.infolist()]
        for i,size in expected.items():
            name=f"package/weights/{i}.rwm"
            require(names.count(name)==1,"RCT bundle missing or duplicate matrix: "+name)
            info=archive.getinfo(name)
            require(info.compress_type==zipfile.ZIP_STORED and info.file_size==size and 0<size<=256*MIB,"quality matrix extent: "+name)
            dst=weights/f"{i}.rwm"
            with archive.open(info) as src,dst.open("xb") as out:shutil.copyfileobj(src,out,8*MIB)
            require(dst.stat().st_size==size,"incomplete quality matrix extraction: "+name)
    return len(expected)

def check_model(a):
    # Explicit diagnostic only: compare the original weights and actual
    # compressed execution, never reencode or rewrite the published model.
    cache=a.cache.resolve()
    bundle=bundle_path(cache,a.model)
    require(bundle is not None,"check requires a published named .rct model")
    plan=direct_bundle_plan(bundle,cache)
    p=json.loads(plan.read_text(encoding="utf-8"));c=p["config"]
    package=Path(p["package"])
    # Compacted packages zero omitted source blocks. Never compare their
    # approximation against a zeroed "stock" reference.
    reference=package/"base.gguf"
    if (package/"compact.zero-blocks").exists():
        reference=Path(c["source"]["path"])
        require(reference.is_file() and sha(reference)==c["source"]["sha256"],
            "quality comparison requires the unchanged original GGUF")
    select_gpu(c["device_uuid"])
    engine=native_executable("roots-rct",a.host)
    probe=native_executable("rct-whole-probe",engine.with_name("rct-whole-probe"+(".exe" if os.name=="nt" else "")))
    env=dict(os.environ,ROOTS_RCT_QUALIFICATION="full" if a.full else "quick",
        ROOTS_RCT_GPU_LAYERS=str(c.get("layers") or 256),
        ROOTS_RCT_CANDIDATE_GPU_LAYERS=str(c.get("rct_layers") or 256),
        ROOTS_RCT_MATRIX_MODE="fused-direct",ROOTS_RCT_SHARED_BATCH="1",ROOTS_RCT_BATCH_TOKENS="16")
    print("Checking original versus RCT model; no model recompilation.",flush=True)
    root=model_work_root(cache)/"quality";root.mkdir(parents=True,exist_ok=True)
    log=root/(bundle.stem+"-"+str(time.time_ns())+".log")
    with tempfile.TemporaryDirectory(prefix="quality-",dir=root) as tmp:
        weights=Path(tmp)/"weights";weights.mkdir()
        count=extract_quality_matrices(bundle,package,weights)
        print(f"Quality input: {count} packed matrices | Log: {log}",flush=True)
        report=run([probe,"test",reference,package/"selection.txt",weights],log,env=env)
        rows=fields(report,"rct_whole_validated=yes")
        require(len(rows)==1,"missing native quality report")
        q=rows[0];agreement=float(q["top1_agreement"]);kl=float(q["mean_kl"]);nll=float(q["teacher_nll_delta"])
        passed=all(math.isfinite(x) for x in (agreement,kl,nll)) and agreement>=.90 and kl<=.10 and nll<=.15
        print(f"RCT quality: {'PASS' if passed else 'FAIL'} | top-1 agreement {agreement:.1%} | KL {kl:.6g} | NLL delta {nll:.6g}",flush=True)
        print(f"Stock decode: {q['stock_decode_tps']} t/s | RCT decode: {q['compressed_decode_tps']} t/s",flush=True)
        return 0 if passed else 1

def service(a):
    require(1024<=a.port<=65535,"port bounds")
    env=dict(os.environ)
    if a.auth=="none":env.pop("ROOTS_RESIDENT_API_KEY",None)
    elif a.auth=="key":require(bool(env.get("ROOTS_RESIDENT_API_KEY")),"set ROOTS_RESIDENT_API_KEY for --auth key")
    common=[]
    for flag,value in (("--threads",a.threads),("--threads-batch",a.threads_batch)):
        if value is not None:
            require(1<=value<=128,"thread bounds");common.extend([flag,str(value)])
    explicit_model=getattr(a,"raw_model",None)
    require(not (explicit_model and a.model),"choose --model or a positional model, not both")
    raw=bool(a.raw or explicit_model or (a.model and Path(a.model).suffix.casefold()==".gguf"))
    if raw:
        require((explicit_model or a.model) and not a.plan and not a.map,"raw service requires a GGUF model path, no plan/map")
        require(a.rax in ("plan","all"),"raw RAX requires --rax plan or all")
        require(not a.full_audit,"--full-audit applies to compiled RCT plans")
        source=Path(explicit_model or a.model).resolve(strict=True)
        require(source.is_file() and source.suffix.lower()==".gguf","raw service requires GGUF")
        engine=native_executable("roots-rax-host",a.host)
        elastic=getattr(a,"elastic_kv",False)
        context=a.context if a.context is not None else (8192 if elastic else 2048)
        layers=a.gpu_layers if a.gpu_layers is not None else 30
        require(128<=context<=131072 and 1<=layers<=2147483647,"resident model bounds")
        mode=getattr(a,"prompt_mode",None) or ("chat" if explicit_model else "raw")
        cmd=[sys.executable,str(ROOT/"native/memory-fabric/serve-gemma-native.py"),"--backend","rax",
            "--exe",str(engine),"--gguf",str(source),"--port",str(a.port),"--selection",a.selection or "gpu@auto+elastic+workers",
            "--gpu-layers",str(layers),"--context",str(context),"--prompt-mode",mode,*common]
        if elastic:cmd.append("--elastic-kv")
        if getattr(a,"verbose",False):cmd.append("--verbose")
        for name,flag in (("operation_memo_mib","--operation-memo-mib"),("partial_memo_mib","--partial-memo-mib"),
                          ("attention","--attention"),("tokens","--tokens")):
            value=getattr(a,name,None)
            if value is not None:cmd.extend([flag,str(value)])
    else:
        require(not getattr(a,"elastic_kv",False) and all(getattr(a,name,None) is None for name in
            ("operation_memo_mib","partial_memo_mib","attention","tokens","prompt_mode")),
            "these runtime options require a raw GGUF; use serve --model MODEL.gguf")
        require(a.gpu_layers is None,"RCT plan owns placement")
        require(not (a.model and a.plan),"choose model name or explicit plan")
        plan=a.plan.resolve(strict=True) if a.plan else resolve_model_plan(a.cache,a.model,native_offsets=True)
        if plan.suffix.casefold()==".rct":plan=direct_bundle_plan(plan,a.cache)
        p=json.loads(plan.read_text(encoding="utf-8"))
        require(p["config"]["format"]=="rct","RCT plan required")
        engine=native_executable("roots-rct",a.host)
        cmd=[str(engine),"--plan",str(plan),"--serve","--port",str(a.port),*common]
        if a.context is not None:cmd.extend(["--ctx",str(a.context)])
        if a.selection:cmd.extend(["--selection",a.selection,"--workers-auto","1"])
        compact=(Path(p["package"])/"compact.zero-blocks").is_file()
        if not compact:
            source=Path(p["config"]["source"]["path"])
            # The compiled snapshot, not a subsequently edited original,
            # is the authoritative byte layout for ordinary array ingress.
            base=Path(p["package"])/"base.gguf"
            policy=a.map_policy
            storage=p["config"].get("storage","auto")
            selected=None
            if policy!="mapped" and (a.map or storage!="mapped"):
                selected=choose_storage_map(base,a.map,policy,engine,lookup_model=source)
            if selected:
                cmd.extend(array_flags(selected))
            else:
                # Override any stale map and saved route. Do not alter the
                # published model or its original qualification metadata.
                require(not a.map or policy!="mapped","--map conflicts with --map-policy mapped")
                cmd.extend(["--startup-route","mapped"])
        elif a.map:raise ValueError("Packed compact plans require their existing packed map; use an ordinary RCT bundle for repair")
        if a.rax!="plan":cmd.extend(["--rax-live","0" if a.rax=="off" else "4","--rax-backend-filter","all" if a.rax=="off" else a.rax])
        elif "--rax-live" not in p["args"] and p["config"].get("rax","auto")!="off":cmd.extend(["--rax-live","4","--rax-backend-filter","all"])
        normal_runtime_policy(env,a.full_audit)
        if not a.full_audit:cmd.extend(["--verify-base","0","--audit-workers","0"])
    return subprocess.run(cmd,env=env,check=False).returncode

def encoded_checkpoint(cache,key):
    return cache/"encoded-v1"/key

def restore_encoded(checkpoint,image,log,identity):
    try:
        record=json.loads((checkpoint/"complete.json").read_text(encoding="utf-8"))
        if record["identity"]!=identity:return False
        src=checkpoint/"matrix.rwm";report=checkpoint/"encode.log"
        if src.stat().st_size!=record["bytes"] or sha(src)!=record["sha256"] or sha(report)!=record["log_sha256"]:
            return False
        link_or_copy(src,image);shutil.copyfile(report,log)
        return True
    except (OSError,ValueError,KeyError,TypeError):
        return False

def save_encoded(checkpoint,image,log,identity,digest):
    # Publish only after the native encoder and every required tile audit
    # succeed. An interrupted encoder cannot create a usable checkpoint.
    checkpoint.parent.mkdir(parents=True,exist_ok=True)
    if checkpoint.exists():return False
    tmp=Path(tempfile.mkdtemp(prefix="matrix-",dir=checkpoint.parent))
    try:
        link_or_copy(image,tmp/"matrix.rwm")
        shutil.copyfile(log,tmp/"encode.log")
        atomic_json(tmp/"complete.json",dict(identity=identity,bytes=image.stat().st_size,
            sha256=digest,log_sha256=sha(tmp/"encode.log")))
        try:tmp.rename(checkpoint);return True
        except OSError:
            if not checkpoint.exists():raise
            return False
    finally:
        if tmp.exists():shutil.rmtree(tmp)

def native_failure(code,log):
    if code==0:return ""
    with log.open("rb") as f:
        f.seek(max(0,log.stat().st_size-8192))
        tail=f.read().decode("utf-8",errors="replace").splitlines()
    reason=next((line for line in reversed(tail) if "roots-rct:" in line or "rct-whole-probe:" in line),tail[-1] if tail else "no native diagnostic")
    return f"native operation failed ({code}): {reason[:400]}; see {log}"

def run(args,log,timeout=1800,env=None):
    # Native workers write directly to their own logs. A separate observer
    # tails complete lines without blocking the actual child process or
    # changing the exact qualification report. All subprocesses stay joined.
    if not _progress_enabled:
        with log.open("w",encoding="utf-8") as f:
            p=subprocess.run([str(v) for v in args],stdout=f,stderr=subprocess.STDOUT,timeout=timeout,env=env)
        require(p.returncode==0,native_failure(p.returncode,log))
        return log.read_text(encoding="utf-8",errors="replace")
    progress("log",log.name,str(log))
    stop=threading.Event()
    def observe():
        with log.open("rb") as f:
            pending=b""
            while True:
                data=f.read(65536)
                if data:
                    pending+=data
                    lines=pending.split(b"\n");pending=lines.pop()
                    for raw in lines:
                        line=raw.decode("utf-8",errors="replace").rstrip("\r")
                        if line.startswith("rct_tile_progress="):
                            kv=dict(part.split("=",1) for part in line.split() if "=" in part)
                            progress("tile",kv.get("id","?"),kv.get("done","0"),kv.get("total","0"),kv.get("phase","encoding"))
                        elif line.startswith("rct_quality_progress=yes"):
                            kv=opt.fields(line)
                            phase=kv.get("phase","quality")
                            if phase in ("stock","compressed") and "done" in kv and "total" in kv:
                                n=int(kv["total"]);done=int(kv["done"])+(n if phase=="compressed" else 0)
                                progress("units",done,2*n,("Original model" if phase=="stock" else "Compressed model")+" prompt checks","prompts")
                            progress("detail",log.name,line[:500])
                        elif line.startswith(("rct_","roots_","single_map_")) or "failed" in line.lower() or "error" in line.lower():
                            progress("detail",log.name,line[:500])
                    # Limit pathological native lines; full original log retained.
                    if len(pending)>65536:pending=pending[-65536:]
                    continue
                if stop.is_set():
                    if pending:progress("detail",log.name,pending.decode("utf-8",errors="replace")[:500])
                    return
                stop.wait(.12)
    with log.open("w",encoding="utf-8") as f:
        watcher=threading.Thread(target=observe,daemon=True);watcher.start()
        try:
            p=subprocess.run([str(v) for v in args],stdout=f,stderr=subprocess.STDOUT,timeout=timeout,env=env)
        finally:
            stop.set();watcher.join()
    require(p.returncode==0,native_failure(p.returncode,log))
    return log.read_text(encoding="utf-8",errors="replace")

def fields(text,prefix):
    return [opt.fields(line) for line in text.splitlines() if line.startswith(prefix)]

def candidates(directory,base,size,limit,first_gpu_layer=0,coverage="ffn"):
    # First version uses the existing activation-calibrated RWM1 encoder,
    # only ordinary 2-D FFN projections; experts and unsupported types stay stock.
    rows=[]
    for name,(dims,typ,offset) in directory.items():
        pattern=r"blk\.(\d+)\.(?:ffn_(?:gate|up|down|gate_up)|attn_(?:q|k|v|qkv|output|gate))\.weight" if coverage=="projections" else r"blk\.(\d+)\.ffn_(?:gate|up|down|gate_up)\.weight"
        match=re.fullmatch(pattern,name)
        if not match or int(match[1])<first_gpu_layer:continue
        if len(dims)!=2 or typ not in (0,1,8,12,13,14,30):continue
        c,r=dims
        if not (256<=c<=65536 and c%256==0 and 1<=r<=1048576 and 4096<=r*c<=256_000_000):continue
        n=r*(c//32*34 if typ==8 else c//256*{12:144,13:176,14:210}[typ] if typ in (12,13,14) else c*(4 if typ==0 else 2))
        require(base+offset+n<=size,"candidate exceeds GGUF extent")
        rows.append((r,c,typ,base+offset,n,0,name))
    rows.sort(key=lambda v:(-v[4],v[-1]))
    return [(i,*row) for i,row in enumerate(rows[:limit])]

def write_selection(path,rows):
    path.write_text("RWC1 "+str(len(rows))+"\n"+"\n".join(" ".join(map(str,r)) for r in rows)+"\n",encoding="ascii")

def read_selected(path,original):
    lines=path.read_text(encoding="ascii").splitlines()
    require(lines and lines[0]==f"RWC1 {len(lines)-1}","invalid capture selection")
    rows=[];seen=set()
    for line in lines[1:]:
        *nums,name=line.split();r=(*map(int,nums),name)
        require(len(r)==8 and r[0]<len(original) and r[0]>=0 and r[0] not in seen and
                r[:6]==original[r[0]][:6] and r[7]==original[r[0]][7],"capture geometry mismatch")
        seen.add(r[0])
        if r[6]==1:rows.append(r)
    require(rows,"no observed eligible projection")
    return rows

def gpu_inventory():
    exe=shutil.which("nvidia-smi")
    require(exe,"nvidia-smi unavailable")
    raw=subprocess.check_output([exe,"--query-gpu=uuid,memory.free,memory.total",
        "--format=csv,noheader,nounits"],text=True,timeout=15)
    devices=[]
    for line in raw.splitlines():
        uuid,free,total=(x.strip() for x in line.split(","))
        require(re.fullmatch(r"GPU-[0-9a-fA-F-]+",uuid),"invalid GPU UUID")
        devices.append(dict(uuid=uuid,free=int(free)*MIB,total=int(total)*MIB))
    require(devices,"no CUDA device inventory")
    return devices

def select_gpu(requested=None):
    devices=gpu_inventory()
    explicit=requested or os.environ.get("CUDA_VISIBLE_DEVICES")
    if explicit:
        require(any(d["uuid"]==explicit for d in devices),
            "select one GPU UUID with --device or CUDA_VISIBLE_DEVICES")
        chosen=next(d for d in devices if d["uuid"]==explicit)
    else:
        chosen=max(devices,key=lambda d:(d["free"],d["total"],d["uuid"]))
    # Every native child sees exactly this device as CUDA0; never rely on
    # nvidia-smi's ordinal matching CUDA's enumeration order.
    os.environ["CUDA_VISIBLE_DEVICES"]=chosen["uuid"]
    return chosen

def gpu_free():
    return select_gpu()["free"]

def layers_for(directory,size,free):
    layers=sorted({int(m[1]) for n in directory if (m:=re.match(r"blk\.(\d+)\.",n))})
    require(layers and layers==list(range(len(layers))),"unsupported layer directory")
    available=max(0,free-1536*MIB)
    if size<=available:return 256
    # Conservative estimate only. Native admission + measured parity remains
    # authoritative; no inferred device placement is persisted as qualified.
    return max(1,min(len(layers),int(len(layers)*available/size)))

def profile_args(route):
    return list(route["args"])

def rct_trial(engine,package,extra,entry,label,prompt,context,tokens,qualification="full"):
    repeats=1 if qualification=="quick" else 3
    args=[str(engine),"--package",str(package),"--speed-test","--speed-repeat",str(repeats),
          "--prompt",prompt,"--ctx",str(context),"--tokens",str(tokens),*extra]
    result=run(args,entry/(label+".log"),env=dict(os.environ,ROOTS_RCT_QUALIFICATION=qualification))
    s=fields(result,"rct_exec_speed_test=yes");g=fields(result,"rct_exec_generation=yes");boot=fields(result,"rct_exec_startup=yes")
    stream="--cuda-streaming" in extra
    if stream:
        boot=fields(result,"rct_exec_allocation_startup=yes")
        overlap=fields(result,"rct_cuda_streaming=yes")
        require(len(overlap)==1 and overlap[0].get("actual_llama_graph")=="yes" and
            overlap[0].get("complete_integrity")=="yes" and overlap[0].get("compute_before_later_weights")=="yes" and
            int(overlap[0]["early_compute_nodes"])>0,"CUDA streaming overlap not qualified")
    expected_runs=1+repeats+(2 if "--rax-live" in extra and extra[extra.index("--rax-live")+1]=="4" else 0)
    require(len(s)==1 and len(g)==expected_runs and len(boot)==1 and s[0].get("token_parity")=="yes","incomplete RCT qualification")
    hashes={x["token_sha256"] for x in g}
    require(len(hashes)==1,"RCT repeated token mismatch")
    row=dict(label=label,args=extra,qualification=qualification,benchmark_tokens=tokens,benchmark_repeats=repeats,token_sha256=hashes.pop(),startup_ms=float(boot[0]["startup_ms"]),
        decode_tps=float(s[0]["decode_tps"]),prefill_ms=float(s[0]["prefill_median_ms"]),
        ttft_ms=float(s[0]["ttft_median_ms"]),
        first_token_from_launch_ms=float(boot[0]["startup_ms"])+float(g[0]["request_ttft_ms"]))
    if stream:row["streaming"]=overlap[0]
    if "--map" in extra and not stream:
        pipeline=fields(result,"rct_startup_pipeline=yes")
        require(len(pipeline)==1 and pipeline[0].get("source")=="rootsmap" and
            pipeline[0].get("complete_integrity")=="yes" and int(pipeline[0].get("direct_upload_bytes",0))>0,
            "RootsMap direct upload coverage missing")
        row["ingress"]=pipeline[0]
    if "--rax-live" in extra:
        admission=fields(result,"rax_speed_admission=yes")
        require(len(admission)==1,"RAX admission timing missing; rebuild native runtime")
        cost=float(admission[0]["elapsed_ms"])
        require(math.isfinite(cost) and cost>=0,"invalid RAX admission time")
        row["rax_admission_ms"]=cost
        row["first_token_from_launch_ms"]=row["startup_ms"]+cost+row["ttft_ms"]
    require(all(math.isfinite(v) and v>0 for k,v in row.items() if k in ("startup_ms","decode_tps","prefill_ms","ttft_ms")),"bad RCT timings")
    return row

def fit_encoded_placement(info,selected,records,budget):
    # Select residency only after measuring the encoded sizes. Conservatively
    # include global weights and an allowance for packed layout/workspaces.
    size,base,directory,_=info
    layers={}
    global_bytes=base
    ordered=sorted((offset,name) for name,(_,_,offset) in directory.items())
    for i,(offset,name) in enumerate(ordered):
        end=ordered[i+1][0] if i+1<len(ordered) else size-base
        extent=end-offset
        require(extent>=0,"model tensor offsets")
        match=re.match(r"blk\.(\d+)\.",name)
        if match:
            layer=int(match[1]);layers[layer]=layers.get(layer,0)+extent
        else:global_bytes+=extent
    for row,record in zip(selected,records):
        layer=int(re.match(r"blk\.(\d+)\.",row[-1])[1])
        layers[layer]-=row[5]-record[1]
    require(layers and all(v>=0 for v in layers.values()),"encoded placement geometry")
    usable=max(0,budget-256*MIB)
    if global_bytes+sum(layers.values())<=usable:return 256,0
    running=global_bytes;count=0
    for layer in sorted(layers,reverse=True):
        if running+layers[layer]>usable:break
        running+=layers[layer];count+=1
    require(count>0,"compressed GPU suffix cannot fit budget")
    first=max(layers)-count+1
    return count+1,first

def calibration_inventory(entry,selected,records,target):
    """Separate measured approximation error from size and capture failures."""
    accepted=[];ranked=[];report=[]
    for row,rec in zip(selected,records):
        receipt=fields((entry/f"encode-{row[0]}.log").read_text(encoding="utf-8",errors="replace"),"rct_whole_matrix_encoded=yes")
        require(len(receipt)==1,"missing matrix calibration receipt")
        q=receipt[0]
        measured=int(q.get("measured_tiles",0));tiles=int(q["tiles"])
        error=float(q.get("calibration_max","inf"));proxy=float(q.get("calibration_proxy","inf"))
        valid=tiles>0 and measured==tiles and math.isfinite(error) and error>=0 and math.isfinite(proxy) and proxy>=0
        saving=row[5]-rec[1]
        strict=valid and saving>0 and error<=target
        item=dict(id=row[0],tensor=row[-1],measured_tiles=measured,tiles=tiles,
            max_error=error if math.isfinite(error) else None,mean_error=proxy if math.isfinite(proxy) else None,
            original_bytes=row[5],archive_bytes=rec[1],saving_bytes=saving,accepted=strict,
            reason="accepted" if strict else "unmeasured" if not valid else "no_saving" if saving<=0 else "error_budget")
        report.append(item)
        if strict:accepted.append((row,rec))
        if valid and saving>0:
            # Preserve useful compression while prioritizing low-error weights.
            ranked.append((error*error*row[5]/saving,row,rec))
    ranked.sort(key=lambda x:(x[0],x[1][-1]))
    atomic_json(entry/"calibration-report.json",dict(target=target,matrices=report))
    measured=[x["max_error"] for x in report if x["max_error"] is not None and x["measured_tiles"]==x["tiles"]]
    print(f"rct_calibration_report=yes candidates={len(report)} strict={len(accepted)} measurable_saving={len(ranked)} best_max_error={min(measured) if measured else 'unmeasured'} median_max_error={sorted(measured)[len(measured)//2] if measured else 'unmeasured'} report={entry/'calibration-report.json'}",flush=True)
    return accepted,[(row,rec) for _,row,rec in ranked]

def representation_portfolio(entry,strict,ranked,required_bytes):
    """Bounded alternative subsets, not just shrinking one risk ordering.

    LUT preparation work is an estimate, never a measured speed claim.
    Each returned subset must independently pass native decoder checks.
    """
    items=json.loads((entry/"calibration-report.json").read_text(encoding="utf-8"))["matrices"]
    meta={item["id"]:item for item in items}
    pool=list(ranked)
    strict_ids={row[0] for row,_ in strict}
    def saving(pair):return pair[0][5]-pair[1][1]
    def risk(pair,field):
        row,rec=pair
        return meta[row[0]][field]**2*row[5]/saving(pair)
    lookup={}
    for row,rec in pool:
        receipt=fields((entry/f"encode-{row[0]}.log").read_text(encoding="utf-8",errors="replace"),"rct_whole_matrix_encoded=yes")[0]
        widths=[int(receipt.get(f"bits{bits}_tiles",0)) for bits in (5,6,8)]
        tiles=int(receipt["tiles"])
        # Relative preparation table entries: 48, 80, 272.
        # Missing legacy width receipts imply the old five-bit format.
        lookup[row[0]]=sum(n*v for n,v in zip(widths,(48,80,272)))/tiles/48 if sum(widths)==tiles else 1.0
    def cost(pair):
        row,rec=pair
        return lookup[row[0]]*row[5]/saving(pair)
    def ordered(key):
        return sorted(pool,key=lambda p:(key(p),p[0][0]))
    plans=[];seen=set()
    def add(label,pairs):
        key=tuple(sorted(row[0] for row,_ in pairs))
        if not key or key in seen or sum(map(saving,pairs))<required_bytes:return
        seen.add(key);plans.append((label,list(pairs)))
    def prefix(order,goal):
        out=[];total=0
        for p in order:
            out.append(p);total+=saving(p)
            if total>=goal:break
        return out
    # Include strict-only whenever feasible. If strict cannot meet capacity,
    # allow other measured candidates, but keep full decoder qualification.
    add("strict",strict)
    if not pool:return plans
    total=sum(map(saving,pool))
    goal=required_bytes if required_bytes>0 else min(total,sum(sorted((saving(p) for p in pool),reverse=True)[:max(1,min(8,len(pool)//8))]))
    goal=min(goal,total)
    orders=[
        ("max-error",ordered(lambda p:risk(p,"max_error"))),
        ("mean-error",ordered(lambda p:risk(p,"mean_error"))),
        ("lookup-cost",ordered(lambda p:cost(p)*(1+risk(p,"mean_error")))),
        ("strict-first",ordered(lambda p:(p[0][0] not in strict_ids,risk(p,"mean_error")))),
        ("balanced",ordered(lambda p:risk(p,"max_error")*max(1,lookup[p[0][0]]))),
        ("saving-first",ordered(lambda p:-saving(p))),
    ]
    # Aim at the actual requested savings floor first; don't pay for
    # unnecessary approximations. Then try a small margin for placement.
    for label,order in orders:add(label,prefix(order,goal))
    for label,order in orders[:3]:add(label+"-margin",prefix(order,min(total,goal*1.20)))
    return plans[:8]

def recovery_inventory(entry):
    package=entry/"package"
    # A failed decoder subset search may have overwritten package selection;
    # recover the original captured inventory if every archive still exists.
    for path in (entry/"encoded-selection.txt",entry/"calibration"/"selected.txt",package/"selection.txt"):
        try:
            lines=path.read_text(encoding="ascii").splitlines()
            if not lines or lines[0]!=f"RWC1 {len(lines)-1}" or len(lines)<2:continue
            ids=[int(line.split()[0]) for line in lines[1:]]
            if all((package/"weights"/f"{i}.rwm").is_file() and (entry/f"encode-{i}.log").is_file() for i in ids):return lines
        except (OSError,ValueError,IndexError):continue
    return []

def recovery_width_matches(entry,lines,limit):
    policy=entry/"compile-policy.json"
    if policy.is_file():
        return json.loads(policy.read_text(encoding="utf-8")).get("dictionary_bits")==limit
    wider=False
    for line in lines[1:]:
        i=int(line.split()[0])
        log=(entry/f"encode-{i}.log").read_text(encoding="utf-8",errors="replace")
        receipt=fields(log,"rct_whole_matrix_encoded=yes")
        if len(receipt)!=1:return False
        for bits in (6,8):
            if int(receipt[0].get(f"bits{bits}_tiles",0))>0:
                if bits>limit:return False
                wider=True
        wider=wider or "rct_dictionary_precision=yes" in log
    return wider if limit>5 else not wider

def find_resume_attempt(cache,source_size,source_sha,dictionary_bits=5):
    root=model_work_root(cache)
    for entry in sorted(root.glob("*/attempt-*"),key=lambda p:p.stat().st_mtime_ns,reverse=True):
        package=entry/"package";base=package/"base.gguf";selection=package/"selection.txt"
        try:
            if not base.is_file() or base.stat().st_size!=source_size or (package/"compact.zero-blocks").exists():continue
            lines=recovery_inventory(entry)
            if (entry.parent/"preparing.lock").exists() or not lines or not recovery_width_matches(entry,lines,dictionary_bits):continue
            if sha(base)==source_sha:return entry
        except (OSError,ValueError,IndexError):continue
    raise ValueError(f"No complete recoverable encoding attempt matches the original GGUF and dictionary policy {dictionary_bits}; specify --resume PATH for a known attempt")

def encode_rct(a,entry,source,info,engine,probe):
    size,base,directory,meta=info
    require(size<=64*1024**3,"RCT package exceeds current runtime limit (64 GiB)")
    layer_ids=sorted({int(m[1]) for name in directory if (m:=re.match(r"blk\.(\d+)\.",name))})
    require(layer_ids and layer_ids==list(range(len(layer_ids))),"unsupported model layer directory")
    first_gpu=0 if a.resident_compile else max(0,len(layer_ids)-(a.rct_layers-1))
    require(a.rct_layers>=2,"RCT requires at least one GPU repeating layer")
    print(f"rct_tier_plan=yes reference_gpu_layers={a.capture_layers} candidate_gpu_layers={a.rct_layers} first_encoded_layer={first_gpu} ordinary_overflow=system_ram",flush=True)
    require(meta.get("split.count",1)==1 and not any(v for k,v in meta.items() if k.endswith(".expert_count")),"RCT first version excludes split and MoE models")
    rows=candidates(directory,base,size,a.matrices,first_gpu,a.coverage)
    require(rows,"no eligible dense projection matrices; retain ordinary GGUF")
    print(f"rct_compile_coverage_plan=yes candidates={len(rows)} candidate_original_bytes={sum(r[5] for r in rows)} all_layers={first_gpu==0}",flush=True)
    package=entry/"package";package.mkdir();weights=package/"weights";weights.mkdir()
    work=entry/"calibration";work.mkdir()
    cand=work/"candidates.txt";write_selection(cand,rows)
    # Only an existing private compilation snapshot can be linked. Never
    # hard-link the original user-supplied GGUF into a mutable workspace.
    stage(2,"Snapshot","Reuse a completed private snapshot or copy original weights")
    a.created_checkpoints=[]
    if a.reuse_encoded:
        prior=a.reuse_encoded.resolve(strict=True);old=prior/"package"
        require(not (old/"compact.zero-blocks").exists(),"reuse requires original unmodified snapshot")
        require((old/"base.gguf").stat().st_size==size,"reuse snapshot extent")
        link_or_copy(old/"base.gguf",package/"base.gguf")
    else:snapshot_copy(source,package/"base.gguf",size)
    # The required RPK2 manifest pass below hashes the exact snapshot
    # before publication. Compile-only does not repeat that full-file scan.
    if a.qualification!="none" or a.reuse_encoded:
        require(tracked_hash(package/"base.gguf","Verify snapshot SHA-256")["sha256"]==a.source_sha,"source changed during snapshot")
    if a.reuse_encoded:
        stage(3,"Reuse encoded archives","Check source identity, exact tensor geometry and completed encoder records")
        # Recovery preserves original matrix IDs even when candidate order changed.
        original={row[-1]:row for row in rows}
        lines=recovery_inventory(prior)
        require(lines and lines[0]==f"RWC1 {len(lines)-1}","invalid recovery selection or incomplete archives")
        selected=[];ids=set();names=set()
        for line in lines[1:]:
            *nums,name=line.split();row=(*map(int,nums),name)
            require(len(row)==8 and 0<=row[0]<2048 and row[0] not in ids and name not in names and
                name in original and row[1:6]==original[name][1:6] and row[6]==1,"recovery tensor geometry mismatch")
            ids.add(row[0]);names.add(name);selected.append(row)
        require(selected,"no completed matrices to recover")
        require(recovery_width_matches(prior,lines,a.dictionary_bits),"recovery dictionary policy mismatch; specify the original --dictionary-bits")
        selection=package/"selection.txt";write_selection(selection,selected)
        records=[]
        for j,row in enumerate(selected):
            i=row[0];src=old/"weights"/f"{i}.rwm";dst=weights/f"{i}.rwm"
            report=(prior/f"encode-{i}.log").read_text(encoding="utf-8",errors="replace")
            encoded=fields(report,"rct_whole_matrix_encoded=yes")
            require(len(encoded)==1 and int(encoded[0]["id"])==i and encoded[0]["tensor"]==row[-1] and
                int(encoded[0]["weights"])==row[1]*row[2] and int(encoded[0]["stored_bytes"])==src.stat().st_size,
                "reuse requires a completed matching encode report")
            n=src.stat().st_size
            require(0<n<=256*MIB,"reuse archive extent")
            if a.tile_verify=="gpu":
                require(len(fields(report,"rct_gpu_tile_audit=yes"))==int(encoded[0]["tiles"]),"reuse GPU tile audit coverage incomplete")
            link_or_copy(src,dst)
            digest=sha(dst)
            records.append((i,n,digest))
            shutil.copyfile(prior/f"encode-{i}.log",entry/f"encode-{i}.log")
            activation=prior/"calibration"/f"{i}.rch"
            if a.quality_search and activation.is_file():link_or_copy(activation,work/f"{i}.rch")
            progress("units",j+1,len(selected),"Copying completed archives","matrices")
        stage(4,"Tensor encoding","Skipped: completed local archives reused; native quality and integrity checks still required")
        progress("detail","reuse",f"Reused {len(records)} matrices without reencoding")
    else:
        stage(3,"Calibration","Run the original model and record real FFN activations")
        capture_env=dict(os.environ)
        if a.resident_compile:capture_env["ROOTS_RCT_BALANCED_CAPTURE"]="1"
        run([probe,"capture",package/"base.gguf",cand,work],entry/"capture.log",env=capture_env)
        selected=read_selected(work/"selected.txt",rows)
        selection=package/"selection.txt";write_selection(selection,selected)
        stage(4,"Tensor encoding",f"Encode RWM1 tiles using {a.encoder}; numerical verification={a.tile_verify}")
        encoder_env=dict(os.environ,ROOTS_RCT_ENCODER=a.encoder,ROOTS_RCT_TILE_VERIFY=a.tile_verify,ROOTS_RCT_CPU_SHARE=str(a.cpu_share),ROOTS_RCT_MATRIX_MODE="fused-direct",ROOTS_RCT_ENCODE_THREADS=str(a.encode_threads),ROOTS_RCT_REFINE_PASSES=str(a.refine_passes),ROOTS_RCT_DICTIONARY_BITS=str(a.dictionary_bits))
        print(f"rct_encoder_parallel=yes workers={a.workers} cpu_threads_per_worker={a.encode_threads} refine_passes={a.refine_passes}",flush=True)
        if a.resident_compile:encoder_env["ROOTS_RCT_ADAPTIVE_ERROR"]=str(a.adaptive_error)
        for row in selected:
            progress("matrix",row[0],row[-1],((row[1]+2047)//2048)*((row[2]+4095)//4096),"queued")
        probe_digest=sha(probe)
        def encode(row):
            i=row[0];image=weights/f"{i}.rwm";log=entry/f"encode-{i}.log"
            # Exact source, encoder binary, selected geometry, calibration and
            # arithmetic policy identify the encoded matrix, not server flags.
            activation=work/f"{i}.rch"
            identity=dict(source=a.source_sha,probe=probe_digest,row=list(row),activation=sha(activation),
                encoder=a.encoder,tile_verify=a.tile_verify,cpu_share=a.cpu_share,
                refine_passes=a.refine_passes,adaptive_error=a.adaptive_error if a.resident_compile else None,dictionary_bits=a.dictionary_bits)
            key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
            checkpoint=encoded_checkpoint(model_work_root(a.cache),key)
            progress("matrix_state",i,"encoding")
            reused=restore_encoded(checkpoint,image,log,identity)
            if reused:
                print(f"rct_encode_reused=yes matrix={i} tensor={row[-1]}",flush=True)
                report=log.read_text(encoding="utf-8",errors="replace")
            else:
                print(f"rct_encode_start=yes matrix={i} tensor={row[-1]}",flush=True)
                report=run([probe,"encode",package/"base.gguf",selection,i,work,image],log,timeout=7200,env=encoder_env)
            if a.encoder=="cuda":
                assignments=fields(report,"rct_gpu_assign=yes")
                fallbacks=fields(report,"rct_gpu_assign_fallback=yes")
                progress("detail",f"matrix-{i}",f"CUDA assignment tiles={len(assignments)} CPU fallback tiles={len(fallbacks)}")
            if a.tile_verify=="gpu":
                audits=fields(report,"rct_gpu_tile_audit=yes")
                encoded=fields(report,"rct_whole_matrix_encoded=yes")
                require(len(encoded)==1 and len(audits)==int(encoded[0]["tiles"]),"GPU tile audit coverage incomplete")
            n=image.stat().st_size
            require(0<n<=256*MIB,"RCT archive exceeds runtime bound")
            encoded=fields(report,"rct_whole_matrix_encoded=yes")
            require(len(encoded)==1 and int(encoded[0]["id"])==i and encoded[0]["tensor"]==row[-1] and int(encoded[0]["stored_bytes"])==n,"encoded matrix completion report mismatch")
            digest=sha(image)
            if not reused and save_encoded(checkpoint,image,log,identity,digest):a.created_checkpoints.append(checkpoint)
            result=(i,n,digest)
            progress("matrix_state",i,"complete")
            return result
        records_by_id={}
        completed=0
        total=len(selected)
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
            pending={pool.submit(encode,row):row for row in selected}
            try:
                while pending:
                    done,_=concurrent.futures.wait(pending,timeout=30,return_when=concurrent.futures.FIRST_COMPLETED)
                    if not done:
                        active=", ".join(str(row[0]) for row in pending.values())
                        print(f"rct_encode_heartbeat=yes complete={completed} total={total} pending={len(pending)} matrix_ids={active[:200]}",flush=True)
                        continue
                    for future in done:
                        row=pending.pop(future)
                        record=future.result()
                        records_by_id[record[0]]=record
                        completed+=1
                        print(f"rct_encode_progress=yes complete={completed} total={total} matrix={record[0]} archive_bytes={record[1]}",flush=True)
                        progress("units",completed,total,"Encoding projections","matrices")
            except BaseException:
                for future in pending:future.cancel()
                pool.shutdown(wait=False,cancel_futures=True)
                raise
        records=[records_by_id[row[0]] for row in selected]
    write_selection(entry/"encoded-selection.txt",selected)
    all_encoded={row[0]:(row,rec) for row,rec in zip(selected,records)}
    search_fallback=False
    portfolio=[]
    if a.resident_compile:
        attempted=len(selected)
        accepted,ranked=calibration_inventory(entry,selected,records,a.adaptive_error)
        if a.quality_search and ranked:
            required=size*a.min_savings_pct/100
            portfolio=representation_portfolio(entry,accepted,ranked,required)
            require(portfolio,f"No measured matrix portfolio can meet {a.min_savings_pct:.2f}% savings; see {entry/'calibration-report.json'}")
            label,accepted=portfolio.pop(0)
            search_fallback=True
            print(f"rct_quality_search=yes strategy={label} candidates={len(accepted)} alternatives={len(portfolio)} strict_target={a.adaptive_error} full_decoder_required=yes",flush=True)
        require(accepted,"No matrix passed the calibration/size budget. See "+str(entry/"calibration-report.json")+"; use --resume latest --quality-search --qualification quick to test a bounded subset without reencoding.")
        selected=[row for row,_ in accepted];records=[rec for _,rec in accepted]
        write_selection(selection,selected)
        print(f"rct_calibration_selection=yes attempted={attempted} compressed={len(selected)} stock={attempted-len(selected)} target={a.adaptive_error} candidate_search={'yes' if search_fallback else 'no'}",flush=True)
    require(sum(r[1] for r in records)<sum(r[5] for r in selected),"RCT does not save resident weight bytes")
    if a.resident_compile:
        a.rct_layers,first=fit_encoded_placement(info,selected,records,a.gpu_budget_bytes)
        pairs=[(row,rec) for row,rec in zip(selected,records) if int(re.match(r"blk\.(\d+)\.",row[-1])[1])>=first]
        require(pairs,"no compressed matrices fit current native GPU route")
        selected=[row for row,_ in pairs];records=[rec for _,rec in pairs]
        write_selection(selection,selected)
        print(f"rct_post_encode_placement=yes gpu_layers={a.rct_layers} first_resident_layer={first} selected_matrices={len(selected)} host_archive_execution=no",flush=True)
    # Held-out teacher forcing checks the actual native decoder, not just
    # a matrix reconstruction score. This is approximate, not token parity
    # against the original model. Native package runs are checked separately.
    if a.qualification!="none":stage(5,"Quality validation","Compare original and compressed decoder logits on "+("16 representative tokens" if a.qualification=="quick" else "96 tokens plus free-running test"))
    env=dict(os.environ,ROOTS_RCT_MATRIX_MODE="fused-direct",ROOTS_RCT_QUALIFICATION=a.qualification)
    if a.resident_compile:env.update(ROOTS_RCT_CANDIDATE_GPU_LAYERS=str(a.rct_layers),ROOTS_RCT_SHARED_BATCH="1",ROOTS_RCT_BATCH_TOKENS="16")
    quality_attempts=[]
    quality_report=entry/"qualification-report.json"
    def qualify(label,policy=None):
        policy=policy or a.qualification
        savings=100*(sum(row[5] for row in selected)-sum(rec[1] for rec in records))/size
        if savings<a.min_savings_pct:
            values=dict(label=label,qualification=policy,selected_matrices=len(selected),logical_savings_pct=savings,rejected_by=["minimum_savings"],measured=False)
            quality_attempts.append(values);atomic_json(quality_report,dict(attempts=quality_attempts))
            progress("detail","quality",f"{label}: {savings:.2f}% savings below {a.min_savings_pct:.2f}% minimum; skipping decoder")
            return False,values
        progress("units",0,4 if policy=="quick" else 16,"Loading original model","prompts")
        report=run([probe,"test",package/"base.gguf",selection,weights],entry/(label+".log"),env=dict(env,ROOTS_RCT_QUALIFICATION=policy))
        q=fields(report,"rct_whole_validated=yes")
        expected=16 if policy=="quick" else 96
        require(len(q)==1 and int(q[0].get("teacher_tokens",0))==expected and q[0].get("quality_policy")==policy,"missing or wrong RCT teacher-forced quality report; rebuild rct-whole-probe")
        values={k:float(q[0][k]) for k in ("top1_agreement","mean_kl","teacher_nll_delta")}
        reasons=[]
        if q[0].get("quality_qualified")!="yes":reasons.append("native_quality")
        if not all(math.isfinite(v) for v in values.values()):reasons.append("nonfinite_quality")
        if not values["top1_agreement"]>=a.min_agreement:reasons.append("top1_agreement")
        if not values["mean_kl"]<=a.max_kl:reasons.append("mean_kl")
        if not values["teacher_nll_delta"]<=a.max_nll:reasons.append("teacher_nll_delta")
        values.update(teacher_tokens=expected,qualification=policy,projection_audit=q[0]["projection_audit"])
        stock_tps=float(q[0]["stock_decode_tps"]);packed_tps=float(q[0]["compressed_decode_tps"])
        require(math.isfinite(stock_tps) and stock_tps>0 and math.isfinite(packed_tps) and packed_tps>0,"invalid decoder timing")
        values.update(stock_decode_tps=stock_tps,compressed_decode_tps=packed_tps,
            relative_decode_tps=packed_tps/stock_tps,
            timing_scope="teacher_forced_probe_without_rax")
        if a.min_relative_tps and values["relative_decode_tps"]<a.min_relative_tps:reasons.append("minimum_throughput")
        if a.resident_compile:
            values.update({k:int(q[0][k]) for k in ("original_model_bytes","omitted_original_bytes","remaining_stock_logical_bytes","archive_bytes","packed_gpu_bytes","scratch_bytes","combined_logical_weight_bytes")})
            values["execution_representation_bytes"]=values["remaining_stock_logical_bytes"]+values["packed_gpu_bytes"]+values["scratch_bytes"]
            values["resident_target_bytes"]=a.gpu_budget_bytes
            values["measured_candidate_gpu_delta_bytes"]=max(0,int(q[0]["combined_model_vram_delta"]))
            values["host_overflow_allowed"]=a.rct_layers!=256
            # Logical representation includes CPU weights; compare GPU allocation, not total model bytes.
            if values["measured_candidate_gpu_delta_bytes"]>a.gpu_budget_bytes:reasons.append("gpu_budget")
        values.update(label=label,selected_matrices=len(selected),matrix_ids=[row[0] for row in selected],
            logical_savings_pct=savings,rejected_by=reasons,measured=True)
        quality_attempts.append({k:(None if isinstance(v,float) and not math.isfinite(v) else v) for k,v in values.items()})
        atomic_json(quality_report,dict(thresholds=dict(min_agreement=a.min_agreement,max_kl=a.max_kl,max_nll=a.max_nll,min_relative_tps=a.min_relative_tps,min_savings_pct=a.min_savings_pct),attempts=quality_attempts))
        detail=f"{label}: {len(selected)} matrices, savings={savings:.2f}%, top1={values['top1_agreement']:.4f}, KL={values['mean_kl']:.4f}, NLL={values['teacher_nll_delta']:.4f}, stock={stock_tps:.2f} t/s, packed={packed_tps:.2f} t/s, rejected={','.join(reasons) or 'none'}"
        print("rct_decoder_cost=yes "+detail,flush=True);progress("detail","quality",detail)
        return not reasons,values
    if a.resident_compile:
        saving=sum(r[5] for r in selected)-sum(r[1] for r in records)
        print(f"rct_compile_memory_plan=yes logical_package_bytes={size-saving} gpu_budget_bytes={a.gpu_budget_bytes} cpu_overflow_allowed={a.rct_layers!=256}",flush=True)
    if a.qualification=="none":
        stage(5,"Quality validation","Skipped by compilation policy; benchmark separately")
        ok=True
        quality=dict(qualification="none",status="not_measured",teacher_tokens=0,
            original_model_bytes=size,omitted_original_bytes=sum(r[5] for r in selected),
            archive_bytes=sum(r[1] for r in records),host_overflow_allowed=a.rct_layers!=256)
    else:
        ok,quality=qualify("quality")
        if ok and search_fallback:ok,quality=qualify("quality-search-full","full")
    if not ok and a.resident_compile and search_fallback:
        # Try different matrix mixes instead of repeatedly dropping the
        # same tail. Keep the user's original quality/speed/savings gates.
        tested={tuple(sorted(row[0] for row in selected))}
        for label,pairs in portfolio:
            subset_rows=[row for row,_ in pairs];subset_records=[rec for _,rec in pairs]
            a.rct_layers,first=fit_encoded_placement(info,subset_rows,subset_records,a.gpu_budget_bytes)
            subset=[(row,rec) for row,rec in pairs if int(re.match(r"blk\.(\d+)\.",row[-1])[1])>=first]
            key=tuple(sorted(row[0] for row,_ in subset))
            if not key or key in tested:continue
            tested.add(key)
            selected=[row for row,_ in subset];records=[rec for _,rec in subset]
            env["ROOTS_RCT_CANDIDATE_GPU_LAYERS"]=str(a.rct_layers)
            write_selection(selection,selected)
            progress("detail","quality",f"Trying alternate representation mix: {label}")
            ok,quality=qualify("quality-"+label)
            if ok:ok,quality=qualify("quality-full-"+label,"full")
            if ok:break
        if not ok and a.dictionary_bits>5:
            # One bounded repair round. Reuse captured activations and
            # immutable original weights, never train on the quality prompts.
            # Keep the original archives/logs and only replace private trial
            # paths via rename (they may initially be hard links).
            measured=[v for v in quality_attempts if v.get("measured") and v.get("matrix_ids") and
                all(v.get(k) is not None for k in ("top1_agreement","mean_kl","teacher_nll_delta","relative_decode_tps"))]
            def deficit(v):
                return (max(0,a.min_agreement-v["top1_agreement"])+
                    max(0,v["mean_kl"]-a.max_kl)+max(0,v["teacher_nll_delta"]-a.max_nll)+
                    max(0,a.min_relative_tps-v["relative_decode_tps"]))
            if measured:
                best=min(measured,key=deficit)
                repair_pairs=[all_encoded[i] for i in best["matrix_ids"]]
                repair_dir=entry/"repair";repair_dir.mkdir(exist_ok=True)
                repair_selection=repair_dir/"selection.txt"
                write_selection(repair_selection,[row for row,_ in repair_pairs])
                def receipt_for(i,log=None):
                    q=fields((log or entry/f"encode-{i}.log").read_text(encoding="utf-8",errors="replace"),"rct_whole_matrix_encoded=yes")
                    require(len(q)==1,"repair matrix receipt")
                    return q[0]
                def preparation(q):
                    tiles=int(q["tiles"])
                    return sum(int(q.get(f"bits{bits}_tiles",0))*n for bits,n in ((5,48),(6,80),(8,272)))/max(1,tiles) or 48
                speed_only=all(reason=="minimum_throughput" for reason in best["rejected_by"])
                def impact(pair):
                    row,rec=pair;q=receipt_for(row[0])
                    return row[5]*(preparation(q) if speed_only else float(q["calibration_max"])**2)
                changes=[];repaired=[]
                available=[p for p in repair_pairs if (work/f"{p[0][0]}.rch").is_file()]
                chosen=sorted(available,key=impact,reverse=True)[:4]
                if chosen:progress("detail","repair",f"Reencoding {len(chosen)} high-impact matrices; all other archives retained")
                for row,rec in chosen:
                    i=row[0];old=receipt_for(i)
                    # Accuracy repair keeps full allowed width; speed repair
                    # tries a narrower dictionary and one feedback pass.
                    width=6 if speed_only and preparation(old)>80 else 5 if speed_only else a.dictionary_bits
                    image=repair_dir/f"{i}.rwm";log=repair_dir/f"encode-{i}.log"
                    repair_env=dict(env,ROOTS_RCT_ENCODER=a.encoder,ROOTS_RCT_TILE_VERIFY=a.tile_verify,
                        ROOTS_RCT_CPU_SHARE=str(a.cpu_share),ROOTS_RCT_ENCODE_THREADS=str(a.encode_threads),
                        ROOTS_RCT_REFINE_PASSES=str(max(1,a.refine_passes)),ROOTS_RCT_DICTIONARY_BITS=str(width),
                        ROOTS_RCT_ADAPTIVE_ERROR=str(a.adaptive_error))
                    try:
                        run([probe,"encode",package/"base.gguf",repair_selection,i,work,image],log,timeout=7200,env=repair_env)
                        q=receipt_for(i,log);n=image.stat().st_size
                        require(int(q["id"])==i and q["tensor"]==row[-1] and int(q["weights"])==row[1]*row[2] and int(q["stored_bytes"])==n,"repair archive identity")
                        require(0<n<=256*MIB and int(q["measured_tiles"])==int(q["tiles"]),"repair coverage")
                        error=float(q["calibration_max"]);old_error=float(old["calibration_max"])
                        require(math.isfinite(error) and error>=0,"repair error")
                        improved=(preparation(q)<preparation(old) and error<=old_error+0.005) if speed_only else error<old_error
                        if improved and n<row[5]:
                            backup=repair_dir/f"{i}.original.rwm";backup_log=repair_dir/f"{i}.original.log"
                            link_or_copy(weights/f"{i}.rwm",backup)
                            shutil.copyfile(entry/f"encode-{i}.log",backup_log)
                            digest=sha(image)
                            os.replace(image,weights/f"{i}.rwm");os.replace(log,entry/f"encode-{i}.log")
                            all_encoded[i]=(row,(i,n,digest));repaired.append(i)
                        changes.append(dict(id=i,width_limit=width,old_error=old_error,new_error=error,
                            old_lookup=preparation(old),new_lookup=preparation(q),accepted=i in repaired))
                    except (ValueError,OSError,subprocess.SubprocessError) as exc:
                        changes.append(dict(id=i,accepted=False,error=str(exc)))
                atomic_json(repair_dir/"repair-report.json",dict(strategy="speed" if speed_only else "quality",changes=changes))
                if repaired:
                    pairs=[all_encoded[i] for i in best["matrix_ids"]]
                    selected=[row for row,_ in pairs];records=[rec for _,rec in pairs]
                    a.rct_layers,first=fit_encoded_placement(info,selected,records,a.gpu_budget_bytes)
                    pairs=[(row,rec) for row,rec in pairs if int(re.match(r"blk\.(\d+)\.",row[-1])[1])>=first]
                    if pairs:
                        selected=[row for row,_ in pairs];records=[rec for _,rec in pairs]
                        env["ROOTS_RCT_CANDIDATE_GPU_LAYERS"]=str(a.rct_layers)
                        write_selection(selection,selected)
                        ok,quality=qualify("quality-repaired")
                        if ok:ok,quality=qualify("quality-full-repaired","full")
                if not chosen:progress("detail","repair","No retained activation captures; existing archives not changed")
        if not ok:
            measured=[v for v in quality_attempts if v.get("measured")]
            details="; ".join(f"{v['label']}: {v['logical_savings_pct']:.2f}% saved, {v['compressed_decode_tps']:.1f}/{v['stock_decode_tps']:.1f} t/s, rejected={','.join(v['rejected_by'])}" for v in measured[-3:])
            raise ValueError(f"No alternate representation mix or bounded repair met all targets. {details or 'Minimum savings not attainable at this placement'}; report: {quality_report}; reuse: --resume {entry} --dictionary-bits {a.dictionary_bits}")
    if not ok and a.resident_compile:
        # Drop the least favorable measured calibration-risk/savings
        # candidates first, never below the requested memory target.
        # Calibration is a ranking proxy; decoder quality remains authoritative.
        pairs=list(zip(selected,records))
        def risk(pair):
            row,rec=pair
            encoded=fields((entry/f"encode-{row[0]}.log").read_text(encoding="utf-8",errors="replace"),"rct_whole_matrix_encoded=yes")
            err=float(encoded[-1]["calibration_proxy"])
            require(math.isfinite(err) and err>=0,"invalid matrix calibration proxy")
            saved=row[5]-rec[1]
            return (err*err*row[5]/max(1,saved),row[-1])
        pairs.sort(key=risk)
        initial=len(pairs)
        counts=sorted({max(1,int(initial*f)) for f in ((.5,.25,.125,0) if search_fallback else (.90,.80,.70,.50,.25,0))}-{initial},reverse=True)
        for keep in counts:
            subset=pairs[:keep]
            selected=[row for row,_ in subset];records=[rec for _,rec in subset]
            a.rct_layers,first=fit_encoded_placement(info,selected,records,a.gpu_budget_bytes)
            subset=[(row,rec) for row,rec in zip(selected,records) if int(re.match(r"blk\.(\d+)\.",row[-1])[1])>=first]
            if not subset:continue
            selected=[row for row,_ in subset];records=[rec for _,rec in subset]
            env["ROOTS_RCT_CANDIDATE_GPU_LAYERS"]=str(a.rct_layers)
            write_selection(selection,selected)
            ok,quality=qualify(f"quality-resident-{keep}")
            if ok and search_fallback:ok,quality=qualify(f"quality-search-full-{keep}","full")
            if ok:break
            if quality.get("rejected_by")==["minimum_savings"]:break
        if not ok:
            measured=[v for v in quality_attempts if v.get("measured")]
            details="; ".join(f"{v['label']}: {v['logical_savings_pct']:.2f}% saved, {v['compressed_decode_tps']:.1f}/{v['stock_decode_tps']:.1f} t/s, rejected={','.join(v['rejected_by'])}" for v in measured[-3:])
            raise ValueError(f"No compressed subset passed. {details or 'Minimum savings not attainable'}; report: {quality_report}; reuse: --resume {entry} --dictionary-bits {a.dictionary_bits}")
    if not ok and len(selected)>1:
        # One bounded fallback: reduce the candidate coverage, reuse the
        # encoded archives, and repeat held-out decoder qualification.
        progress("detail","quality","Initial coverage rejected; retry with a smaller compressed subset")
        keep=max(1,len(selected)//2)
        selected=selected[:keep];records=records[:keep]
        write_selection(selection,selected)
        ok,quality=qualify("quality-reduced")
    require(ok,"RCT teacher-forced quality policy rejected; no package published")
    require(sum(r[1] for r in records)<sum(r[5] for r in selected),"qualified RCT subset does not save resident weight bytes")
    quality["selected_matrices"]=len(selected)
    quality["selected_original_bytes"]=sum(row[5] for row in selected)
    quality["selected_archive_bytes"]=sum(rec[1] for rec in records)
    quality["logical_savings_pct"]=100*(quality["selected_original_bytes"]-quality["selected_archive_bytes"])/size
    require(quality["logical_savings_pct"]>=a.min_savings_pct,f"Candidate saves only {quality['logical_savings_pct']:.2f}% of source bytes; minimum is {a.min_savings_pct:.2f}%. Existing model unchanged.")
    quality["representation_plan"]=[]
    for row,rec in zip(selected,records):
        receipt=fields((entry/f"encode-{row[0]}.log").read_text(encoding="utf-8",errors="replace"),"rct_whole_matrix_encoded=yes")[0]
        widths={str(bits):int(receipt[f"bits{bits}_tiles"]) for bits in (5,6,8) if f"bits{bits}_tiles" in receipt}
        if widths:require(sum(widths.values())==int(receipt["tiles"]),"matrix dictionary-width inventory")
        quality["representation_plan"].append(dict(tensor=row[-1],representation="rwm_dictionary",
            original_bytes=row[5],archive_bytes=rec[1],dictionary_width_tiles=widths or None))
    quality["remaining_representation"]="original_quantized_weights (RAX eligible where supported)"
    quality["dictionary_bits_limit"]=a.dictionary_bits
    quality["automatic_repair_report"]=str(entry/"repair"/"repair-report.json") if (entry/"repair"/"repair-report.json").exists() else None
    quality["encoder"]=a.encoder
    quality["cpu_share"]=a.cpu_share
    quality["refine_passes"]=a.refine_passes
    quality["calibration_error_budget"]=a.adaptive_error if a.resident_compile else None
    quality["calibration_guard"]="decoder_qualified_search" if search_fallback else "active" if a.resident_compile else "legacy"
    quality["tile_verify"]=a.tile_verify
    quality["teacher_tokens"]=int(quality.get("teacher_tokens",0))
    stage(6,"Integrity manifest","Hash every block and bind the compressed archives to the package")
    block=MIB;hashes=[];whole=hashlib.sha256();done=0;last=0
    with (package/"base.gguf").open("rb") as f:
        for data in iter(lambda:f.read(block),b""):
            whole.update(data);hashes.append(hashlib.sha256(data).hexdigest());done+=len(data)
            now=time.monotonic()
            if now-last>=.25 or done==size:
                progress("units",done,size,"Hashing package integrity blocks");last=now
    require(whole.hexdigest()==a.source_sha,"model snapshot identity changed")
    lines=[f"RPK2 fused-direct {size} {whole.hexdigest()} {selection.stat().st_size} {sha(selection)} {len(records)}"]
    lines += [f"{i} {n} {h}" for i,n,h in records]
    lines += [f"{block} {len(hashes)}",*hashes]
    (package/"package.rct").write_text("\n".join(lines)+"\n",encoding="ascii")
    return package,quality

def select_route(rows,goal,minimum=5):
    rows=[r for r in rows if not r.get("benchmark_only")]
    require(rows,"no qualified replayable execution routes")
    def metric(r):
        if goal=="decode":return 1/r["decode_tps"]
        first=r.get("first_token_from_launch_ms",r["startup_ms"]+r["ttft_ms"])
        if goal=="startup":return first
        return first+r["tokens"]*1000/r["decode_tps"]
    best=rows[0]
    for r in rows[1:]:
        if metric(r)<metric(best)*(1-minimum/100):best=r
    return best

def try_rax(engine,rows,failures,entry,prompt,context,tokens,goal,policy,qualification="full",storage="auto"):
    if policy=="off":return
    baseline=select_route(storage_candidates([x for x in rows if "--cuda-streaming" not in x["args"]],storage),goal)
    family="all" if policy in ("auto","all") else policy
    label="rax-"+family
    try:
        candidate=rct_trial(engine,Path(baseline["package"]),[*baseline["args"],"--rax-live","4","--rax-backend-filter",family],
            entry,label,prompt,context,tokens,qualification)
        log=(entry/(label+".log")).read_text(encoding="utf-8",errors="replace")
        coverage=fields(log,"rax_backend_coverage=yes")
        require(len(coverage)==1 and int(coverage[0].get("submitted_matrices",0))>0 and
            int(coverage[0].get("host_submissions",0))>0,"RAX has no live backend submissions")
        require(candidate["token_sha256"]==baseline["token_sha256"],"RAX token parity rejected")
        # Benchmark and ordinary requests use the same per-loaded-model
        # audited backend. Retain a stock candidate and charge admission.
        candidate["rax_coverage"]=coverage[0]
        rows.append(dict(candidate,package=baseline["package"],tokens=baseline["tokens"],
            admission="per-loaded-model shadow audit and fresh backend context"))
    except (ValueError,OSError,subprocess.SubprocessError) as e:
        failures.append(str(e));progress("detail","RAX fallback",str(e))


def preferred_map(model, explicit=None):
    if explicit:
        return opt.discover_map(model, [model.parent], explicit)
    # A discovered map is an optional storage cache, not a caller
    # requirement. Prefer tuned/adjacent layouts but never stop compilation
    # merely because an automatically discovered cache is stale.
    model=Path(model)
    candidates=[Path(str(model)+".tuned.rootsmap"),model.with_suffix(".rootsmap"),Path(str(model)+".rootsmap")]
    visited=set()
    for candidate in candidates:
        try:
            if not candidate.is_file():continue
            candidate=candidate.resolve()
            if candidate in visited:continue
            visited.add(candidate)
            if opt.matching_map(model,candidate):return candidate
            progress("detail","storage","Ignoring incompatible cached RootsMap: "+str(candidate))
        except (OSError,ValueError,UnicodeError) as ex:
            progress("detail","storage","Ignoring unavailable cached RootsMap: "+str(ex))
    # Other layouts can coexist. In automatic mode choose the first
    # compatible deterministic candidate rather than require an explicit path.
    for candidate in opt.find_maps([model.parent]):
        try:
            candidate=candidate.resolve()
            if candidate in visited:continue
            visited.add(candidate)
            if opt.matching_map(model,candidate):return candidate
        except (OSError,ValueError,UnicodeError):continue
    return None

def compile_storage_map(model,explicit,storage,compile_only):
    if explicit:
        require(storage!="mapped","--map conflicts with --storage mapped")
        return preferred_map(model,explicit)
    if storage=="mapped":return None
    if compile_only and storage=="auto":
        # Encoding reads the original GGUF. Discovery belongs to serving,
        # so avoid inspecting or hashing storage caches during compilation.
        return None
    return preferred_map(model)

def adjacent_maps(model):
    return list(dict.fromkeys([Path(str(model)+".tuned.rootsmap"),model.with_suffix(".rootsmap"),Path(str(model)+".rootsmap")]))

def map_hint(model,manifest):
    return f'roots.cmd rootsmap "{model}" --repair --map "{manifest}"'

def old_map_channels(manifest):
    # Original tuning weights are not stored in ROOTS_STRIPE_1.
    # Recover the observed per-lane byte shares and original shard parents.
    # Do not silently drop a missing drive or switch to unrelated disks.
    require(manifest.stat().st_size<=128*MIB,"old map exceeds size limit")
    with manifest.open(encoding="utf-8") as stream:
        header=stream.readline().split()
        require(len(header)==5 and header[0]=="ROOTS_STRIPE_1","invalid map header; specify --cache-channel for each desired drive")
        lanes=int(header[3]);count=int(header[4])
        require(1<=lanes<=16 and 1<=count<=1000000,"invalid map lane/stripe count")
        paths=[]
        for _ in range(lanes):
            path=json.loads(stream.readline())
            require(isinstance(path,str) and Path(path).is_absolute(),"invalid old shard path")
            paths.append(Path(path))
        totals=[0]*lanes
        for _ in range(count):
            logical,physical,n,lane=map(int,stream.readline().split())
            require(0<=lane<lanes and n>0,"invalid old stripe")
            totals[lane]+=n
    # Use the parent of the private shard directory as the new cache root
    # only if the parent is available. Preserve the original drive.
    maximum=max(totals)
    require(maximum>0 and all(totals),"empty old lane; specify --cache-channel")
    roots=[path.parent.parent for path in paths]
    require(len(set(roots))==lanes,"ambiguous original cache roots; specify --cache-channel")
    return [(root,max(1,round(total/maximum*10000))) for root,total in zip(roots,totals)]

def repair_rootsmap(model,manifest,engine,channels=None):
    model=model.resolve(strict=True);manifest=manifest.absolute()
    require(manifest.is_file(),"repair requires an existing manifest")
    before=opt.identity(manifest,True)
    source_before=opt.identity(model)
    if channels is None:
        try:channels=old_map_channels(manifest)
        except (OSError,ValueError,TypeError) as ex:
            raise ValueError(f"Cannot recover old array layout: {ex}. Supply --cache-channel PATH WEIGHT for each drive.") from ex
    planned=opt.plan_cache_channels(model.stat().st_size,channels)
    require(len(planned)==len(channels),"Not all requested array drives have space or are available; free space or supply explicit --cache-channel PATH WEIGHT. Old map unchanged.")
    stamp=str(time.time_ns())
    candidate=manifest.with_name(manifest.name+".repair-"+stamp+".rootsmap")
    backup=manifest.with_name(manifest.name+".backup-"+stamp)
    print("Rebuilding RootsMap on:",flush=True)
    for directory,weight in planned:print(f"  {directory} (relative weight {weight})",flush=True)
    print("Original manifest and shards remain intact until the replacement passes its storage check.",flush=True)
    opt.prepare_map(engine,model,candidate,planned)
    new_layout=opt.map_identity(candidate)
    require(len(new_layout["shards"])==len(planned),"replacement dropped an array lane; old map unchanged")
    require(opt.identity(model)==source_before,"source changed during rebuild; old map unchanged")
    require(opt.identity(manifest,True)==before,"old manifest changed during rebuild; refusing replacement")
    require(opt.map_problem(model,candidate) is None,"replacement map invalid; old map unchanged")
    shutil.copy2(manifest,backup)
    os.replace(candidate,manifest)
    print(f"RootsMap repaired: {manifest}\nPrevious manifest: {backup}\nPrevious shards retained; remove only when no runtime uses them.",flush=True)
    return manifest

def choose_storage_map(model,explicit,policy,engine,channels=None,create=False,lookup_model=None):
    model=Path(model).resolve(strict=True)
    lookup=Path(lookup_model) if lookup_model else model
    candidates=[Path(explicit).absolute()] if explicit else adjacent_maps(lookup)
    bad=[]
    for manifest in candidates:
        if not manifest.is_file():
            if explicit:raise ValueError(f"RootsMap not found: {manifest}. Run roots.cmd rootsmap \"{model}\" to create one.")
            continue
        problem=opt.map_problem(model,manifest)
        if problem is None:return manifest
        bad.append((manifest,problem))
        print(f"RootsMap needs attention: {manifest}\n  {problem}\n  Repair: {map_hint(model,manifest)}",file=sys.stderr,flush=True)
        if policy=="repair":return repair_rootsmap(model,manifest,engine,channels)
    if bad:
        manifest,problem=bad[0]
        if policy=="ask" and sys.stdin.isatty():
            answer=input("Rebuild RootsMap using the original array drives? [y/N] ").strip().lower()
            if answer in ("y","yes"):return repair_rootsmap(model,manifest,engine,channels)
        if explicit or policy=="fail" or create:
            raise ValueError(f"RootsMap not repaired. {map_hint(model,manifest)}")
        print("Using mapped-file storage for this launch. Existing array was not modified.",file=sys.stderr,flush=True)
    elif policy=="fail":raise ValueError(f"No RootsMap found. Run roots.cmd rootsmap \"{model}\" to create one.")
    elif not create:
        other=preferred_map(model)
        if other:return other
        print(f"No compatible RootsMap found. To create one: roots.cmd rootsmap \"{model}\"",file=sys.stderr,flush=True)
    return None

def treemap(a):
    model=a.model.resolve(strict=True)
    require(model.is_file() and model.suffix.lower()==".gguf","single GGUF required")
    require(not re.search(r"-\d{5}-of-\d{5}\.gguf$",model.name,re.I),"split GGUF unsupported")
    size,_,_,meta=gguf.catalog(model)
    require(meta.get("split.count",1)==1,"split GGUF unsupported")
    channels=[(Path(p),int(w)) for p,w in a.cache_channel] if a.cache_channel else None
    target=Path(a.map).absolute() if a.map else next((p for p in adjacent_maps(model) if p.is_file()),None)
    if a.check:
        require(target is not None and target.is_file(),"No RootsMap exists; run roots.cmd rootsmap MODEL")
        problem=opt.map_problem(model,target)
        require(problem is None,f"{target}: {problem}. Repair: {map_hint(model,target)}")
        print(f"RootsMap ready: {target}",flush=True);return 0
    engine=native_executable("roots-rct",a.engine)
    existing=choose_storage_map(model,a.map,"repair" if a.repair else "ask",engine,channels,create=True)
    reused=existing is not None and not a.repair
    if existing is None:
        output=(a.output or Path(str(model)+".rootsmap")).resolve()
        require(not output.exists(),"refusing to overwrite an existing map")
        existing=opt.prepare_map(engine,model,output,channels)
    elif a.output and a.output.resolve()!=existing:
        raise ValueError("Matching map already exists; reuse it instead of duplicating shards: "+str(existing))
    identity=opt.map_identity(existing)
    print("roots_treemap="+json.dumps(dict(path=str(existing),reused=reused,
        logical_bytes=size,lanes=len(identity["shards"]),
        shards=[dict(path=x["path"],bytes=x["bytes"]) for x in identity["shards"]],
        verification="geometry_and_sample_match")),flush=True)
    return 0

def check_encoder_capabilities(probe,tile_verify,require_guard=False,dictionary_bits=5):
    # The Python planner may have been updated without rebuilding its native
    # companion. Check before hashing, copying or calibrating any weights.
    if tile_verify!="none" and not require_guard and dictionary_bits==5:return
    result=subprocess.run([str(probe),"encoder-capabilities"],capture_output=True,text=True,timeout=15)
    if result.returncode==0 and "rct_encoder_capabilities=yes" in result.stdout and "tile_verify=none,full,gpu" in result.stdout and (not require_guard or "calibration_guard=1" in result.stdout) and (dictionary_bits==5 or "dictionary_bits=5,6,8" in result.stdout):
        return
    if os.name=="nt":
        rebuild=f'cmake --build "{probe.parent.parent if probe.parent.name.lower() in ("release","debug","relwithdebinfo","minsizerel") else probe.parent}" --config Release --target rct-whole-probe --parallel'
    else:
        rebuild=f'cmake --build "{probe.parent}" --target rct-whole-probe --parallel'
    raise ValueError(f"Native encoder is outdated or lacks compile-only verification policy: {probe}. Rebuild it with: {rebuild}")

def main_prepare(a):
    stage(1,"Inventory","Inspect GGUF tensors, identify GPU capacity and prepare source identity")
    source=a.model.resolve(strict=True)
    require(source.is_file() and source.suffix.lower()==".gguf","single GGUF required")
    info=gguf.catalog(source);size,base,directory,meta=info
    require(meta.get("split.count",1)==1 and not re.search(r"-\d{5}-of-\d{5}\.gguf$",source.name,re.I),"split GGUF unsupported")
    fmt="gguf" if a.format=="auto" else a.format
    build=ROOT/"build/rct/Release"
    engine=native_executable("roots-rct" if fmt=="rct" else "roots-llama",a.engine)
    probe=None
    if fmt=="rct":
        sibling=engine.with_name("rct-whole-probe"+(".exe" if os.name=="nt" else ""))
        probe=native_executable("rct-whole-probe",a.probe or (sibling if sibling.is_file() else None))
        check_encoder_capabilities(probe,a.tile_verify,a.resident_compile and not a.reuse_encoded,a.dictionary_bits)
    cache=a.cache.resolve();cache.mkdir(parents=True,exist_ok=True)
    gpu=select_gpu(a.device)
    if fmt=="rct":
        # Reserve additional room for native compressed workspaces and KV.
        available=max(0,gpu["free"]-2560*MIB)
        layer_count=len({int(m[1]) for name in directory if (m:=re.match(r"blk\.(\d+)\.",name))})
        require(layer_count>0 and available>0,"insufficient CUDA memory or unsupported layer directory")
        a.capture_layers=a.layers or (256 if size<=available else max(2,min(layer_count,int(layer_count*available/size))))
        a.rct_layers=a.capture_layers
        if a.resident_compile:
            a.gpu_budget_bytes=min(a.resident_mib*MIB,available)
            # This is only the reference capture placement. Candidate GPU
            # placement is calculated from actual encoded bytes after encoding.
            a.rct_layers=256 if size<=a.gpu_budget_bytes else max(2,min(layer_count,int(layer_count*a.gpu_budget_bytes/size)))
            print(f"rct_compile_placement=yes requested_gpu_mib={a.resident_mib} effective_gpu_mib={a.gpu_budget_bytes//MIB} gpu_layers={a.rct_layers} cpu_overflow={a.rct_layers!=256}",flush=True)
        os.environ["ROOTS_RCT_GPU_LAYERS"]=str(a.capture_layers)
    source_id=tracked_hash(source,"Hash original model");a.source_sha=source_id["sha256"]
    if a.reuse_encoded==Path("latest"):
        a.reuse_encoded=find_resume_attempt(cache,size,a.source_sha,a.dictionary_bits)
        print(f"rct_resume=yes attempt={a.reuse_encoded}",flush=True)
    requested=compile_storage_map(source,a.map,a.storage,fmt=="rct" and (a.qualification=="none" or (a.resident_compile and a.qualification=="quick")))
    if requested:progress("detail","storage","Reusing "+str(requested))
    channels=[(Path(p),int(w)) for p,w in a.cache_channel] if a.cache_channel else None
    # Keep source model, runtime and policy in the cache identity. An exact
    # source hash is required even on reuse. Free memory is admission, not ID.
    config=dict(schema=1,source=source_id,architecture=meta.get("general.architecture"),
        engine=opt.identity(engine,True),probe=opt.identity(probe,True) if probe else None,
        planner=sha(Path(__file__)),optimizer=sha(ROOT/"scripts/roots-optimize.py"),
        hardware=opt.hardware(),device_uuid=gpu["uuid"],format=fmt,goal=a.goal,context=a.context,tokens=a.tokens,
        prompt=a.prompt,matrices=a.matrices,coverage=a.coverage,rax=a.rax,encoder=a.encoder,tile_verify=a.tile_verify,cpu_share=a.cpu_share,refine_passes=a.refine_passes,qualification=a.qualification,reuse_encoded=str(a.reuse_encoded.resolve()) if a.reuse_encoded else None,quality=[a.min_agreement,a.max_kl,a.max_nll],
        map=opt.map_identity(requested) if requested else None,storage=a.storage,
        channels=[(str(p.resolve()),w) for p,w in channels] if channels else None,
        layers=a.layers,rct_layers=a.rct_layers if fmt=="rct" else None,
        resident_compile=a.resident_compile,resident_mib=a.resident_mib,gpu_budget_bytes=a.gpu_budget_bytes if a.resident_compile and fmt=="rct" else None,adaptive_error=a.adaptive_error,min_cold_tps=a.min_cold_tps,quality_search=a.quality_search,dictionary_bits=a.dictionary_bits,min_relative_tps=a.min_relative_tps,min_savings_pct=a.min_savings_pct)
    # JSON round trip normalizes tuples for stable comparison.
    config=json.loads(json.dumps(config))
    key=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:32]
    work_cache=model_work_root(cache) if fmt=="rct" else cache
    work_cache.mkdir(parents=True,exist_ok=True)
    entry=work_cache/key;entry.mkdir(exist_ok=True)
    plan=entry/"model.plan.json"
    if plan.is_file():
        saved=json.loads(plan.read_text(encoding="utf-8"))
        saved_config=dict(saved["config"])
        if a.resident_compile:saved_config["rct_layers"]=config["rct_layers"]
        require(saved_config==config,"model plan identity mismatch")
        validate(saved)
        stage(10,"Complete","Existing qualified model plan reused")
        progress("complete","reused")
        published=publish_bundle(cache,a.name,saved) if fmt=="rct" else plan
        if fmt!="rct":register_plan(cache,a.name,plan)
        print("roots_model_plan="+json.dumps({"path":str(published),"reused":True,"format":fmt}),flush=True)
        return 0
    # Exclusive writer. An interrupted candidate is not a published plan.
    lock=entry/"preparing.lock"
    with lock.open("x",encoding="ascii") as f:f.write(str(os.getpid()))
    try:
        # Failed/incomplete attempts are retained as diagnostics. Never reuse
        # their output or overwrite a previously qualified plan.
        trial=Path(tempfile.mkdtemp(prefix="attempt-",dir=entry))
        progress("detail","workspace",str(trial))
        if fmt=="rct":atomic_json(trial/"compile-policy.json",dict(dictionary_bits=a.dictionary_bits,adaptive_error=a.adaptive_error,source_sha=a.source_sha))
        if fmt=="gguf":
            stage(2,"Route qualification","Benchmark supported original GGUF execution routes")
            layers=a.layers or layers_for(directory,size,gpu_free())
            args=[sys.executable,ROOT/"scripts/roots-optimize.py","optimize","--engine",engine,
                "--model",source,"--output",trial/"stock.profile.json","--layers",layers,
                "--context",a.context,"--tokens",a.tokens,"--prompt",a.prompt,"--goal",a.goal]
            if requested:args+=["--map",requested]
            if channels:
                for p,w in channels:args+=["--cache-channel",p,w]
            run(args,trial/"optimize.log")
            stock=json.loads((trial/"stock.profile.json").read_text(encoding="utf-8"))
            result=dict(config=config,route=stock["selected"],profile=str(trial/"stock.profile.json"),
                profile_sha256=sha(trial/"stock.profile.json"),placement=dict(device="CUDA0",requested_gpu_layers=layers),
                arithmetic="stock",compression="original quantization",layer_order="native runtime",quality="exact sampled token parity")
        else:
            package,quality=encode_rct(a,trial,source,info,engine,probe)
            if a.resident_compile:
                config["rct_layers"]=a.rct_layers
                os.environ["ROOTS_RCT_GPU_LAYERS"]=str(a.rct_layers)
            if a.qualification=="none" or (a.resident_compile and a.qualification=="quick"):
                # Quick checks decoder quality only; do not run storage-array,
                # full-route or cold-throughput benchmarks.
                quality_checked=a.qualification=="quick"
                # Select an executable policy, not a claimed measured winner.
                if a.storage=="array":require(requested is not None,"array policy requires an existing RootsMap; create it separately")
                flags=array_flags(requested) if requested and a.storage!="mapped" else ["--startup-route","mapped","--native-batch","16","--shared-batch-workspace","1"]
                workers=bool(requested and a.storage!="mapped" and a.rct_layers==256)
                flags+=["--workers-auto","1" if workers else "0"]
                if a.rax!="off":flags+=["--rax-live","4","--rax-backend-filter","q6" if a.rax=="q6" else "all"]
                best=dict(label="compiled",args=flags,package=str(package),qualification="quick",
                    qualification_status="not_measured")
                result=dict(config=config,route=best["label"],package=best["package"],args=flags,
                    package_sha256=sha(package/"package.rct"),candidates=[best],failed=[],
                    placement=dict(device="CUDA0",requested_gpu_layers=a.rct_layers,
                        overflow="elastic workers" if workers else "system RAM / CPU execution",dynamic_dma_paging=workers),
                    arithmetic="RCT hybrid",compression="RWM1 approximate selected projections",
                    layer_order="native runtime",quality=quality,qualification_status="decoder_checked" if quality_checked else "not_measured")
                stage(10,"Publish","Publish quality-checked model; route throughput not qualified" if quality_checked else "Publish compiled model; quality and throughput not measured")
                require(opt.identity(source)=={k:v for k,v in source_id.items() if k!="sha256"},"source identity changed")
                atomic_json(plan,result)
                published=publish_bundle(cache,a.name,result)
                if not a.keep_work:
                    shutil.rmtree(trial/"calibration",ignore_errors=True)
                    for log in trial.glob("*.log"):log.unlink(missing_ok=True)
                    # The container is now the authoritative matrix storage.
                    # Native-offset launch retains only the base/manifest
                    # adapter. Explicit legacy requalification can recover
                    # the archives from the bundle if requested later.
                    shutil.rmtree(package/"weights",ignore_errors=True)
                    for checkpoint in a.created_checkpoints:
                        shutil.rmtree(checkpoint,ignore_errors=True)
                progress("complete","quality checked (not route benchmarked)" if quality_checked else "compiled (not benchmarked)")
                print("roots_model_plan="+json.dumps({"path":str(published),"reused":False,"format":fmt,"qualified":False,"quality_checked":quality_checked}),flush=True)
                return 0
            stage(7,"Baseline execution","Benchmark authenticated mapped RCT generation and token parity")
            bench_tokens=min(a.tokens,16) if a.qualification=="quick" else a.tokens
            common=["--startup-route","mapped","--native-batch","16","--shared-batch-workspace","1"] if a.resident_compile else []
            reference=rct_trial(engine,package,common,trial,"mapped",a.prompt,a.context,bench_tokens,a.qualification)
            rows=[dict(reference,package=str(package),tokens=a.tokens)]
            failures=[]
            # Reuse the ordinary map, or create one with configured array
            # endpoints. The compact path authenticates every consumed block.
            try:
                stage(8,"Storage array","Reuse or create RootsMap; remove archive-backed blocks and distribute packed shards")
                if a.storage=="mapped":raise StopIteration
                chosen=preferred_map(source,requested)
                if chosen is None:chosen=opt.prepare_map(engine,source,trial/"original.rootsmap",channels)
                if a.storage!="mapped":
                    rows.append(dict(array_trial(engine,package,chosen,trial,a.prompt,a.context,bench_tokens,a.qualification,reference),tokens=a.tokens))
                # Quick mode reuses existing shards instead of allocating another whole model.
                if a.qualification=="quick" or a.storage=="mapped":
                    raise StopIteration
                compact=trial/"compact";packed=trial/"packed.rootsmap"
                run([engine,"prepare-compact",package,compact,"1"],trial/"compact.log")
                # Preserve an existing tuned layout unless the operator
                # explicitly supplies weights for exactly these shard roots.
                weights=[]
                if channels:
                    shard_paths=opt.map_identity(chosen)["shards"]
                    roots={Path(p).resolve().anchor.casefold():w for p,w in channels}
                    require(len(roots)==len(channels) and all(Path(x["path"]).anchor.casefold() in roots for x in shard_paths),
                        "packed weights must cover each existing shard volume")
                    weights=[roots[Path(x["path"]).anchor.casefold()] for x in shard_paths]
                run([engine,"prepare-packed-map",compact,chosen,packed,*weights],trial/"packed.log")
                stage(9,"Route qualification","Compare packed and streamed execution with the baseline token hash")
                flags=packed_flags(packed)
                row=rct_trial(engine,compact,flags,trial,"packed",a.prompt,a.context,bench_tokens,a.qualification)
                require(row["token_sha256"]==reference["token_sha256"],"packed RCT route token mismatch")
                rows.append(dict(row,package=str(compact),tokens=a.tokens))
                if a.qualification=="full":
                    try:
                        streamed=rct_trial(engine,compact,[*flags,"--cuda-streaming","1"],trial,"streaming",a.prompt,a.context,bench_tokens,a.qualification)
                        require(streamed["token_sha256"]==reference["token_sha256"],"streaming RCT route token mismatch")
                        rows.append(dict(streamed,package=str(compact),tokens=a.tokens))
                    except (ValueError,OSError,subprocess.SubprocessError) as e:
                        failures.append(str(e));progress("detail","fallback",str(e))
            except StopIteration:
                pass
            except (ValueError,OSError,subprocess.SubprocessError) as e:
                failures.append(str(e));progress("detail","fallback",str(e))
            try_rax(engine,rows,failures,trial,a.prompt,a.context,bench_tokens,a.goal,a.rax,a.qualification,a.storage)
            best=select_route(storage_candidates(rows,a.storage),a.goal)
            if a.resident_compile:
                # Speed-test scores alone do not prove server performance.
                # Qualify the exact saved nonstreaming route with workers,
                # no KV/operation memo, and distinct held-out prompts.
                candidates_resident=[r for r in storage_candidates(rows,a.storage) if "--cuda-streaming" not in r["args"] and not r.get("benchmark_only")]
                candidates_resident.sort(key=lambda r:(-r["decode_tps"],r["startup_ms"]))
                accepted=None
                for candidate in candidates_resident:
                    args=list(candidate["args"])
                    for flag,value in (("--startup-route","mapped"),("--native-batch","16"),("--shared-batch-workspace","1")):
                        if flag not in args:args.extend([flag,value])
                    if "--workers-auto" not in args:args.extend(["--workers-auto","1" if a.rct_layers==256 else "0"])
                    expected_workers="yes" if args[args.index("--workers-auto")+1]=="1" else "no"
                    # Store the settings actually measured, including the
                    # same workers mode the HTTP server will use.
                    log=trial/("cold-"+candidate["label"]+".log")
                    try:
                        report=run([engine,"--package",candidate["package"],*args,
                            "--cold-qualify","--min-cold-tps",str(a.min_cold_tps),"--ctx",str(a.context),
                            "--tokens",str(max(32,a.tokens))],log,env=dict(os.environ,ROOTS_RCT_QUALIFICATION=a.qualification))
                        q=fields(report,"rct_cold_qualification=yes")
                        require(len(q)==1 and q[0]["passed"]=="yes" and q[0]["memo"]=="no" and
                            q[0]["kv_reused"]=="0" and q[0]["workers"]==expected_workers and int(q[0]["prompts"])==3 and
                            float(q[0]["min_tps"])>=a.min_cold_tps,"cold resident qualification incomplete")
                        candidate["args"]=args
                        candidate["cold_qualification"]=q[0]
                        accepted=candidate;break
                    except (ValueError,OSError,subprocess.SubprocessError) as ex:
                        failures.append(str(ex))
                require(accepted is not None,"no resident execution route meets uncached throughput target; see cold-* logs in "+str(trial))
                best=accepted
            result=dict(config=config,route=best["label"],package=best["package"],args=best["args"],
                package_sha256=sha(Path(best["package"])/"package.rct"),candidates=rows,failed=failures,
                placement=dict(device="CUDA0",requested_gpu_layers=a.rct_layers,overflow="system RAM / CPU execution",dynamic_dma_paging=False),arithmetic="RCT hybrid",
                compression="RWM1 approximate selected projections; raw remaining quantized weights",
                layer_order="dependency-gated CUDA graph" if best["label"]=="streaming" else "native runtime",quality=quality)
        if a.resident_compile:
            worker_route=best["cold_qualification"]["workers"]=="yes"
            result["placement"]=dict(device="CUDA0",requested_gpu_layers=a.rct_layers,overflow="elastic workers" if worker_route else "system RAM / CPU execution",dynamic_dma_paging=worker_route,gpu_budget_bytes=a.gpu_budget_bytes)
            result["cold_qualification"]=best["cold_qualification"]
        stage(10,"Publish","Verify source identity again and atomically publish the qualified execution plan")
        require(tracked_hash(source,"Final source SHA-256")==source_id,"source changed during qualification")
        atomic_json(plan,result)
        published=publish_bundle(cache,a.name,result) if fmt=="rct" else plan
        if fmt!="rct":register_plan(cache,a.name,plan)
        progress("complete","qualified")
        print("roots_model_plan="+json.dumps({"path":str(published),"reused":False,"format":fmt}),flush=True)
        return 0
    finally:
        lock.unlink(missing_ok=True)

def validate(p,verify_source=False,engine_override=None):
    c=p["config"]
    select_gpu(c["device_uuid"])
    require(c["schema"]==1 and c["format"] in ("gguf","rct"),"unsupported model plan schema or format")
    # Planner source hashes are cache/provenance identities, not a native
    # RCT execution ABI. A compatible saved plan is self-contained.
    planner_changed=c["planner"]!=sha(Path(__file__)) or c["optimizer"]!=sha(ROOT/"scripts/roots-optimize.py")
    if c["format"]=="gguf":
        require(not planner_changed,"GGUF planner or optimizer changed; replan")
    else:
        chosen=[x for x in p["candidates"] if x["label"]==p["route"]]
        require(len(chosen)==1 and not chosen[0].get("benchmark_only") and
            chosen[0]["args"]==p["args"] and chosen[0]["package"]==p["package"] and
            chosen[0].get("qualification","full") in ("quick","full"),
            "RCT plan route contract changed; use roots requalify --plan PLAN")
        if planner_changed:
            print("roots_plan_compatibility=yes schema=1 planner_changed=yes native_integrity_required=yes",file=sys.stderr,flush=True)
    if c["format"]=="gguf" or verify_source:
        current=opt.identity(c["source"]["path"],verify_source)
        expected=c["source"] if verify_source else {k:v for k,v in c["source"].items() if k!="sha256"}
        require(current==expected,"source model identity changed")
    # The native RCT package is self-contained; the original GGUF is not
    # a runtime dependency. Its digest remains in the preparation provenance.
    require(opt.hardware()==c["hardware"],"hardware changed; requalify on the current device")
    if engine_override is None:
        require(opt.identity(c["engine"]["path"],True)==c["engine"],
            "runtime changed; "+("use roots requalify --plan PLAN (no reencoding)" if c["format"]=="rct" else "replan"))
    else:
        require(c["format"]=="rct" and engine_override.resolve(strict=True).is_file(),"explicit local RCT engine required")
        print("roots_engine_override=explicit runtime_requalification_required=yes path="+str(engine_override),file=sys.stderr,flush=True)
    if c["format"]=="gguf":
        require(sha(Path(p["profile"]))==p["profile_sha256"],"stock profile changed")
        opt.check_single_profile(json.loads(Path(p["profile"]).read_text(encoding="utf-8")))
    else:
        require(c["format"]=="rct" and sha(Path(p["package"])/"package.rct")==p["package_sha256"],"RCT plan manifest changed")
        # Native loader validates actual file/archive/packed-map contents.
        require(gpu_free()>1536*MIB,"CUDA residency headroom unavailable")
        os.environ["ROOTS_RCT_GPU_LAYERS"]=str(c.get("rct_layers") or 256)

def requalify(a):
    # Rebind an already encoded RCT package to the current native runtime.
    # Never rewrite the previous qualified plan or its archives.
    stage(1,"Inventory","Revalidate existing RCT archive manifest and select the original CUDA device")
    old=json.loads(a.plan.resolve(strict=True).read_text(encoding="utf-8"))
    c=dict(old["config"])
    require(c["schema"]==1 and c["format"]=="rct","requalification requires an existing RCT plan")
    package=Path(old["package"]).resolve(strict=True)
    require(sha(package/"package.rct")==old["package_sha256"],"existing package manifest changed")
    select_gpu(c["device_uuid"])
    previous=c.get("rct_layers") or 256
    layers=a.layers or previous
    require(previous<=layers<=256,"requalification cannot move omitted GPU projections to CPU")
    os.environ["ROOTS_RCT_GPU_LAYERS"]=str(layers)
    engine=(a.engine or ROOT/"build/rct/Release/roots-rct.exe").resolve(strict=True)
    entry=Path(tempfile.mkdtemp(prefix="requalify-",dir=a.plan.resolve().parent))
    prompt,context,tokens=c["prompt"],c["context"],c["tokens"]
    prior=next((x for x in old["candidates"] if x["label"]==old["route"]),None)
    require(prior is not None,"prior route receipt unavailable")
    tokens=prior.get("benchmark_tokens",tokens)  # Compare the same token horizon.
    goal=a.goal or c["goal"];failures=[]
    flags=list(old["args"])
    # Remove graph-specific and RAX flags from the reference.
    for flag in ("--cuda-streaming","--rax-live","--rax-backend-filter"):
        if flag in flags:
            i=flags.index(flag);del flags[i:i+2]
    stage(7,"Baseline execution","Retest the existing archives without reencoding")
    ref=rct_trial(engine,package,flags,entry,"reference",prompt,context,tokens,a.qualification)
    original_hash=next((x["token_sha256"] for x in old["candidates"] if x["label"]==old["route"]),None)
    require(ref["token_sha256"]==original_hash,"requalified runtime token mismatch against prior qualified plan")
    rows=[dict(ref,package=str(package),tokens=tokens)]
    if a.storage!="mapped" and not (package/"compact.zero-blocks").exists():
        try:
            stage(8,"Storage array","Prepare compact shards and retain original model files")
            source=Path(c["source"]["path"])
            chosen=preferred_map(source,a.map or (Path(c["map"]["path"]) if c.get("map") else None))
            require(chosen is not None,"original RootsMap unavailable")
            rows.append(array_trial(engine,package,chosen,entry,prompt,context,tokens,a.qualification,ref))
            if a.qualification=="quick":raise StopIteration
            # Full diagnostic mode can additionally create compact shards.
            compact=entry/"compact";packed=entry/"packed.rootsmap"
            run([engine,"prepare-compact",package,compact,"1"],entry/"compact.log")
            run([engine,"prepare-packed-map",compact,chosen,packed],entry/"packed.log")
            row=rct_trial(engine,compact,packed_flags(packed),entry,"packed",prompt,context,tokens,a.qualification)
            require(row["token_sha256"]==ref["token_sha256"],"packed route token mismatch")
            rows.append(dict(row,package=str(compact),tokens=tokens))
        except StopIteration:
            pass
        except (ValueError,OSError,subprocess.SubprocessError) as e:
            failures.append(str(e));print("Array/packed route rejected:",e,flush=True)
    stage(9,"Route qualification","Compare measured array and audited RAX routes")
    try_rax(engine,rows,failures,entry,prompt,context,tokens,goal,a.rax,a.qualification,a.storage)
    best=select_route(storage_candidates(rows,a.storage),goal)
    c.update(engine=opt.identity(engine,True),planner=sha(Path(__file__)),optimizer=sha(ROOT/"scripts/roots-optimize.py"),
        hardware=opt.hardware(),rct_layers=layers,layers=layers,goal=goal,rax=a.rax,storage=a.storage)
    result=dict(old,config=c,route=best["label"],package=best["package"],args=best["args"],
        package_sha256=sha(Path(best["package"])/"package.rct"),candidates=rows,failed=failures,
        placement=dict(device="CUDA0",requested_gpu_layers=layers,overflow="system RAM / CPU execution",dynamic_dma_paging=False),
        layer_order="native runtime")
    stage(10,"Publish","Publish a new qualified plan without changing the previous one")
    plan=entry/"model.plan.json";atomic_json(plan,result)
    progress("complete","qualified")
    print("roots_model_plan="+json.dumps(dict(path=str(plan),reused=False,format="rct")),flush=True)
    return 0

def run_resident(a):
    # Use exactly the retained server transport and native ResidentModel.
    # Do not translate an RCT archive plan into a raw GGUF silently.
    sys.path.insert(0,str(ROOT/"native/memory-fabric"))
    from rax_http_backend import RaxDecoder
    require(a.rax in ("plan","all"),"resident RAX uses the server's native execution policy")
    require(not a.map and not a.verify_source and not a.full_audit,"resident host owns its own ingress and qualification")
    require(not (a.interactive and (a.prompt is not None or a.benchmark)),"interactive conflicts with prompt/benchmark")
    a.gguf=a.model.resolve(strict=True)
    require(a.gguf.is_file() and a.gguf.suffix.lower()==".gguf","resident RAX requires a single GGUF")
    require(a.selection is None or isinstance(a.selection,str),"resident selection")
    a.selection=a.selection or "gpu@auto+elastic+workers"
    a.gpu_layers=a.gpu_layers or 30
    elastic_kv=getattr(a,"elastic_kv",False)
    a.context=a.context or (8192 if elastic_kv else 2048)
    a.threads=a.threads or 20
    a.threads_batch=a.threads_batch or 24
    a.exe=native_executable("roots-rax-host",a.host)
    tokens=0 if a.tokens is None else max(0,a.tokens)
    require((a.tokens is None or a.tokens>=-1) and tokens<=a.context and 1<=a.gpu_layers<=2147483647 and 128<=a.context<=131072 and
        1<=a.threads<=128 and 1<=a.threads_batch<=128,"resident model bounds")
    quiet=a.interactive and not getattr(a,"verbose",False)
    # Keep the native protocol and all diagnostics available, but out of the
    # conversation. One retained process, no extra model or inference pass.
    diagnostic=tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",errors="replace",
        prefix="roots-rax-",suffix=".log",delete=False)
    def log(message):
        print(message,file=diagnostic,flush=True)
    dispatch="roots_runtime_dispatch=resident_rax selection="+a.selection+" transport=shared_server_api"
    log(dispatch)
    if not quiet:
        print(dispatch,flush=True)
        print("roots_native_diagnostic_log="+diagnostic.name,flush=True)
    if quiet:
        print("\n ROOTS / RAX  |  "+a.gguf.stem,flush=True)
        print(" Loading model...",flush=True)
    start=time.monotonic()
    env=dict(os.environ)
    # A legacy zero environment setting must not silently turn off
    # the raw interactive memo. The CLI has an explicit opt-out.
    budget=getattr(a,"operation_memo_mib",None)
    if budget is not None:
        require(budget>=0,"operation memo budget must be nonnegative")
        env["ROOTS_RAX_OPERATION_MEMO_MIB"]=str(budget)
    elif not env.get("ROOTS_RAX_PERSIST_ARCHIVE") and a.selection.endswith(("+ready","+elastic","+elastic+workers","+workers+elastic","+compact")):
        if env.get("ROOTS_RAX_OPERATION_MEMO_MIB") in (None,"","0"):
            env["ROOTS_RAX_OPERATION_MEMO_MIB"]="256"
    log("roots_operation_memo_requested_mib="+env.get("ROOTS_RAX_OPERATION_MEMO_MIB","native_default"))
    partial=getattr(a,"partial_memo_mib",None)
    if partial is not None:
        require(partial>=0,"partial memo budget must be nonnegative")
        env["ROOTS_RAX_PARTIAL_MEMO_MIB"]=str(partial)
    log("roots_partial_memo_requested_mib="+env.get("ROOTS_RAX_PARTIAL_MEMO_MIB","0"))
    if elastic_kv:env["ROOTS_RAX_KV_VMM"]="1"
    if getattr(a,"attention",None):env["ROOTS_RAX_ATTENTION"]=a.attention
    # Text instructions use the model’s embedded template, just like the chat API.
    # Preserve explicit raw/formatted requests for completion and diagnostics.
    if a.prompt_mode is None:a.prompt_mode="chat"
    if a.prompt_mode!="chat":env["ROOTS_RAX_SKIP_CHAT_PROBE"]="1"
    else:env.pop("ROOTS_RAX_SKIP_CHAT_PROBE",None)
    decoder=None
    last=None
    history=[]
    try:
        def startup_progress(message):
            # Native diagnostic records only, not qualification-generated text.
            if message.startswith("rax_startup_phase="):
                print(" ROOTS / "+message.split("=",1)[1].replace("_"," "),flush=True)
            else:
                values=dict(part.split("=",1) for part in message.split() if "=" in part)
                print(f"   {values.get('stage','working')}  {values.get('completed','?')}/{values.get('total','?')} tokens",flush=True)
        decoder=RaxDecoder(a,env=env,diagnostic_stream=diagnostic,
                           startup_progress=startup_progress if quiet else None)
        startup=time.monotonic()-start
        if elastic_kv:require(decoder.status_data.get("kv_owner")=="rax_vmm","elastic KV unavailable; rebuild the paged RAX host")
        status=decoder.status_data
        if status.get("model_route")=="paged_routed" and env.get("ROOTS_RAX_OPERATION_MEMO_MIB") not in (None,"","0"):
            require(status.get("operation_memo_bytes",0)>0 and status.get("operation_memo_slots_per_tensor",0)>0,
                "requested RAX operation memo inactive; check native diagnostics "+diagnostic.name+" and rebuild "+str(a.exe))
            require(status.get("operation_memo_qualified")=="yes",
                "requested RAX operation memo is not qualified; rebuild "+str(a.exe))
        ready_record="roots_resident_ready="+json.dumps(dict(decoder.status_data,startup_ms=startup*1000))
        log(ready_record)
        if not quiet:print(ready_record,flush=True)
        require(decoder.status_data.get("token_streaming")=="yes",
            "resident RAX host is outdated; rebuild roots-rax-host for token streaming")
        if not tokens:
            require(decoder.status_data.get("automatic_prediction_budget")=="yes",
                "resident RAX host is outdated; rebuild roots-rax-host for automatic generation")
        # Never make a chat UI silently become a raw completion UI.
        if a.interactive and a.prompt_mode=="chat":
            require(decoder.status_data.get("chat_template_supported")=="yes",
                "embedded chat template unavailable; check native diagnostics and rebuild the RAX host if outdated")
            require(decoder.status_data.get("chat_history")=="yes","rebuild roots-rax-host to enable interactive conversation history")
        if quiet:
            print(f" Ready in {startup:.1f}s  |  {decoder.capacity:,} context  |  {a.prompt_mode} mode")
            status=decoder.status_data
            if status.get("pool_bytes") is not None:
                print(f" RAX paged experts  |  {status['pool_bytes']/2**30:.2f} GiB GPU pool  |  {status.get('workers','?')} workers  |  live KV {status.get('live_chat_kv','no')}")
            else:
                print(f" {status.get('model_route','resident')}  |  RAX projections {status.get('rax_admitted','unknown')}")
            if status.get("kv_owner")=="rax_vmm":
                print(f" KV / RAX VMM  |  {status['kv_committed_bytes']/2**20:.1f} MiB physical  |  {status['kv_reserved_bytes']/2**20:.1f} MiB virtual  |  {status['kv_prepared_cells']} cells committed")
            if status.get("model_route")=="paged_routed":
                memo_bytes=status.get("operation_memo_bytes",0)
                restored=status.get("persistent_operation_records_restored",0)+status.get("persistent_operation_records_imported",0)
                print(f" Operation memo  |  {'enabled' if memo_bytes else 'disabled'}  |  {memo_bytes/2**20:.1f} MiB RAM  |  {restored:,} restored records")
                if memo_bytes and status.get("operation_memo_policy"):
                    print(f" Memo coverage  |  {status.get('operation_memo_slots_per_tensor',0):,} slots/projection"
                          f"  |  target {status.get('operation_memo_target_slots',0):,}"
                          f"  |  all tokens, all routed projections"
                          + ("  |  RAM limited" if status.get("operation_memo_pressure_limited")=="yes" else ""))
                if memo_bytes and status.get("persistent_cache")=="yes" and "persistent_operation_records_indexed" in status:
                    print(f" Archive records  |  {status['persistent_operation_records_indexed']:,} indexed"
                          f"  |  {status.get('persistent_operation_records_rejected',0):,} rejected"
                          f"  |  {status.get('persistent_operation_index_unreadable',0):,} unreadable index slots")
                    if not restored:print(" No compatible exact records restored. /log shows selected archive and build identity.")
                print(f" Routing memo  |  restored {status.get('persistent_profile_restored','no')}  |  persistence {status.get('persistent_routing_cache',status.get('persistent_cache','no'))}")
                if env.get("ROOTS_RAX_PARTIAL_MEMO_MIB","0")!="0":
                    print(f" Hierarchical partial memo  |  {status.get('partial_memo_tensors',0)} admitted projections  |  {status.get('partial_memo_bytes',0)/2**20:.1f} MiB VRAM")
            print(" /help for commands  |  /quit to exit\n",flush=True)
        def complete(prompt):
            request_start=time.monotonic()
            first_token=None
            def emit(chunk):
                nonlocal first_token
                if first_token is None:first_token=(time.monotonic()-request_start)*1000
                content="".join(ch for ch in chunk if ch in "\n\t" or
                    (ord(ch)>=32 and not 127<=ord(ch)<=159))
                print(content,end="",flush=True)
            # Benchmark the same streaming native API used for interactive chat.
            streaming=True
            if a.interactive:print("\n ROOTS  /  generating...\n",flush=True)
            request=dict(prompt_mode=a.prompt_mode,n_predict=tokens,temperature=0)
            if a.interactive and a.prompt_mode=="chat":
                messages=history+[dict(role="user",content=prompt)]
                # Bound the wire payload, independently of the native context fitting.
                while len(messages)>1 and len(json.dumps(messages,ensure_ascii=False,separators=(",",":")).encode("utf-8"))>65536:
                    messages=messages[2:]
                request["messages"]=messages
            else:request["prompt"]=prompt
            result=decoder.complete(request,on_token=emit if streaming else None)
            if "messages" in request:
                history[:]=messages+[dict(role="assistant",content=result["content"])]
            telemetry=dict(result["telemetry"],tokens_predicted=result["tokens_predicted"],
                tokens_evaluated=result["tokens_evaluated"])
            if first_token is not None:telemetry["first_token_ms"]=first_token
            result["telemetry"].update(telemetry)
            if quiet:
                log("roots_resident_generation="+json.dumps(telemetry))
                first=f"  |  first {first_token/1000:.2f}s" if first_token is not None else ""
                print(f"\n\n ROOTS  /  {telemetry['tokens_per_second']:.1f} tok/s  |  {result['tokens_predicted']} tokens{first}\n",flush=True)
                print(f" KV reused {telemetry.get('prefill_tokens_reused',0)} / {result['tokens_evaluated']} prompt tokens"
                      f"  |  new prefill {telemetry.get('prefill_ms',0):.0f} ms"
                      f"  |  GPU expert hits {telemetry.get('expert_gpu_hit_rate',0)*100:.1f}%"
                      f"  |  operation memo {telemetry.get('operation_memo_hits',telemetry.get('dense_memo_hits',0))}"
                      f"/{telemetry.get('operation_memo_lookups',telemetry.get('dense_memo_lookups',0))}"
                      + (f"  |  bypassed {telemetry['operation_memo_bypassed_nodes']:,}"
                         f"  |  shared prep {telemetry.get('routed_prepared_reuses',0):,}"
                         if 'operation_memo_bypassed_nodes' in telemetry else "")+"\n",flush=True)
                if telemetry.get("partial_memo_tensors",0):
                    print(f" Partial memo  |  unchanged pairs {telemetry.get('partial_unchanged_pairs',0):,}"
                          f"  |  delta pairs {telemetry.get('partial_delta_pairs',0):,}"
                          f"  |  reused experts {telemetry.get('partial_reused_experts',0):,}"
                          f"  |  eligible pairs {telemetry.get('partial_eligible_pairs',0):,}",flush=True)
                if not result["stop"]:
                    reason="context capacity reached; relaunch with --context N" if not tokens else "explicit response limit reached; /tokens auto removes it"
                    print(" ["+reason+"]\n",flush=True)
            else:
                if streaming:print(flush=True)
                else:print(result["content"],flush=True)
                generation_record="roots_resident_generation="+json.dumps(telemetry)
                log(generation_record)
                print(generation_record,flush=True)
            return result
        if a.interactive:
            while True:
                line=input(" You > " if quiet else "> ")
                cmd=line.strip()
                if cmd in ("/quit","/exit"):break
                if cmd=="/help":
                    print(" /stats  last generation metrics\n /status  startup allocation and route\n /log    native diagnostic log\n /tokens auto|N  automatic or explicit response budget\n /clear  start a new conversation\n /quit   exit\n Chat mode retains recent complete turns within the model context.",flush=True)
                    continue
                if cmd=="/clear":
                    history.clear();last=None
                    print(" Conversation cleared. Model, expert residency and operation memo remain loaded.",flush=True)
                    continue
                if cmd=="/stats":
                    print(json.dumps(last["telemetry"],indent=2) if last else " No generation yet.",flush=True)
                    continue
                if cmd=="/status":
                    print(json.dumps(decoder.refresh(),indent=2),flush=True)
                    continue
                if cmd=="/log":
                    print(diagnostic.name if diagnostic else " Diagnostics are printed to the console.",flush=True)
                    continue
                if cmd.startswith("/tokens "):
                    try:
                        value=cmd.split(maxsplit=1)[1]
                        new_tokens=0 if value=="auto" else int(value)
                        if not 0<=new_tokens<decoder.capacity:raise ValueError()
                    except ValueError:
                        print(f" Use /tokens auto or /tokens N (1-{decoder.capacity-1}; prompt must also fit context).",flush=True)
                        continue
                    tokens=new_tokens
                    print(f" Response budget: {tokens} tokens." if tokens else " Response budget: automatic (until EOS or context capacity).",flush=True)
                    continue
                if not cmd:continue
                try:
                    last=complete(line)
                except ValueError as exc:
                    print(" Request rejected: "+str(exc),flush=True)
                    if diagnostic:print(" Diagnostics: "+diagnostic.name,flush=True)
        else:
            prompt=a.prompt or PROMPT
            samples=[];runs=[]
            for index in range(a.benchmark or 1):
                if a.benchmark:print(f"\n ROOTS / benchmark {index+1}/{a.benchmark} | generating...\n",flush=True)
                result=complete(prompt)
                m=result["telemetry"];samples.append(m["tokens_per_second"])
                if a.benchmark:
                    route=m.get("execution_route",decoder.status_data.get("model_route","unknown"))
                    lookups=m.get("dense_memo_lookups",m.get("operation_memo_lookups",0))
                    hits=m.get("dense_memo_hits",m.get("operation_memo_hits",0))
                    reused=m.get("prefill_tokens_reused",0)
                    runs.append(dict(execution_route=route,decode_tps=m["tokens_per_second"],
                        prefill_ms=m["prefill_ms"],decode_ms=m["decode_ms"],operation_lookups=lookups,
                        operation_hits=hits,prefill_tokens_reused=reused))
                    print(f" ROOTS / {route} | {m['tokens_per_second']:.2f} tok/s | "
                          f"prefill {m['prefill_ms']:.0f} ms | KV reused {reused} tokens | "
                          f"operation cache {hits}/{lookups} hits",flush=True)
            if a.benchmark:
                import statistics
                print("roots_resident_benchmark="+json.dumps(dict(samples=len(samples),
                    decode_tps_median=statistics.median(samples),decode_tps_min=min(samples),decode_tps_max=max(samples),
                    same_retained_model=True,runs=runs)),flush=True)
        return 0
    except (EOFError,KeyboardInterrupt):
        return 0
    except Exception:
        if diagnostic:print(" Roots diagnostics: "+diagnostic.name,file=sys.stderr,flush=True)
        raise
    finally:
        try:
            if decoder is not None:decoder.close()
        finally:
            if diagnostic:diagnostic.close()

def rct_launch(a,serve=False):
    p=json.loads(a.plan.read_text(encoding="utf-8"))
    c=p["config"];require(c["format"]=="rct","RCT plan required")
    # An explicit local engine override is experimental; package identity,
    # device identity and native per-block verification remain mandatory.
    validate(p,a.verify_source,engine_override=a.host)
    engine=(a.host.resolve(strict=True) if a.host else c["engine"]["path"])
    workers=a.selection is not None
    require(not workers or a.selection in ("gpu@auto+workers","gpu@auto+elastic+workers"),
        "RCT worker selection must be gpu@auto+workers or gpu@auto+elastic+workers")
    require(a.gpu_layers is None,"RCT workers own logical placement; do not specify --gpu-layers")
    flags=profile_args(p)
    compact=(Path(p["package"])/"compact.zero-blocks").exists()
    mp=a.map
    if workers and "--map" not in flags and mp is None and not compact:
        source=Path(c["source"]["path"])
        if source.is_file():mp=preferred_map(source)
        if mp is None and c.get("map"):mp=Path(c["map"]["path"])
    if mp:
        require(not compact,"explicit ordinary map requires uncompacted package; retain the saved packed map")
        flags=array_flags(mp.resolve(strict=True))
        if a.rax=="plan" and "--rax-live" in p["args"]:
            for flag in ("--rax-live","--rax-backend-filter"):
                if flag in p["args"]:
                    k=p["args"].index(flag);flags+=p["args"][k:k+2]
    if workers:
        # Runtime page residency does not depend on striped disk ingress.
        # A mapped GGUF base is a valid backing source for the same pager.
        require("--cuda-streaming" not in flags,"RCT workers need the non-streaming array route")
        flags+=["--workers-auto","1"]
    if a.rax!="plan" or workers:
        family=("all" if workers else "plan") if a.rax=="plan" else a.rax
        for flag in ("--rax-live","--rax-backend-filter"):
            if flag in flags:
                k=flags.index(flag);del flags[k:k+2]
        if family!="off":
            require("--cuda-streaming" not in flags,"RAX requires non-streaming route")
            flags+=["--rax-live","4","--rax-backend-filter",family]
    require(not (serve or a.interactive) or "--cuda-streaming" not in flags,"retained service requires non-streaming route")
    ctx=a.context or c["context"];tokens=a.tokens or c["tokens"]
    require(512<=ctx<=8192 and 1<=tokens<=1024,"RCT context/token bounds")
    cmd=[str(engine),"--package",p["package"],"--speed","--ctx",ctx,"--tokens",tokens,*flags]
    if p.get("bundle_index"):cmd+=["--bundle-index",p["bundle_index"]]
    if not (a.full_audit or a.verify_source or a.benchmark):cmd+=["--verify-base","0","--audit-workers","0"]
    if a.rax=="plan" and "--rax-live" not in flags and c.get("rax","auto")!="off":cmd+=["--rax-live","4","--rax-backend-filter","all"]
    for flag,value in (("--threads",a.threads),("--threads-batch",a.threads_batch)):
        if value is not None:
            require(1<=value<=128,"thread bounds");cmd += [flag,value]
    if serve:cmd+=["--serve-native"]
    elif a.interactive:cmd+=["--interactive"]
    else:cmd+=["--prompt",a.prompt or c["prompt"]]
    cmd+=[{"raw":"--raw","chat":"--chat","formatted":"--formatted"}[a.prompt_mode]]
    if a.benchmark:cmd+=["--speed-test","--speed-repeat",a.benchmark]
    if "--map" in flags:
        print("roots_execution_storage=rootsmap map="+str(flags[flags.index("--map")+1]),file=sys.stderr,flush=True)
    else:print("roots_execution_storage=mapped no_explicit_array=yes",file=sys.stderr,flush=True)
    chosen=next((x for x in p["candidates"] if x["label"]==p["route"]),{})
    env=dict(os.environ,ROOTS_RCT_QUALIFICATION="full" if a.full_audit else chosen.get("qualification","full"))
    normal_runtime_policy(env,a.full_audit or bool(a.benchmark))
    if workers:
        print("roots_rct_worker_route=experimental archive_input=yes policy=shared_rax_owner storage="+("rootsmap" if "--map" in flags else "mapped")+" remote_mesh=no",file=sys.stderr,flush=True)
    return [str(v) for v in cmd],env

def replay(a):
    if a.model is not None:return run_resident(a)
    if a.prompt_mode is None:a.prompt_mode="raw" # preserve compiled-plan replay semantics
    require(not (a.interactive and (a.prompt is not None or a.benchmark)),"interactive conflicts with prompt/benchmark")
    p=json.loads(a.plan.read_text(encoding="utf-8"));c=p["config"]
    if c["format"]=="rct":
        cmd,env=rct_launch(a)
    else:
        require(a.selection is None and a.host is None and a.gpu_layers is None and a.context is None and
            a.threads is None and a.threads_batch is None and a.prompt_mode=="raw" and
            a.rax in ("plan","off") and not a.benchmark and not a.interactive and not a.map,
            "these options require an RCT plan")
        validate(p,a.verify_source)
        tokens=a.tokens or c["tokens"];require(1<=tokens<=1024,"token limit")
        cmd=[sys.executable,ROOT/"scripts/roots-optimize.py","run-profile","--profile",p["profile"],"--prompt",a.prompt or c["prompt"],"--tokens",tokens]
        env=dict(os.environ)
    return subprocess.run([str(v) for v in cmd],check=False,env=env).returncode


def array_flags(mp):
    # Existing authenticated RootsMap ingress, with no new model copy.
    return ["--startup-route","rootsmap","--map",str(mp),"--startup-direct","1",
        "--startup-overlap-slots","4","--overlap-native","1",
        "--prefix-route","2","--verify-workers","6","--audit-workers","8","--native-batch","16",
        "--audit-split","0","--shared-batch-workspace","1","--map-io-chunk-kib","32768",
        "--map-read-mib","192","--lookahead-mib","768","--map-queue-depth","8"]

def packed_flags(packed):
    return array_flags(packed)+["--compact-zero-blocks","1","--packed-map","1"]

def array_trial(engine,package,mp,entry,prompt,context,tokens,qualification,reference):
    row=rct_trial(engine,package,array_flags(mp),entry,"array",prompt,context,tokens,qualification)
    require(row["token_sha256"]==reference["token_sha256"],"array RCT route token mismatch")
    row["storage"]=opt.map_identity(mp)
    return dict(row,package=str(package),tokens=tokens)

def storage_candidates(rows,policy):
    array=[x for x in rows if "--map" in x["args"] and "--startup-route" in x["args"] and
        x["args"][x["args"].index("--startup-route")+1]=="rootsmap"]
    if policy=="array":require(array,"no qualified RootsMap route; see array.log")
    if policy=="mapped":
        mapped=[x for x in rows if x not in array]
        require(mapped,"no qualified mapped route")
        return mapped
    if array:return array
    print("roots_storage_fallback=yes reason=no_qualified_array_route",file=sys.stderr,flush=True)
    return rows

def qualify_stream(a):
    select_gpu(a.device)
    engine=a.engine.resolve(strict=True);package=a.package.resolve(strict=True);mp=a.map.resolve(strict=True)
    require((package/"compact.zero-blocks").is_file(),"stream qualification requires a compact RCT package")
    root=Path(tempfile.mkdtemp(prefix="roots-cuda-stream-",dir=a.out))
    rows=[];reference=None
    for i,stream in enumerate((False,True,True,False)):
        label=f"{i+1}-"+("streaming" if stream else "baseline")
        row=rct_trial(engine,package,packed_flags(mp)+(["--cuda-streaming","1"] if stream else []),
            root,label,a.prompt,a.context,a.tokens)
        if reference is None:reference=row["token_sha256"]
        require(reference==row["token_sha256"],"CUDA streaming token parity failed")
        rows.append(row);atomic_json(root/"summary.json",{"qualified":False,"rows":rows})
        print(json.dumps(row),flush=True)
    atomic_json(root/"summary.json",{"qualified":True,"token_parity":True,"rows":rows})
    print("Report:",root/"summary.json")
    return 0

def self_test():
    rows=candidates({"blk.0.ffn_up.weight":([256,512],8,0),"blk.0.attn_q.weight":([256,512],8,0),
        "blk.1.ffn_down.weight":([256,512],12,0)},1024,1024+512*272,20)
    assert len(rows)==2 and rows[0][-1]=="blk.0.ffn_up.weight"
    assert len(candidates({"blk.0.attn_q.weight":([256,512],14,0)},1024,1024+512*210,20,0,"projections"))==1
    assert layers_for({"blk.0.x":None,"blk.1.x":None},1024,2*1024**3)==256
    baseline=dict(startup_ms=100,ttft_ms=10,decode_tps=10,tokens=20)
    candidate=dict(baseline,startup_ms=70)
    assert select_route([baseline,candidate],"startup")==candidate
    assert select_route([baseline,candidate],"decode")==baseline
    assert select_route([baseline,dict(candidate,benchmark_only=True)],"startup")==baseline
    mapped=dict(baseline,args=[]);array=dict(candidate,args=array_flags("fixture.rootsmap"))
    assert storage_candidates([mapped,array],"auto")==[array]
    assert storage_candidates([mapped,array],"mapped")==[mapped]
    # Regression: the new service and CLI must retain the archive package
    # even when the explicitly requested worker mode changes placement.
    from unittest.mock import patch
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp);mp=folder/"tuned.rootsmap";mp.touch()
        package=folder/"archive";package.mkdir()
        plan=folder/"model.plan.json"
        plan.write_text(json.dumps(dict(config=dict(format="rct",engine=dict(path="roots-rct.exe"),
            context=512,tokens=16,prompt=PROMPT,source=dict(path=str(folder/"missing.gguf"))),package=str(package),args=[],route="mapped",
            candidates=[dict(label="mapped",qualification="quick")])),encoding="utf-8")
        req=argparse.Namespace(plan=plan,host=None,selection="gpu@auto+elastic+workers",
            map=mp,rax="all",verify_source=False,full_audit=False,gpu_layers=None,context=None,tokens=16,
            threads=20,threads_batch=24,interactive=False,benchmark=None,prompt_mode="raw",prompt=None)
        with patch(__name__+".validate"):
            cli,_=rct_launch(req);service,_=rct_launch(req,serve=True)
        for cmd in (cli,service):
            assert cmd[cmd.index("--package")+1]==str(package)
            assert cmd[cmd.index("--workers-auto")+1]=="1"
            assert cmd[cmd.index("--map")+1]==str(mp.resolve())
            assert cmd[cmd.index("--rax-live")+1]=="4"
            assert "--gguf" not in cmd
        assert "--prompt" in cli and "--serve-native" in service and "--prompt" not in service
        assert "--raw" in cli and "--chat" not in cli
        with patch(__name__+".validate"):
            for mode,flag in (("chat","--chat"),("formatted","--formatted")):
                req.prompt_mode=mode
                explicit,_=rct_launch(req)
                assert flag in explicit and "--raw" not in explicit
        req.prompt_mode="raw"
        req.map=None
        with patch(__name__+".validate"):
            mapped_cli,_=rct_launch(req)
        assert "--map" not in mapped_cli and mapped_cli[mapped_cli.index("--workers-auto")+1]=="1"
    # Automatic storage discovery is advisory; explicit maps remain strict.
    with tempfile.TemporaryDirectory() as tmp:
        model=Path(tmp)/"fixture.gguf";model.touch()
        tuned=Path(str(model)+".tuned.rootsmap");tuned.touch()
        adjacent=model.with_suffix(".rootsmap");adjacent.touch()
        with patch.object(opt,"matching_map",side_effect=lambda m,p:p==adjacent.resolve()):
            assert preferred_map(model)==adjacent.resolve()
        with patch.object(opt,"matching_map",return_value=False):
            assert preferred_map(model) is None
            try:preferred_map(model,tuned)
            except ValueError:pass
            else:raise AssertionError("explicit incompatible map was accepted")
        with patch(__name__+".preferred_map",side_effect=AssertionError("unexpected map scan")):
            assert compile_storage_map(model,None,"auto",True) is None
            assert compile_storage_map(model,None,"mapped",False) is None
    # Real small map fixtures, independent of the GPU and native writer.
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp);model=folder/"fixture.gguf";model.write_bytes(b"abcdefgh")
        lane=folder/"array"/"old-generation";lane.mkdir(parents=True)
        shard=lane/"weights.bin";shard.write_bytes(b"abcdefgh")
        manifest=Path(str(model)+".tuned.rootsmap")
        def write_fixture(path,member,size=8):
            path.write_text(f"ROOTS_STRIPE_1 {size} 8 1 1\n"+json.dumps(str(member))+f"\n0 0 {size} 0\n",encoding="utf-8")
        write_fixture(manifest,shard)
        assert opt.map_problem(model,manifest) is None
        assert old_map_channels(manifest)==[(folder/"array",10000)]
        assert choose_storage_map(model,None,"fail",None)==manifest
        shard.write_bytes(b"bad")
        assert "shard length mismatch" in opt.map_problem(model,manifest)
        shard.write_bytes(b"ABCDEFGH")
        assert "content mismatch" in opt.map_problem(model,manifest)
        shard.unlink()
        assert "missing" in opt.map_problem(model,manifest)
        shard.write_bytes(b"ABCDEFGH")
        before=manifest.read_bytes()
        replacement=folder/"array"/"new-generation"/"weights.bin"
        replacement.parent.mkdir()
        def fake_prepare(engine,source,target,channels):
            replacement.write_bytes(source.read_bytes());write_fixture(target,replacement);return target
        with patch.object(opt,"plan_cache_channels",side_effect=lambda size,channels:channels),patch.object(opt,"prepare_map",side_effect=fake_prepare):
            assert repair_rootsmap(model,manifest,None)==manifest
        assert opt.map_problem(model,manifest) is None
        assert shard.read_bytes()==b"ABCDEFGH"
        assert next(folder.glob("*.backup-*")).read_bytes()==before
    # Reject stale native encoders before doing any model compilation work.
    with patch.object(subprocess,"run",return_value=subprocess.CompletedProcess([],0,"rct_encoder_capabilities=yes tile_verify=none,full,gpu\n","")):
        check_encoder_capabilities(Path("rct-whole-probe"),"none")
    with patch.object(subprocess,"run",return_value=subprocess.CompletedProcess([],1,"","unknown mode")):
        try:check_encoder_capabilities(Path("rct-whole-probe"),"none")
        except ValueError as ex:assert "rct-whole-probe --parallel" in str(ex)
        else:raise AssertionError("stale encoder was accepted")
    # Exercise the actual CLI parser without opening a model or requiring CUDA.
    with patch(__name__+".main_prepare",side_effect=lambda args:args):
        resident=main(["compile","fixture.gguf"])
        assert resident.resident_compile and resident.format=="rct"
        assert (resident.matrices,resident.coverage,resident.encoder,resident.qualification,resident.goal)==(2048,"projections","cuda","none","decode")
        assert resident.tile_verify=="none"
        assert main(["compile","fixture.gguf","--qualification","full"]).tile_verify=="gpu"
        assert main(["compile","fixture.gguf","--resume","attempt"]).reuse_encoded==Path("attempt")
        recover=main(["compile","fixture.gguf","--resume","latest","--quality-search","--qualification","quick"])
        assert recover.reuse_encoded==Path("latest") and recover.quality_search
        wider=main(["compile","fixture.gguf","--dictionary-bits","8","--qualification","quick","--min-relative-tps","1","--min-savings-pct","10"])
        assert wider.dictionary_bits==8 and wider.min_relative_tps==1 and wider.min_savings_pct==10
        assert (resident.resident_mib,resident.adaptive_error,resident.min_cold_tps,resident.context,resident.tokens,resident.workers)==(9216,.05,25,2048,128,2)
        explicit=main(["compile","--model","fixture.gguf","--resident-compile","--context","4096","--tokens","256","--resident-mib","8192"])
        assert explicit.resident_compile and (explicit.context,explicit.tokens,explicit.resident_mib)==(4096,256,8192)
        legacy=main(["compile","fixture.gguf","--legacy-compile","--matrices","4","--layers","12"])
        assert not legacy.resident_compile and (legacy.format,legacy.matrices,legacy.layers)==("rct",4,12)
        assert (legacy.coverage,legacy.encoder,legacy.qualification,legacy.goal,legacy.context,legacy.tokens)==("ffn","cpu","quick","total",1024,32)
        for action in ("prepare","optimize"):
            previous=main([action,"fixture.gguf"])
            assert not previous.resident_compile and previous.format=="auto"
            assert main([action,"fixture.gguf","--resident-compile"]).resident_compile
    # Calibration screening reports why candidates failed and never
    # silently treats an unmeasured archive as a quality-search candidate.
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        rows=[(i,128,256,14,i*4096,100,1,f"blk.{i}.ffn_up.weight") for i in range(4)]
        records=[(0,50,"a"),(1,50,"b"),(2,50,"c"),(3,101,"d")]
        for i,error,measured in ((0,.02,1),(1,.12,1),(2,.01,0),(3,.01,1)):
            (folder/f"encode-{i}.log").write_text(f"rct_whole_matrix_encoded=yes tiles=1 measured_tiles={measured} calibration_max={error} calibration_proxy={error}\n",encoding="utf-8")
        accepted,ranked=calibration_inventory(folder,rows,records,.05)
        assert [r[0][0] for r in accepted]==[0]
        assert [r[0][0] for r in ranked]==[0,1]
        report=json.loads((folder/"calibration-report.json").read_text(encoding="utf-8"))
        assert [x["reason"] for x in report["matrices"]]==["accepted","error_budget","unmeasured","no_saving"]
        plans=representation_portfolio(folder,accepted,ranked,75)
        assert plans and all(sum(row[5]-rec[1] for row,rec in pairs)>=75 for _,pairs in plans)
        assert all({row[0] for row,_ in pairs}=={0,1} for _,pairs in plans)
        assert not representation_portfolio(folder,accepted,ranked,101)
        assert representation_portfolio(folder,accepted,ranked,50)[0][0]=="strict"
    # Compression is measured before choosing a GPU suffix.
    unit=1024*MIB
    fixture=(4*unit,0,{"blk.0.ffn_up.weight":([256,512],8,0),
        "blk.1.ffn_up.weight":([256,512],8,2*unit)}, {})
    selected=[(0,512,256,8,0,2*unit,1,"blk.0.ffn_up.weight"),
        (1,512,256,8,2*unit,2*unit,1,"blk.1.ffn_up.weight")]
    assert fit_encoded_placement(fixture,selected,[(0,unit//2,"a"),(1,unit//2,"b")],2*unit)==(256,0)
    assert fit_encoded_placement(fixture,selected,[(0,unit,"a"),(1,unit,"b")],2*unit)==(2,1)
    with tempfile.TemporaryDirectory() as tmp:
        cache=Path(tmp);entry=cache/"entry";entry.mkdir()
        package=entry/"package";package.mkdir();(package/"package.rct").touch()
        plan=entry/"model.plan.json"
        atomic_json(plan,dict(config=dict(format="rct",source=dict(path="fixture.gguf")),package=str(package)))
        register_plan(cache,"devstral",plan)
        assert resolve_model_plan(cache,"devstral")==plan
        assert resolve_model_plan(cache,"fixture")==plan
        assert resolve_model_plan(cache,None)==plan
        image=entry/"matrix.rwm";log=entry/"encode.log"
        image.write_bytes(b"weights");log.write_text("complete",encoding="utf-8")
        identity={"test":1};checkpoint=encoded_checkpoint(cache,"fixture")
        save_encoded(checkpoint,image,log,identity,sha(image))
        assert restore_encoded(checkpoint,entry/"restored.rwm",entry/"restored.log",identity)
        assert (entry/"restored.rwm").read_bytes()==b"weights"
        assert not restore_encoded(checkpoint,entry/"restored.rwm",entry/"restored.log",{"test":2})
        (checkpoint/"matrix.rwm").write_bytes(b"corrupt")
        assert not restore_encoded(checkpoint,entry/"restored.rwm",entry/"restored.log",identity)
    # The published directory contains only a single stored model. Unused
    # archives, compiler logs and local absolute package paths stay outside.
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);cache=root/"models";package=root/"package";package.mkdir()
        (package/"weights").mkdir()
        (package/"base.gguf").write_bytes(b"base")
        (package/"selection.txt").write_text("RWC1 1\n0 1 256 14 0 210 1 blk.0.ffn_up.weight\n",encoding="ascii")
        (package/"weights/0.rwm").write_bytes(b"compiled"+b"\0"*32)
        (package/"weights/1.rwm").write_bytes(b"unused")
        (package/"calibration.log").write_text("not published",encoding="utf-8")
        (package/"package.rct").write_text("RPK2 fused-direct 4 "+sha(package/"base.gguf")+" "+str((package/"selection.txt").stat().st_size)+" "+sha(package/"selection.txt")+" 1\n0 40 "+sha(package/"weights/0.rwm")+"\n",encoding="ascii")
        route=dict(label="mapped",args=["--startup-route","mapped"],package=str(package),qualification="full")
        plan=dict(config=dict(format="rct",source=dict(path="fixture.gguf",sha256=sha(package/"base.gguf"))),
            package=str(package),package_sha256=sha(package/"package.rct"),route="mapped",
            args=route["args"],candidates=[route],quality=dict(selected_matrices=1))
        with patch.dict(os.environ,ROOTS_MODEL_WORK=str(root/"work")):
            bundle=publish_bundle(cache,"fixture",plan)
            assert list(cache.iterdir())==[bundle] and bundle.name=="fixture.rct"
            assert publish_bundle(cache,"fixture",plan)==bundle
            with zipfile.ZipFile(bundle) as z:
                assert set(z.namelist())=={"model.plan.json","package/base.gguf","package/selection.txt",
                    "package/package.rct","package/weights/0.rwm"}
                assert all(i.compress_type==zipfile.ZIP_STORED for i in z.infolist())
            direct=resolve_model_plan(cache,"fixture",native_offsets=True)
            direct_data=json.loads(direct.read_text(encoding="utf-8"))
            index=json.loads(Path(direct_data["bundle_index"]).read_text(encoding="utf-8"))
            quality_weights=root/"quality-fixture";quality_weights.mkdir()
            assert extract_quality_matrices(bundle,Path(direct_data["package"]),quality_weights)==1
            assert (quality_weights/"0.rwm").read_bytes()==b"compiled"+b"\0"*32
            assert len(index["matrices"])==1
            with bundle.open("rb") as raw:
                raw.seek(index["matrices"][0]["offset"])
                assert raw.read(index["matrices"][0]["bytes"])==b"compiled"+b"\0"*32
            local=resolve_model_plan(cache,"fixture")
            assert json.loads(local.read_text(encoding="utf-8"))["package"]==str(package.resolve())
            assert not any((root/"work/runtime").iterdir())
            shutil.rmtree(package)
            restored=resolve_model_plan(cache,"fixture")
            native=json.loads(restored.read_text(encoding="utf-8"))
            assert native["candidates"][0]["package"]==native["package"]
            assert (Path(native["package"])/"weights/0.rwm").read_bytes()==b"compiled"+b"\0"*32
            direct=resolve_model_plan(cache,"fixture",native_offsets=True)
            direct_data=json.loads(direct.read_text(encoding="utf-8"))
            assert not (Path(direct_data["package"])/"weights").exists()
            assert resolve_model_plan(cache,"fixture")==restored
    print("roots_model_plan_self_test=yes")
    return 0

def main(argv=None):
    if (sys.argv[1:] if argv is None else argv)[:1]==["cognition"]:
        import runpy
        args=sys.argv[1:] if argv is None else argv
        try:return runpy.run_path(str(Path(__file__).resolve().with_name("roots-cognition.py")))["main"](args[1:])
        except RuntimeError as e:
            print("roots-cognition: "+str(e),file=sys.stderr);return 1
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="action",required=True)
    sub.add_parser("self-test")
    cache=sub.add_parser("model-cache",help="Get or configure the persistent local model cache directory")
    cache.add_argument("directory",nargs="?",type=Path)
    models=sub.add_parser("models",help="List published local RCT models")
    models.add_argument("--cache",type=Path,default=model_cache())
    models.add_argument("--json",action="store_true")
    pack=sub.add_parser("pack",help="Publish an existing RCT plan as a single model file without encoding")
    pack.add_argument("model",nargs="?")
    pack.add_argument("--plan",type=Path)
    pack.add_argument("--name")
    pack.add_argument("--cache",type=Path,default=model_cache())
    check=sub.add_parser("check",help="Compare a published RCT model with its original weights without recompiling")
    check.add_argument("model");check.add_argument("--cache",type=Path,default=model_cache());check.add_argument("--host",type=Path)
    check.add_argument("--full",action="store_true",help="Use the larger held-out decoder suite")
    serve=sub.add_parser("serve",help="Serve a raw GGUF or named compiled model without recompilation")
    serve.add_argument("model",nargs="?",help="Compiled model name or raw GGUF (legacy positional syntax)")
    serve.add_argument("--model",dest="raw_model",type=Path,help="Raw GGUF; same native RAX owner and defaults as run")
    serve.add_argument("--plan",type=Path)
    serve.add_argument("--cache",type=Path,default=model_cache())
    serve.add_argument("--host",type=Path)
    serve.add_argument("--map",type=Path)
    serve.add_argument("--map-policy",choices=("ask","repair","mapped","fail"),default="ask",help="Repair incompatible RootsMap interactively or explicitly; mapped disables array discovery")
    serve.add_argument("--raw",action="store_true",help="Explicitly serve a raw GGUF through RAX")
    serve.add_argument("--port",type=int,default=18083)
    serve.add_argument("--context",type=int)
    serve.add_argument("--elastic-kv",action="store_true",help="RAX-owned GPU KV pages; default context 8192")
    serve.add_argument("--operation-memo-mib",type=int)
    serve.add_argument("--partial-memo-mib",type=int)
    serve.add_argument("--attention",choices=("stock","recursive","mesh"),help="Native attention policy; mesh requires a mesh-enabled build")
    serve.add_argument("--tokens",help="Default request prediction budget: N, auto or -1; requests may override")
    serve.add_argument("--prompt-mode",choices=("raw","chat","formatted"),help="Default text prompt mode (run-style --model defaults to chat)")
    serve.add_argument("--verbose","-v",action="store_true",help="Show native runtime counters without logging prompt or response content")
    serve.add_argument("--threads",type=int)
    serve.add_argument("--threads-batch",type=int)
    serve.add_argument("--gpu-layers",type=int)
    serve.add_argument("--selection")
    serve.add_argument("--rax",choices=("plan","all","q6","off"),default="plan")
    serve.add_argument("--auth",choices=("none","key","auto"),default="none")
    serve.add_argument("--full-audit",action="store_true",help="Run optional startup numerical checks and memo qualification")
    q=sub.add_parser("prepare",aliases=["compile","optimize"],
        help="Compile defaults to resident adaptive RCT; prepare/optimize retain existing behavior",
        description="compile uses model-wide adaptive resident RCT by default; use --legacy-compile for the previous compiler.")
    q.add_argument("model_pos",nargs="?",type=Path,help="Source GGUF (or use --model)")
    q.add_argument("--model",type=Path);q.add_argument("--cache",type=Path,default=model_cache())
    q.add_argument("--name",help="Register the successfully compiled model under this local name")
    q.add_argument("--engine",type=Path);q.add_argument("--probe",type=Path);q.add_argument("--map",type=Path)
    q.add_argument("--device",help="Physical GPU UUID; default greatest available VRAM")
    q.add_argument("--cache-channel",action="append",nargs=2,metavar=("PATH","WEIGHT"))
    q.add_argument("--format",choices=("auto","gguf","rct"))
    q.add_argument("--goal",choices=("startup","decode","total"))
    q.add_argument("--context",type=int,help="Context capacity (resident default 2048, legacy default 1024)")
    q.add_argument("--tokens",type=int,help="Qualification tokens (resident default 128, legacy default 32)")
    q.add_argument("--prompt",default=PROMPT);q.add_argument("--layers",type=int,help="GPU layers including output; default automatic")
    q.add_argument("--matrices",type=lambda v:2048 if v=="all" else int(v))
    mode=q.add_mutually_exclusive_group()
    mode.add_argument("--resident-compile",dest="resident_compile",action="store_true",help="Use model-wide adaptive RCT with resident size, quality and cold worker qualification (default for compile)")
    mode.add_argument("--legacy-compile",dest="resident_compile",action="store_false",help="Use the previous limited-matrix compiler instead of resident RCT")
    q.set_defaults(resident_compile=None)
    q.add_argument("--resident-mib",type=int,default=9216)
    q.add_argument("--min-relative-tps",type=float,default=0,help="Minimum candidate/stock decoder throughput in quality probe (without RAX); 0 disables")
    q.add_argument("--min-savings-pct",type=float,default=0,help="Minimum logical source-byte savings before publishing")
    q.add_argument("--dictionary-bits",type=int,choices=(5,6,8),default=5,help="Maximum base dictionary width; retry inaccurate tiles at higher precision")
    q.add_argument("--adaptive-error",type=float,default=.05,help="Maximum measured held-out relative projection error per tile; matrices that miss it remain stock (resident compiler)")
    q.add_argument("--min-cold-tps",type=int,default=25)
    q.add_argument("--coverage",choices=("ffn","projections"))
    q.add_argument("--encoder",choices=("cpu","cuda"),help="CUDA accelerates dictionary assignment, scale fitting and candidate scoring")
    q.add_argument("--tile-verify",choices=("none","full","gpu"),help="Optional per-tile execution audit; none skips duplicate arithmetic")
    q.add_argument("--rax",choices=("off","auto","all","q6"),default="auto",help="Benchmark audited RAX backend against stock; choose measured winner")
    q.add_argument("--storage",choices=("auto","array","mapped"),default="auto",help="Prefer qualified existing RootsMap, require array, or use mapped storage")
    q.add_argument("--cpu-share",type=int,default=10,help="Percentage of independent assignment blocks assigned concurrently to CPU in CUDA mode (0..50)")
    q.add_argument("--workers",type=int,default=2)
    q.add_argument("--encode-threads",type=int,help="CPU threads per matrix worker; auto divides CPU threads among workers")
    q.add_argument("--refine-passes",type=int,choices=(0,1,2),help="Optional row feedback sweeps; resident default 0, legacy default 2; decoder quality gate remains mandatory")
    q.add_argument("--qualification",choices=("none","quick","full"),help="Resident: none=compile only, quick=decoder quality only, full=quality and route benchmarking")
    q.add_argument("--keep-work",action="store_true",help="Retain successful compilation calibration and diagnostic logs")
    q.add_argument("--reuse-encoded","--resume",type=Path,help="Recover completed matrices from an attempt path or latest matching attempt")
    q.add_argument("--quality-search",action="store_true",help="If no matrix meets the local error budget, test a small ranked subset; require full original-decoder quality before publishing")
    q.add_argument("--min-agreement",type=float,default=.90);q.add_argument("--max-kl",type=float,default=.10)
    q.add_argument("--max-nll",type=float,default=.15)
    b=sub.add_parser("requalify",help="Benchmark an existing RCT package without reencoding")
    b.add_argument("--plan",type=Path,required=True);b.add_argument("--engine",type=Path);b.add_argument("--map",type=Path)
    b.add_argument("--layers",type=int);b.add_argument("--goal",choices=("startup","decode","total"))
    b.add_argument("--rax",choices=("off","auto","all","q6"),default="auto")
    b.add_argument("--qualification",choices=("quick","full"),default="quick")
    b.add_argument("--storage",choices=("auto","array","mapped"),default="auto")
    r=sub.add_parser("run")
    model_input=r.add_mutually_exclusive_group(required=True)
    model_input.add_argument("--name",help="Registered compiled model name")
    r.add_argument("--cache",type=Path,default=model_cache())
    model_input.add_argument("--plan",type=Path,help="Qualified RCT/GGUF plan")
    model_input.add_argument("--model",type=Path,help="Raw GGUF through the same resident RAX host as the server")
    r.add_argument("--prompt");r.add_argument("--tokens",type=int)
    r.add_argument("--selection",help="Use gpu@auto+elastic+workers with an RCT plan (experimental dense pager) or raw resident host")
    r.add_argument("--host",type=Path,help="Explicit local native engine override for RCT tests, or resident RAX host executable")
    r.add_argument("--gpu-layers",type=int);r.add_argument("--context",type=int)
    r.add_argument("--threads",type=int);r.add_argument("--threads-batch",type=int)
    r.add_argument("--prompt-mode",choices=("raw","chat","formatted"),default=None,help="Resident GGUF defaults to embedded chat formatting; compiled plans default to raw; explicitly select raw or formatted to override")
    r.add_argument("--verify-source",action="store_true",help="Rehash original GGUF; native package verification is always enabled")
    r.add_argument("--full-audit",action="store_true",help="Override a quick-qualified RCT route with exhaustive numerical startup audit")
    r.add_argument("--rax",choices=("plan","off","all","q6"),default="plan",help="Use saved route or explicitly request audited RAX backend")
    r.add_argument("--benchmark",type=int,choices=range(1,21),metavar="1..20",help="Retained model benchmark repetitions")
    r.add_argument("--interactive",action="store_true",help="Keep the native model loaded in a clean console for independent prompts")
    r.add_argument("--verbose","-v",action="store_true",help="Show full native diagnostics in interactive resident mode")
    r.add_argument("--attention",choices=("stock","recursive","mesh"),help="Native attention policy")
    r.add_argument("--elastic-kv",action="store_true",help="Experimental RAX-owned GPU KV pages; grow on demand to --context (default 8192)")
    r.add_argument("--operation-memo-mib",type=int,help="Raw paged RAX exact memo RAM budget in MiB (default 256; 0 disables; no context-based expansion)")
    r.add_argument("--partial-memo-mib",type=int,help="Experimental hierarchical exact partial-dot VRAM budget; admit only bitwise-exact faster routed projections (default off)")
    r.add_argument("--map",type=Path,help="Use an existing ordinary RootsMap through authenticated direct ingress without rebuilding shards")
    t=sub.add_parser("qualify-stream")
    for name in ("engine","package","map"):t.add_argument("--"+name,type=Path,required=True)
    t.add_argument("--device");t.add_argument("--out",type=Path)
    t.add_argument("--prompt",default=PROMPT);t.add_argument("--context",type=int,default=1024);t.add_argument("--tokens",type=int,default=96)
    m=sub.add_parser("treemap",aliases=["rootsmap"],help="Reuse or create an independent weighted model storage array")
    m.add_argument("model",type=Path);m.add_argument("--map",type=Path)
    m.add_argument("--output",type=Path);m.add_argument("--engine",type=Path)
    map_action=m.add_mutually_exclusive_group()
    map_action.add_argument("--repair",action="store_true",help="Rebuild an incompatible map, preserving previous shards")
    map_action.add_argument("--check",action="store_true",help="Explain map geometry/content mismatch without changing files")
    m.add_argument("--cache-channel",action="append",nargs=2,metavar=("PATH","WEIGHT"))
    a=p.parse_args(argv)
    if a.action=="self-test":return self_test()
    if a.action=="model-cache":return cache_setting(a)
    if a.action=="models":return list_models(a)
    if a.action=="pack":return pack_model(a)
    if a.action=="check":return check_model(a)
    if a.action=="serve":return service(a)
    if a.action=="run":
        if a.name:
            a.plan=resolve_model_plan(a.cache,a.name,native_offsets=True)
            # A named plan remains usable after a runtime upgrade. Native
            # manifest and backend admission checks still run; no reencoding.
            if a.host is None:a.host=native_executable("roots-rct")
        if a.plan and a.plan.suffix.casefold()==".rct":
            a.plan=direct_bundle_plan(a.plan,a.cache)
            if a.host is None:a.host=native_executable("roots-rct")
        return replay(a)
    if a.action=="requalify":
        if a.plan.suffix.casefold()==".rct":a.plan=materialize_bundle(a.plan,model_cache())
        return requalify(a)
    if a.action=="qualify-stream":return qualify_stream(a)
    if a.action in ("treemap","rootsmap"):return treemap(a)
    require(bool(a.model)!=bool(a.model_pos),"specify exactly one GGUF path")
    a.model=a.model or a.model_pos
    if a.name:alias_file(a.cache,a.name)
    # Both roots.exe and roots.cmd delegate to this planner. Resolve the
    # default here so direct Python calls and native launchers agree.
    if a.resident_compile is None:a.resident_compile=a.action=="compile"
    if a.context is None:a.context=2048 if a.resident_compile else 1024
    if a.tokens is None:a.tokens=128 if a.resident_compile else 32
    if a.resident_compile:
        require(a.format in (None,"rct"),"resident compilation requires RCT format")
        a.format="rct"
        require(a.qualification in (None,"none","quick","full"),"resident qualification policy")
        require(a.layers is None,"resident compiler chooses reference and candidate placement separately")
        require(256<=a.resident_mib<=65536 and 0.01<=a.adaptive_error<=1 and 1<=a.min_cold_tps<=1000,"resident compilation policy")
    a.goal=a.goal or ("decode" if a.resident_compile else "total")
    a.matrices=a.matrices or (2048 if a.resident_compile else 20)
    a.coverage=a.coverage or ("projections" if a.resident_compile else "ffn")
    a.encoder=a.encoder or ("cuda" if a.resident_compile else "cpu")
    a.qualification=a.qualification or ("none" if a.resident_compile else "quick")
    a.tile_verify=a.tile_verify or ("none" if a.qualification=="none" or (a.resident_compile and a.qualification=="quick") else "gpu" if a.encoder=="cuda" else "full")
    require(0<=a.cpu_share<=50,"CPU share must be 0..50")
    if a.encode_threads is None:a.encode_threads=min(32,max(1,(os.cpu_count() or 1)//max(1,a.workers)))
    require(1<=a.encode_threads<=128,"encoder CPU thread bounds")
    if a.refine_passes is None:a.refine_passes=0 if a.resident_compile else 2
    if a.action=="compile":
        require(a.format in (None,"rct"),"compile requires RCT format")
        a.format="rct"
    else:a.format=a.format or "auto"
    require(512<=a.context<=8192 and 16<=a.tokens<=1024 and 1<=a.matrices<=2048 and 1<=a.workers<=6
        and (a.layers is None or 1<=a.layers<=256) and .72<=a.min_agreement<=1 and 0<=a.max_kl<=.40
        and 0<=a.max_nll<=.55,"invalid model preparation policy")
    require(a.format!="rct" or a.layers is None or a.layers>=2,"RCT needs at least one repeating CUDA layer")
    require(not a.reuse_encoded or a.format=="rct","archive reuse requires RCT conversion")
    require(not a.quality_search or (a.resident_compile and a.qualification=="quick"),"quality search requires resident --qualification quick")
    require(a.dictionary_bits==5 or (a.resident_compile and a.qualification in ("quick","full")),"wider dictionaries require resident compilation with decoder qualification")
    require(math.isfinite(a.min_relative_tps) and 0<=a.min_relative_tps<=10 and math.isfinite(a.min_savings_pct) and 0<=a.min_savings_pct<100,"representation cost policy")
    require(not a.min_relative_tps or a.qualification in ("quick","full"),"minimum relative throughput requires decoder qualification")
    require(a.qualification!="none" or a.format=="rct","compile-only policy requires RCT")
    return main_prepare(a)

if __name__=="__main__":
    try:sys.exit(main())
    except (ValueError,OSError,KeyError,zipfile.BadZipFile,subprocess.SubprocessError) as e:
        progress("failure",str(e))
        print("roots-model: "+str(e),file=sys.stderr);sys.exit(1)
