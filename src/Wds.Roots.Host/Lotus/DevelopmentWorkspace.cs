// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Security.Cryptography;
using System.Text;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

// A private, owner-selected source snapshot and writable overlay. Do not run
// generated code here. No model receives the original absolute path.
internal sealed class DevelopmentWorkspace
{
    internal const int FileLimit=256*1024, MaxFiles=2048, MaxTotal=64*1024*1024;
    static readonly UTF8Encoding Utf8=new(false,true);
    static readonly StringComparer Paths=OperatingSystem.IsWindows()?StringComparer.OrdinalIgnoreCase:StringComparer.Ordinal;
    static readonly StringComparison PathComparison=OperatingSystem.IsWindows()?StringComparison.OrdinalIgnoreCase:StringComparison.Ordinal;
    static readonly HashSet<string> Excluded=new(StringComparer.OrdinalIgnoreCase){
        ".git",".svn",".hg",".vs",".idea",".ssh",".aws",".azure",".gnupg",
        "node_modules","bin","obj","build","dist","target",".gradle",".cache",
        "vendor","packages","secrets","credentials","__pycache__"
    };
    static readonly HashSet<string> Extensions=new(StringComparer.OrdinalIgnoreCase){
        ".cs",".csproj",".sln",".slnx",".props",".targets",".cpp",".cc",".c",".h",".hpp",
        ".java",".kt",".kts",".gradle",".py",".rs",".go",".js",".jsx",".ts",".tsx",
        ".json",".xml",".xaml",".html",".css",".scss",".sql",".md",".txt",".yaml",".yml",
        ".toml",".ini",".cmake",".proto",".sh",".ps1",".cmd",".bat",".swift",".vue",".razor"
    };
    static readonly HashSet<string> Special=new(StringComparer.OrdinalIgnoreCase){"CMakeLists.txt","Makefile","Dockerfile","README","LICENSE"};
    readonly string source,original,staged;
    readonly string[] scope;
    readonly Dictionary<string,DevelopmentFile> initial=new(Paths),current=new(Paths);
    readonly object gate=new();
    long bytes;
    internal int Skipped {get;private set;}
    internal string StagedPath=>staged;

    internal DevelopmentWorkspace(string source,string runDirectory,string[] scope,CancellationToken ct)
    {
        source=Path.TrimEndingDirectorySeparator(Path.GetFullPath(source));
        if(Paths.Equals(source,Path.GetPathRoot(source))||!Directory.Exists(source))
            throw new ArgumentException("Select a project directory, not a drive root.");
        RejectLinkedAncestors(source);
        this.source=source;
        original=Path.GetFullPath(Path.Combine(runDirectory,"original"));
        staged=Path.GetFullPath(Path.Combine(runDirectory,"workspace"));
        if(Within(source,staged)||Within(staged,source))throw new ArgumentException("Workspace cannot contain its own staging directory.");
        if(Directory.Exists(original)||Directory.Exists(staged))throw new IOException("Development run already exists.");
        this.scope=scope.Select(s=>s=="."?".":Relative(s)).Distinct(Paths).ToArray();
        PoeticProvider.EnsurePrivate(original);PoeticProvider.EnsurePrivate(staged);
        int visited=0;
        void Copy(string path,int depth)
        {
            ct.ThrowIfCancellationRequested();
            if(++visited>30000||depth>32)throw new IOException("Workspace scan limit; choose a narrower scope.");
            if(Path.GetFullPath(path)==source){}else if(!Within(source,path))throw new IOException("Workspace path escaped.");
            var attr=File.GetAttributes(path);
            if((attr&FileAttributes.ReparsePoint)!=0){Skipped++;return;}
            string rel=Path.GetRelativePath(source,path).Replace('\\','/');
            if(rel!="."&&!SafeRelative(rel)){Skipped++;return;}
            if((attr&FileAttributes.Directory)!=0){
                foreach(var child in Directory.EnumerateFileSystemEntries(path).Take(30001).Order(StringComparer.Ordinal))
                    Copy(child,depth+1);
                return;
            }
            if(!AllowedFile(rel)){Skipped++;return;}
            if(initial.ContainsKey(rel))return;
            if(initial.Count>=MaxFiles)throw new IOException("Workspace file limit; choose a narrower scope.");
            byte[] data;
            try{data=Load(path);}catch(InvalidDataException){Skipped++;return;}
            if(bytes+data.Length>MaxTotal)throw new IOException("Workspace byte limit; choose a narrower scope.");
            // Validate text before copying. BOM is preserved in the snapshot.
            var file=new DevelopmentFile(rel,Digest(data),data.Length);
            WriteNew(original,rel,data);WriteNew(staged,rel,data);
            initial.Add(rel,file);current.Add(rel,file);bytes+=data.Length;
        }
        foreach(var s in this.scope){
            string path=s=="."?source:Resolve(source,s,false);
            if(!Directory.Exists(path)&&!File.Exists(path))throw new ArgumentException("Selected workspace scope does not exist.");
            Copy(path,0);
        }
    }

    // Reopen only from the committed journal manifests; do not silently
    // absorb new/modified files from an interrupted or externally edited stage.
    internal static void ValidateSourceGrant(string source,string[] scope)
    {
        source=Path.TrimEndingDirectorySeparator(Path.GetFullPath(source));
        if(Paths.Equals(source,Path.GetPathRoot(source))||!Directory.Exists(source))
            throw new ArgumentException("Choose a project directory, not a drive root.");
        RejectLinkedAncestors(source);
        foreach(string part in scope){
            string full=part=="."?source:Resolve(source,part,false);
            if(!Directory.Exists(full)&&(!File.Exists(full)||!AllowedFile(part)))
                throw new ArgumentException("Workspace scope is missing or unsupported.");
        }
    }

    internal static DevelopmentWorkspace Restore(DevelopmentRequest request,string runDirectory,
        DevelopmentPersistence saved,CancellationToken ct)=>new(request,runDirectory,saved,ct);
    DevelopmentWorkspace(DevelopmentRequest request,string runDirectory,DevelopmentPersistence saved,CancellationToken ct)
    {
        request.Validate();
        source=Path.TrimEndingDirectorySeparator(Path.GetFullPath(request.Workspace));
        original=Path.GetFullPath(Path.Combine(runDirectory,"original"));
        staged=Path.GetFullPath(Path.Combine(runDirectory,"workspace"));
        scope=request.Scope.Select(s=>s=="."?".":Relative(s)).Distinct(Paths).ToArray();
        if(saved.Version!=1||saved.Baseline is not {Length:<=MaxFiles}||
            saved.Current is not {Length:<=MaxFiles}||!PoeticCache.IsDigest(saved.Revision)||
            Paths.Equals(source,Path.GetPathRoot(source))||Within(source,staged)||Within(staged,source))
            throw new InvalidDataException("Invalid retained workspace manifest.");
        void ReadManifest(string root,DevelopmentFile[] manifest,Dictionary<string,DevelopmentFile> target)
        {
            RejectLinkedAncestors(root);
            if(!Directory.Exists(root))throw new IOException("Retained workspace is missing.");
            long total=0;
            foreach(var f in manifest){
                ct.ThrowIfCancellationRequested();
                if(f==null||!AllowedFile(f.Path)||!InScope(f.Path)||!PoeticCache.IsDigest(f.Revision)||
                    f.Bytes is <0 or >FileLimit||!target.TryAdd(f.Path,f))
                    throw new InvalidDataException("Invalid retained file manifest.");
                byte[] b=Load(Resolve(root,f.Path,true));
                if(b.Length!=f.Bytes||Digest(b)!=f.Revision)throw new IOException("Retained source revision mismatch: "+f.Path);
                total+=b.Length;
                if(total>MaxTotal)throw new InvalidDataException("Retained workspace byte limit.");
            }
            // Reject extra files, including a write that reached disk before
            // its journal commit. Never follow linked directories.
            int visited=0;
            void Scan(string directory,int depth){
                if(depth>32)throw new IOException("Retained workspace depth limit.");
                foreach(string entry in Directory.EnumerateFileSystemEntries(directory)){
                    ct.ThrowIfCancellationRequested();
                    if(++visited>30000)throw new IOException("Retained workspace entry limit.");
                    var attr=File.GetAttributes(entry);
                    if((attr&FileAttributes.ReparsePoint)!=0)throw new IOException("Unexpected linked retained entry.");
                    if((attr&FileAttributes.Directory)!=0)Scan(entry,depth+1);
                    else if(!target.ContainsKey(Path.GetRelativePath(root,entry).Replace('\\','/')))
                        throw new IOException("Unjournaled file in retained workspace.");
                }
            }
            Scan(root,0);
        }
        ReadManifest(original,saved.Baseline,initial);
        ReadManifest(staged,saved.Current,current);
        if(initial.Keys.Any(p=>!current.ContainsKey(p))||Revision()!=saved.Revision)
            throw new IOException("Retained workspace revision mismatch; inspect before resuming.");
        bytes=current.Values.Sum(x=>(long)x.Bytes);
    }

    internal DevelopmentFile[] Baseline()
    {
        lock(gate)return initial.Values.OrderBy(f=>f.Path,StringComparer.Ordinal).ToArray();
    }
    internal string SourcePath=>source;

    static bool Within(string root,string full)=>Path.GetFullPath(full).StartsWith(
        Path.TrimEndingDirectorySeparator(root)+Path.DirectorySeparatorChar,
        OperatingSystem.IsWindows()?StringComparison.OrdinalIgnoreCase:StringComparison.Ordinal);
    static bool SafePart(string p)
    {
        if(p.Length is <1 or >150||p is "." or ".."||p.EndsWith('.')||p.EndsWith(' ')||
            p.Any(c=>char.IsControl(c)||c is ':' or '*' or '?' or '"' or '<' or '>' or '|')||
            Excluded.Contains(p)||p.StartsWith('.')||
            p.Contains("secret",StringComparison.OrdinalIgnoreCase)||
            p.Contains("credential",StringComparison.OrdinalIgnoreCase)||
            p.Contains("private_key",StringComparison.OrdinalIgnoreCase)||
            p.Contains("token",StringComparison.OrdinalIgnoreCase)&&p.EndsWith(".txt",StringComparison.OrdinalIgnoreCase))return false;
        string stem=p.Split('.')[0].ToUpperInvariant();
        return stem is not ("CON" or "PRN" or "AUX" or "NUL")&&
            !(stem.Length==4&&(stem.StartsWith("COM",StringComparison.Ordinal)||stem.StartsWith("LPT",StringComparison.Ordinal))&&char.IsDigit(stem[3]));
    }
    static bool SafeRelative(string path)=>path.Length is >0 and <=512&&
        !Path.IsPathRooted(path)&&!path.Contains('\\')&&path.Split('/').All(SafePart);
    internal static string Relative(string path)
    {
        if(path==null||!SafeRelative(path))throw new ArgumentException("Use an allowed workspace-relative path.");
        return path;
    }
    static bool AllowedFile(string path)=>SafeRelative(path)&&
        (Extensions.Contains(Path.GetExtension(path))||Special.Contains(Path.GetFileName(path)))&&
        !Path.GetFileName(path).StartsWith("appsettings",StringComparison.OrdinalIgnoreCase);
    bool InScope(string path)=>scope.Any(s=>s=="."||Paths.Equals(path,s)||path.StartsWith(s+"/",PathComparison));
    static void RejectLinkedAncestors(string path)
    {
        for(string? p=Path.GetFullPath(path);p!=null;p=Path.GetDirectoryName(p)){
            try{
                if((File.GetAttributes(p)&FileAttributes.ReparsePoint)!=0)
                    throw new IOException("Linked or reparse-point workspace paths are not supported.");
            }catch(FileNotFoundException){}catch(DirectoryNotFoundException){}
        }
    }
    static string Resolve(string root,string relative,bool file)
    {
        Relative(relative);
        if(file&&!AllowedFile(relative))throw new ArgumentException("Unsupported workspace file type.");
        string result=Path.GetFullPath(Path.Combine(root,relative.Replace('/',Path.DirectorySeparatorChar)));
        if(!Within(root,result))throw new ArgumentException("Workspace path escaped.");
        RejectLinkedAncestors(result);return result;
    }
    static byte[] Load(string path)
    {
        using var f=new FileStream(path,FileMode.Open,FileAccess.Read,FileShare.Read);
        if(f.Length>FileLimit)throw new InvalidDataException("File too large.");
        byte[] b=new byte[(int)f.Length];f.ReadExactly(b);
        if(f.ReadByte()!=-1||b.Contains((byte)0))throw new InvalidDataException("Non-text or changing file.");
        try{_=Utf8.GetString(b);}catch(DecoderFallbackException){throw new InvalidDataException("Non-UTF8 file.");}
        return b;
    }
    static string Digest(byte[] b)=>Convert.ToHexString(SHA256.HashData(b)).ToLowerInvariant();
    static void WriteNew(string root,string path,byte[] b)
    {
        string full=Resolve(root,path,true);
        Directory.CreateDirectory(Path.GetDirectoryName(full)!);
        RejectLinkedAncestors(full);
        using var f=new FileStream(full,FileMode.CreateNew,FileAccess.Write,FileShare.None);
        f.Write(b);f.Flush(true);
    }
    static string Normalize(string text)=>text.Replace("\r\n","\n").Replace('\r','\n');
    static string Text(byte[] b)=>Utf8.GetString(b.AsSpan(b.AsSpan().StartsWith(new byte[]{0xef,0xbb,0xbf})?3:0));
    byte[] Verified(DevelopmentFile f)
    {
        var b=Load(Resolve(staged,f.Path,true));
        if(Digest(b)!=f.Revision)throw new IOException("Staged file changed outside the development runtime.");
        return b;
    }
    DevelopmentFile Find(string path)=>current.TryGetValue(Relative(path),out var f)?f:throw new ArgumentException("File not in workspace manifest.");
    internal DevelopmentFile[] List(string? prefix,int start,int count)
    {
        lock(gate){
            if(start<1||count is <1 or >80)throw new ArgumentException("List range.");
            if(!string.IsNullOrEmpty(prefix)&&prefix!=".")Relative(prefix);
            return current.Values.Where(f=>string.IsNullOrEmpty(prefix)||prefix=="."||
                Paths.Equals(f.Path,prefix)||f.Path.StartsWith(prefix+"/",PathComparison))
                .OrderBy(f=>f.Path,StringComparer.Ordinal).Skip(start-1).Take(count).ToArray();
        }
    }
    internal int Count {get{lock(gate)return current.Count;}}
    internal DevelopmentRead Read(string path,int start,int count)
    {
        lock(gate){
            if(start<1||count is <1 or >100)throw new ArgumentException("Read range.");
            var f=Find(path);var lines=Normalize(Text(Verified(f))).Split('\n');
            if(start>lines.Length)throw new ArgumentException("Line outside file.");
            string result=string.Join("\n",lines.Skip(start-1).Take(count));
            if(result.Length>5000)throw new ArgumentException("Read fewer lines (maximum 5000 characters).");
            return new(f.Path,f.Revision,start,lines.Length,result);
        }
    }
    internal DevelopmentRead ReadUnderstandingExcerpt(string path)
    {
        lock(gate){
            var f=Find(path);string text=Normalize(Text(Verified(f)));
            var lines=text.Split('\n');
            // Preserve complete UTF-16 surrogate pairs at the excerpt edge.
            int count=Math.Min(text.Length,1000);
            if(count>0&&char.IsHighSurrogate(text[count-1]))count--;
            return new(f.Path,f.Revision,1,lines.Length,text[..count]);
        }
    }
    internal string[] Search(string query)
    {
        if(string.IsNullOrWhiteSpace(query)||query.Length>120)throw new ArgumentException("Search term.");
        lock(gate){
            var hits=new List<string>();
            foreach(var f in current.Values.OrderBy(f=>f.Path,StringComparer.Ordinal)){
                var lines=Normalize(Text(Verified(f))).Split('\n');
                for(int i=0;i<lines.Length;i++)if(lines[i].Contains(query,StringComparison.OrdinalIgnoreCase)){
                    string line=lines[i];int at=line.IndexOf(query,StringComparison.OrdinalIgnoreCase);
                    int left=Math.Max(0,at-80);
                    hits.Add(f.Path+":"+(i+1)+": "+line.Substring(left,Math.Min(180,line.Length-left)));
                    if(hits.Count==12)return hits.ToArray();
                }
            }
            return hits.ToArray();
        }
    }
    internal DevelopmentFile Replace(string path,string revision,string oldText,string newText)
    {
        lock(gate){
            var f=Find(path);
            if(revision!=f.Revision)throw new IOException("Revision mismatch. Read the current file again.");
            if(string.IsNullOrEmpty(oldText)||newText==null||oldText.Length>10000||newText.Length>12000)
                throw new ArgumentException("Use a bounded nonempty exact replacement.");
            byte[] before=Verified(f);
            string text=Text(before),normalized=Normalize(text),old=Normalize(oldText),replacement=Normalize(newText);
            int at=normalized.IndexOf(old,StringComparison.Ordinal);
            if(at<0||normalized.IndexOf(old,at+1,StringComparison.Ordinal)>=0)
                throw new IOException("Replacement must match exactly once.");
            if(text.Replace("\r\n","").Contains('\r')||text.Contains("\r\n")&&text.Replace("\r\n","").Contains('\n'))
                throw new IOException("Mixed line endings require an owner-side edit.");
            string next=normalized[..at]+replacement+normalized[(at+old.Length)..];
            if(text.Contains("\r\n"))next=next.Replace("\n","\r\n");
            if(before.AsSpan().StartsWith(new byte[]{0xef,0xbb,0xbf}))next="\uFEFF"+next;
            byte[] data=Utf8.GetBytes(next);CheckWrite(data,f.Bytes);
            string full=Resolve(staged,f.Path,true),temp=full+"."+Guid.NewGuid().ToString("N")+".tmp";
            try{
                using(var stream=new FileStream(temp,FileMode.CreateNew,FileAccess.Write,FileShare.None)){stream.Write(data);stream.Flush(true);}
                _=Verified(f);
                File.Move(temp,full,true);
            }finally{if(File.Exists(temp))File.Delete(temp);}
            var updated=new DevelopmentFile(f.Path,Digest(data),data.Length);current[f.Path]=updated;bytes+=data.Length-f.Bytes;return updated;
        }
    }
    void CheckWrite(byte[] data,int before)
    {
        if(data.Length>FileLimit||bytes-before+data.Length>MaxTotal||data.Contains((byte)0))
            throw new ArgumentException("Workspace write bounds.");
    }
    // Validate the entire request before any write. Each durable create
    // still uses the existing scoped workspace path and its own receipt.
    internal void ValidateCreates(IReadOnlyList<DevelopmentAction> actions)
    {
        lock(gate){
            if(actions.Count is <1 or >4||current.Count+actions.Count>MaxFiles)
                throw new ArgumentException("Create batch extent.");
            var names=new HashSet<string>(current.Keys,Paths);
            long total=bytes;
            foreach(var action in actions){
                string path=Relative(action.Path??"");
                if(action.Action!="create"||!InScope(path)||!AllowedFile(path)||
                    action.Text==null||action.Text.Length>12000||!names.Add(path))
                    throw new ArgumentException("Invalid, existing or unauthorized batch file: "+path);
                if(names.Any(p=>!Paths.Equals(p,path)&&(p.StartsWith(path+"/",PathComparison)||path.StartsWith(p+"/",PathComparison))))
                    throw new ArgumentException("Batch file conflicts with a file ancestor: "+path);
                string full=Resolve(staged,path,true);
                if(File.Exists(full)||Directory.Exists(full))
                    throw new IOException("Batch target already exists: "+path);
                byte[] data=Utf8.GetBytes(action.Text);CheckWrite(data,0);total+=data.Length;
                if(total>MaxTotal)throw new ArgumentException("Batch workspace byte limit.");
            }
        }
    }
    internal DevelopmentFile Create(string path,string text)
    {
        lock(gate){
            path=Relative(path);
            if(!InScope(path)||!AllowedFile(path)||current.ContainsKey(path)||current.Count>=MaxFiles||
                text==null||text.Length>12000)throw new ArgumentException("New file outside the allowed workspace scope or already exists.");
            byte[] data=Utf8.GetBytes(text);CheckWrite(data,0);
            WriteNew(staged,path,data);
            var f=new DevelopmentFile(path,Digest(data),data.Length);current.Add(path,f);bytes+=data.Length;return f;
        }
    }
    internal DevelopmentFile[] Inventory()
    {
        lock(gate)return current.Values.OrderBy(f=>f.Path,StringComparer.Ordinal).ToArray();
    }
    internal string IndexText(DevelopmentFile file)
    {
        lock(gate){
            if(Find(file.Path)!=file)throw new IOException("Workspace index revision changed.");
            return Normalize(Text(Verified(file)));
        }
    }
    internal string Revision(bool verify=false)
    {
        lock(gate){
            var files=Inventory();
            if(verify)foreach(var f in files)_=Verified(f);
            // Canonical, length-delimited manifest via JSON. Never use file
            // timestamps or a model assertion as the validation identity.
            return Digest(System.Text.Json.JsonSerializer.SerializeToUtf8Bytes(files));
        }
    }
    internal string MaterializeValidation(string directory,CancellationToken ct)
    {
        lock(gate){
            var destination=Path.GetFullPath(directory);
            var parent=Path.GetDirectoryName(staged)!;
            if(!Paths.Equals(Path.GetDirectoryName(destination),parent)||
                !Path.GetFileName(destination).StartsWith("validation-",StringComparison.Ordinal)||
                Directory.Exists(destination)||File.Exists(destination))
                throw new ArgumentException("Invalid validation snapshot location.");
            RejectLinkedAncestors(parent);
            PoeticProvider.EnsurePrivate(destination);
            foreach(var f in Inventory()){
                ct.ThrowIfCancellationRequested();
                WriteNew(destination,f.Path,Verified(f));
            }
            // Only the disposable snapshot is readable by the non-root
            // sandbox UID. Its parent remains private to the owner.
            if(!OperatingSystem.IsWindows()){
                const UnixFileMode dirs=UnixFileMode.UserRead|UnixFileMode.UserWrite|UnixFileMode.UserExecute|
                    UnixFileMode.GroupRead|UnixFileMode.GroupExecute|UnixFileMode.OtherRead|UnixFileMode.OtherExecute;
                const UnixFileMode files=UnixFileMode.UserRead|UnixFileMode.UserWrite|UnixFileMode.GroupRead|UnixFileMode.OtherRead;
                foreach(var d in Directory.EnumerateDirectories(destination,"*",SearchOption.AllDirectories))File.SetUnixFileMode(d,dirs);
                foreach(var f in Directory.EnumerateFiles(destination,"*",SearchOption.AllDirectories))File.SetUnixFileMode(f,files);
                File.SetUnixFileMode(destination,dirs);
            }
            return Revision();
        }
    }
    // Owner-only apply primitives. The model never receives these methods
    // as tools. Check the original baseline immediately before each write.
    internal string[] OriginalConflicts()
    {
        lock(gate){
            var conflicts=new List<string>();
            if(!Directory.Exists(source))return ["."];
            RejectLinkedAncestors(source);
            foreach(var f in initial.Values.OrderBy(f=>f.Path,StringComparer.Ordinal)){
                try{
                    string path=Resolve(source,f.Path,true);
                    if(!File.Exists(path)||Digest(Load(path))!=f.Revision)conflicts.Add(f.Path);
                }catch(Exception e) when(e is IOException or UnauthorizedAccessException or ArgumentException or InvalidDataException){
                    conflicts.Add(f.Path);
                }
            }
            foreach(var f in current.Values.Where(f=>!initial.ContainsKey(f.Path))){
                try{
                    string path=Resolve(source,f.Path,true);
                    if(File.Exists(path)||Directory.Exists(path))conflicts.Add(f.Path);
                }catch(Exception e) when(e is IOException or UnauthorizedAccessException or ArgumentException){
                    conflicts.Add(f.Path);
                }
            }
            return conflicts.ToArray();
        }
    }
    internal bool OriginalMatches(DevelopmentChange change,bool after)
    {
        string path=Resolve(source,change.Path,true);
        string? revision=after?change.After:change.Before;
        return revision==null?!File.Exists(path)&&!Directory.Exists(path):
            File.Exists(path)&&Digest(Load(path))==revision;
    }
    internal void ApplyOriginal(DevelopmentChange change,bool rollback=false)
    {
        lock(gate){
            if(!Changes().Contains(change))throw new ArgumentException("Unknown workspace change.");
            string full=Resolve(source,change.Path,true);
            if(!OriginalMatches(change,after:rollback))
                throw new IOException("Original changed: "+change.Path);
            if(rollback&&change.Before==null){
                // Only remove a file written by this apply attempt if the
                // exact staged bytes are still present.
                File.Delete(full);return;
            }
            byte[] data;
            if(rollback){
                data=Load(Resolve(original,change.Path,true));
                if(Digest(data)!=change.Before)throw new IOException("Baseline backup changed.");
            }else data=Verified(Find(change.Path));
            Directory.CreateDirectory(Path.GetDirectoryName(full)!);
            RejectLinkedAncestors(full);
            string temp=full+"."+Guid.NewGuid().ToString("N")+".roots-apply";
            try{
                using(var stream=new FileStream(temp,FileMode.CreateNew,FileAccess.Write,FileShare.None)){
                    stream.Write(data);stream.Flush(true);
                }
                if(File.Exists(full)&&!OperatingSystem.IsWindows())
                    File.SetUnixFileMode(temp,File.GetUnixFileMode(full));
                if(!OriginalMatches(change,after:rollback))throw new IOException("Original changed before replacement: "+change.Path);
                // Existing file replacement is atomic on a supported local
                // filesystem, not a cross-process compare-and-swap.
                if(File.Exists(full)&&OperatingSystem.IsWindows())File.Replace(temp,full,null);
                else File.Move(temp,full,overwrite:rollback||change.Before!=null);
            }finally{if(File.Exists(temp))File.Delete(temp);}
        }
    }

    internal DevelopmentChange[] Changes()
    {
        lock(gate)return current.Values.OrderBy(f=>f.Path,StringComparer.Ordinal)
            .Where(f=>!initial.TryGetValue(f.Path,out var old)||old.Revision!=f.Revision)
            .Select(f=>new DevelopmentChange(f.Path,initial.GetValueOrDefault(f.Path)?.Revision,f.Revision)).ToArray();
    }
}
