// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Text.RegularExpressions;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

// A bounded, revision-aware candidate index. Language-specific lexical
// patterns accelerate discovery; they do not resolve overloads, imports,
// macros or compiler types. The model must read the original declaration.
internal sealed class DevelopmentWorkspaceIndex
{
    const int MaxEntries=24000;
    static readonly TimeSpan PatternTimeout=TimeSpan.FromMilliseconds(50);
    static Regex Pattern(string value)=>new(value,RegexOptions.CultureInvariant|RegexOptions.Compiled,PatternTimeout);
    static readonly Regex Type=Pattern(@"^\s*(?:(?:public|private|internal|protected|static|sealed|abstract|partial|readonly|export|default|open|final|data|pub|unsafe|inline|virtual|async|extern)\s+)*(?<kind>class|interface|struct|record(?:\s+struct|\s+class)?|enum|namespace|trait|type|object|union)\s+(?<name>[A-Za-z_]\w*)");
    static readonly Regex Function=Pattern(@"^\s*(?:(?:export|pub|public|private|protected|internal|static|async|inline|virtual|override|sealed|abstract|extern|unsafe|constexpr|suspend|final|open|readonly|new|partial)\s+)*(?<kind>def|function|fn|func|fun)\s+(?<name>[A-Za-z_]\w*)\s*(?:<[^>]{1,120}>)?\s*\(");
    static readonly Regex TypedFunction=Pattern(@"^\s*(?:(?:public|private|internal|protected|static|async|inline|virtual|override|sealed|abstract|extern|unsafe|constexpr|final|readonly|new|partial|explicit|friend)\s+)*(?<type>[A-Za-z_][A-Za-z0-9_:.<>, ?*&\[\]]{0,120})\s+(?<name>[A-Za-z_]\w*)\s*(?:<[^>]{1,120}>)?\s*\(");
    static readonly HashSet<string> NonTypes=new(StringComparer.Ordinal){"return","new","throw","await","yield","if","for","while","switch","catch","using","else","case","do","delete","sizeof","typeof","nameof","assert"};
    static readonly HashSet<string> Code=new(StringComparer.OrdinalIgnoreCase){".cs",".cpp",".cc",".c",".h",".hpp",".java",".kt",".kts",".py",".rs",".go",".js",".jsx",".ts",".tsx",".swift"};
    static readonly Regex DependencyLine=Pattern(@"<\s*(?:PackageReference|ProjectReference|Reference|FrameworkReference|TargetFrameworks?|PackageVersion)\b|^\s*(?:implementation|api|compileOnly|runtimeOnly|testImplementation|androidTestImplementation|classpath)\s*[( ]|^\s*(?:find_package|target_link_libraries|add_subdirectory|FetchContent_Declare)\s*\(|^\s*(?:import|from)\s+[\w.]|^\s*(?:using|import)\s+[\w.:]+[;]?\s*$|^\s*#\s*include\s*[<""]");
    static readonly Regex PackageSection=Pattern(@"^\s*""(?<name>dependencies|devDependencies|peerDependencies|optionalDependencies)""\s*:\s*\{");
    static readonly Regex PackageItem=Pattern(@"^\s*""[^""]{1,160}""\s*:\s*""[^""]{1,160}""");
    static readonly Regex CargoSection=Pattern(@"^\s*\[(?:[A-Za-z0-9_.-]+\.)?(?:dependencies|dev-dependencies|build-dependencies)\]\s*$");
    readonly DevelopmentWorkspace workspace;
    string? revision;
    DevelopmentSymbol[] symbols=[];
    DevelopmentDependency[] dependencies=[];
    internal bool Truncated {get;private set;}
    internal DevelopmentWorkspaceIndex(DevelopmentWorkspace workspace){this.workspace=workspace;}

    static bool Match(string text,string query)=>text.Contains(query,StringComparison.OrdinalIgnoreCase);
    static string Clip(string text,int max)=>text.Length<=max?text:text[..max]+"…";
    static void ValidateQuery(string? query,int limit)
    {
        if(query is {Length:>120}||limit is <1 or >12)throw new ArgumentException("Bounded index query required.");
    }
    void Refresh(CancellationToken ct)
    {
        string next=workspace.Revision();
        if(next==revision)return;
        var foundSymbols=new List<DevelopmentSymbol>();
        var foundDependencies=new List<DevelopmentDependency>();
        bool truncated=false;
        foreach(var file in workspace.Inventory()){
            ct.ThrowIfCancellationRequested();
            string extension=Path.GetExtension(file.Path),name=Path.GetFileName(file.Path);
            bool code=Code.Contains(extension);
            bool project=name.Equals("package.json",StringComparison.OrdinalIgnoreCase)||
                name.Equals("Cargo.toml",StringComparison.OrdinalIgnoreCase)||
                name.Equals("go.mod",StringComparison.OrdinalIgnoreCase)||
                name.Equals("requirements.txt",StringComparison.OrdinalIgnoreCase)||
                name.Equals("pyproject.toml",StringComparison.OrdinalIgnoreCase)||
                name.Equals("CMakeLists.txt",StringComparison.OrdinalIgnoreCase)||
                extension is ".csproj" or ".props" or ".targets" or ".gradle" or ".cmake" or ".kts";
            if(!code&&!project)continue;
            string[] lines=workspace.IndexText(file).Split('\n');
            bool package=false,cargo=false;
            for(int i=0;i<lines.Length;i++){
                if((i&255)==0)ct.ThrowIfCancellationRequested();
                string line=lines[i].Trim();
                if(line.Length==0||line.Length>1024||line.StartsWith("//")||line.StartsWith("/*")||line.StartsWith('*'))continue;
                if(code&&foundSymbols.Count<MaxEntries){
                    var m=Type.Match(line);
                    string kind="";
                    if(m.Success)kind=m.Groups["kind"].Value;
                    else{
                        m=Function.Match(line);
                        if(m.Success)kind="function";
                        else{
                            m=TypedFunction.Match(line);
                            if(m.Success&&!NonTypes.Contains(m.Groups["type"].Value.Trim())&&
                                !NonTypes.Contains(m.Groups["name"].Value))kind="method-candidate";
                        }
                    }
                    if(kind.Length>0)foundSymbols.Add(new(file.Path,i+1,kind,m.Groups["name"].Value,Clip(line,220),file.Revision));
                }else if(code)truncated=true;
                if(foundDependencies.Count>=MaxEntries){truncated=true;continue;}
                bool dependency=DependencyLine.IsMatch(line);
                if(name.Equals("package.json",StringComparison.OrdinalIgnoreCase)){
                    if(PackageSection.IsMatch(line)){package=true;dependency=true;}
                    else if(package&&line.StartsWith('}'))package=false;
                    else if(package&&PackageItem.IsMatch(line))dependency=true;
                }
                if(name.Equals("Cargo.toml",StringComparison.OrdinalIgnoreCase)){
                    if(line.StartsWith('['))cargo=CargoSection.IsMatch(line);
                    else if(cargo&&line.Contains('='))dependency=true;
                }
                if(name.Equals("go.mod",StringComparison.OrdinalIgnoreCase)&&
                    (line.StartsWith("require ")||line.StartsWith("go ")||line.Contains(" v",StringComparison.Ordinal)))dependency=true;
                if(name.Equals("requirements.txt",StringComparison.OrdinalIgnoreCase)&&!line.StartsWith('#')&&!line.StartsWith('-'))dependency=true;
                if(name.Equals("pyproject.toml",StringComparison.OrdinalIgnoreCase)&&
                    (line.StartsWith("dependencies")||line.StartsWith("requires")||line.StartsWith('"')))dependency=true;
                if(dependency)foundDependencies.Add(new(file.Path,i+1,Clip(line,240),file.Revision));
            }
        }
        if(workspace.Revision()!=next)throw new IOException("Workspace changed while indexing.");
        symbols=foundSymbols.ToArray();dependencies=foundDependencies.ToArray();
        Truncated=truncated;revision=next;
    }
    internal DevelopmentSymbol[] Symbols(string? query,int limit,CancellationToken ct)
    {
        ValidateQuery(query,limit);Refresh(ct);
        string q=query?.Trim()??"";
        return symbols.Where(x=>Match(x.Name,q)||Match(x.Signature,q)||Match(x.Path,q))
            .OrderBy(x=>x.Name.Equals(q,StringComparison.OrdinalIgnoreCase)?0:x.Name.StartsWith(q,StringComparison.OrdinalIgnoreCase)?1:2)
            .ThenBy(x=>x.Path,StringComparer.Ordinal).ThenBy(x=>x.Line).Take(limit).ToArray();
    }
    internal DevelopmentDependency[] Dependencies(string? query,int limit,CancellationToken ct)
    {
        ValidateQuery(query,limit);Refresh(ct);
        string q=query?.Trim()??"";
        return dependencies.Where(x=>Match(x.Path,q)||Match(x.Declaration,q))
            .OrderByDescending(x=>Match(x.Declaration,q)).ThenBy(x=>x.Path,StringComparer.Ordinal)
            .ThenBy(x=>x.Line).Take(limit).ToArray();
    }
}
