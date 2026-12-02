using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Wds.Roots.Host;

// Local disk envelope, not a network protocol change. Older individual
// receipts used PascalCase; the archive writer uses camelCase.
[method:JsonConstructor]
internal sealed record DesktopPublicAxonReceipt(JsonElement Item,string Peer,long At,bool Promoted)
{
    DesktopPublicItem? parsed;
    [JsonIgnore] internal DesktopPublicItem Parsed=>parsed??=DesktopPublicItem.Parse(Item);
    internal DesktopPublicAxonReceipt(DesktopPublicItem item,string peer,long at,bool promoted):this(item.Envelope,peer,at,promoted){parsed=item;}
    internal static readonly JsonSerializerOptions Options=new(JsonSerializerDefaults.Web)
    {
        Encoder=JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        PropertyNameCaseInsensitive=true,
        RespectRequiredConstructorParameters=true
    };
}
