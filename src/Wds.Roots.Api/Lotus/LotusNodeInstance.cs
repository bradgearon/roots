// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
namespace Wds.Roots.Api.Lotus;

// Slot 1 is the existing desktop host. Slots 2–9 are independent,
 // explicitly launched Lotus-only nodes; no shared credentials or databases.
public static class LotusNodeInstance
{
    public const string Variable="ROOTS_LOTUS_INSTANCE";
    public static int Slot
    {
        get
        {
            var value=Environment.GetEnvironmentVariable(Variable);
            if(string.IsNullOrEmpty(value))return 1;
            if(!int.TryParse(value,out int n)||n is <1 or >9)throw new ArgumentException("Roots node slot must be 1–9.");
            return n;
        }
    }
    public static void Select(int slot)
    {
        if(slot is <1 or >9)throw new ArgumentOutOfRangeException(nameof(slot));
        Environment.SetEnvironmentVariable(Variable,slot.ToString(System.Globalization.CultureInfo.InvariantCulture));
    }
    public static string Root
    {
        get
        {
            string local=Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
            if(string.IsNullOrEmpty(local))throw new InvalidOperationException("Missing local application data directory.");
            string root=Path.Combine(local,"Roots");
            return Slot==1?root:Path.Combine(root,"Nodes",Slot.ToString(System.Globalization.CultureInfo.InvariantCulture));
        }
    }
    public static int MeshPort=>8233+(Slot-1)*100;
    public static int AdminPort=>8224+(Slot-1)*100;
    public static int InferencePort=>8249+(Slot-1)*100;
    public static string TokenPath=>Path.Combine(Root,"translation-token.txt");
    public static string AdminBase=>FormattableString.Invariant($"http://127.0.0.1:{AdminPort}/api/tree/v1/");
}
