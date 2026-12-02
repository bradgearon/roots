// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Net;

namespace Wds.Roots.Host;

// Internal transport dependency for loopback integration tests of the actual
// listener, auth handshake and handlers. Never exposed as a user/network flag.
// Normal hosts use the existing 8233 listener and actual interface checks.
internal sealed record MeshNetworkProfile(IPAddress ListenAddress,int ListenPort,
    Func<MeshInvitation,IPEndPoint> Resolve,Func<IPAddress,IPAddress?,bool> Allow);
