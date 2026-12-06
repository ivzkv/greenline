using System.Runtime.InteropServices;

namespace Greenline;

// Offscreen Direct3D 11 stress renderer (no window required, uses System32 d3d11.dll + d3dcompiler_47.dll).
// Exercises the graphics pipeline (TMU anisotropic texture sampling, ROP alpha blending, WDDM scheduler)
// that pure CUDA compute never touches, catching 3D driver resets (DXGI_ERROR_DEVICE_REMOVED / RESET).
sealed class D3d11Stress : IDisposable
{
    const int Size = 1024, TexSize = 256;
    const uint SdkVersion = 7, DriverHardware = 1;
    const uint UsageDefault = 0, UsageStaging = 3;
    const uint BindShaderResource = 0x8, BindRenderTarget = 0x20, BindConstantBuffer = 0x4;
    const uint CpuRead = 0x20000;
    const uint FormatR8G8B8A8Unorm = 28;
    const uint FilterAnisotropic = 0x55, AddressWrap = 1;
    const uint TopologyTriangleList = 4;
    const int DxgiDeviceRemoved = unchecked((int)0x887A0005);
    const int DxgiDeviceReset = unchecked((int)0x887A0007);

    delegate int D_CreateDevice(IntPtr adapter, uint driverType, IntPtr software, uint flags,
        [In] uint[] featureLevels, uint levels, uint sdkVersion, out IntPtr device, out uint level, out IntPtr context);
    delegate int D_Compile([MarshalAs(UnmanagedType.LPStr)] string src, UIntPtr srcLen, IntPtr sourceName,
        IntPtr defines, IntPtr include, [MarshalAs(UnmanagedType.LPStr)] string entry,
        [MarshalAs(UnmanagedType.LPStr)] string target, uint flags1, uint flags2, out IntPtr code, out IntPtr err);

    // COM vtable delegates (IUnknown: 0=QI, 1=AddRef, 2=Release)
    delegate uint D_Release(IntPtr self);
    delegate int D_GetRemovedReason(IntPtr dev);
    delegate int D_CreateTex2D(IntPtr dev, ref Tex2DDesc desc, IntPtr initData, out IntPtr tex);
    delegate int D_CreateBuf(IntPtr dev, ref BufDesc desc, IntPtr initData, out IntPtr buf);
    delegate int D_CreateRtv(IntPtr dev, IntPtr res, IntPtr desc, out IntPtr rtv);
    delegate int D_CreateSrv(IntPtr dev, IntPtr res, IntPtr desc, out IntPtr srv);
    delegate int D_CreateVs(IntPtr dev, IntPtr bc, UIntPtr len, IntPtr linkage, out IntPtr vs);
    delegate int D_CreatePs(IntPtr dev, IntPtr bc, UIntPtr len, IntPtr linkage, out IntPtr ps);
    delegate int D_CreateBlend(IntPtr dev, ref BlendDesc desc, out IntPtr bs);
    delegate int D_CreateSampler(IntPtr dev, ref SamplerDesc desc, out IntPtr ss);

    delegate void D_VsSetShader(IntPtr ctx, IntPtr vs, IntPtr cls, uint num);
    delegate void D_PsSetShader(IntPtr ctx, IntPtr ps, IntPtr cls, uint num);
    delegate void D_PsSetSrvs(IntPtr ctx, uint start, uint num, [In] IntPtr[] srvs);
    delegate void D_PsSetSamplers(IntPtr ctx, uint start, uint num, [In] IntPtr[] samplers);
    delegate void D_PsSetCbufs(IntPtr ctx, uint start, uint num, [In] IntPtr[] bufs);
    delegate void D_IaSetTopology(IntPtr ctx, uint topology);
    delegate void D_OmSetRts(IntPtr ctx, uint num, [In] IntPtr[] rtvs, IntPtr dsv);
    delegate void D_OmSetBlend(IntPtr ctx, IntPtr bs, [In] float[] factor, uint mask);
    delegate void D_RsSetViewports(IntPtr ctx, uint num, ref Viewport vp);
    delegate void D_ClearRtv(IntPtr ctx, IntPtr rtv, [In] float[] rgba);
    delegate void D_Draw(IntPtr ctx, uint vertexCount, uint startVertex);
    delegate void D_UpdateSubresource(IntPtr ctx, IntPtr res, uint sub, IntPtr box, IntPtr data, uint rowPitch, uint depthPitch);
    delegate void D_CopySubresourceRegion(IntPtr ctx, IntPtr dst, uint dstSub, uint x, uint y, uint z, IntPtr src, uint srcSub, ref Box box);
    delegate int D_Map(IntPtr ctx, IntPtr res, uint sub, uint mapType, uint flags, out MappedSubresource mapped);
    delegate void D_Unmap(IntPtr ctx, IntPtr res, uint sub);

    static readonly D_CreateDevice? _createDevice = LoadFn<D_CreateDevice>("d3d11.dll", "D3D11CreateDevice");
    static readonly D_Compile? _compile = LoadFn<D_Compile>("d3dcompiler_47.dll", "D3DCompile");

    static T? LoadFn<T>(string dll, string name) where T : Delegate =>
        NativeLibrary.TryLoad(dll, typeof(D3d11Stress).Assembly, DllImportSearchPath.System32, out var lib) &&
        NativeLibrary.TryGetExport(lib, name, out var ptr)
            ? Marshal.GetDelegateForFunctionPointer<T>(ptr)
            : null;

    static T Vt<T>(IntPtr obj, int slot) where T : Delegate
    {
        IntPtr vtbl = Marshal.ReadIntPtr(obj);
        return Marshal.GetDelegateForFunctionPointer<T>(Marshal.ReadIntPtr(vtbl, slot * IntPtr.Size));
    }

    static void SafeRelease(ref IntPtr p)
    {
        if (p != IntPtr.Zero)
        {
            Vt<D_Release>(p, 2)(p);
            p = IntPtr.Zero;
        }
    }

    IntPtr _dev, _ctx, _rt, _rtv, _tex, _srv, _staging, _cbuf, _vs, _ps, _blend, _sampler;
    uint _frame;

    public bool Available => _dev != IntPtr.Zero;

    public D3d11Stress()
    {
        TryInit();
    }

    public bool TryRecover()
    {
        Release();
        return TryInit();
    }

    bool TryInit()
    {
        if (_createDevice is null || _compile is null)
            return false;
        try
        {
            uint[] levels = [0xB000]; // D3D_FEATURE_LEVEL_11_0
            if (_createDevice(IntPtr.Zero, DriverHardware, IntPtr.Zero, 0, levels, 1, SdkVersion,
                    out _dev, out _, out _ctx) != 0 || _dev == IntPtr.Zero)
                return false;

            // Render target 1024x1024
            var rtDesc = new Tex2DDesc
            {
                Width = Size, Height = Size, MipLevels = 1, ArraySize = 1, Format = FormatR8G8B8A8Unorm,
                SampleCount = 1, Usage = UsageDefault, BindFlags = BindRenderTarget | BindShaderResource,
            };
            if (Vt<D_CreateTex2D>(_dev, 5)(_dev, ref rtDesc, IntPtr.Zero, out _rt) != 0 ||
                Vt<D_CreateRtv>(_dev, 9)(_dev, _rt, IntPtr.Zero, out _rtv) != 0)
            {
                Release();
                return false;
            }

            // 4x4 staging texture to read back a sample and detect TDR / blank output
            var stDesc = new Tex2DDesc
            {
                Width = 4, Height = 4, MipLevels = 1, ArraySize = 1, Format = FormatR8G8B8A8Unorm,
                SampleCount = 1, Usage = UsageStaging, CpuAccessFlags = CpuRead,
            };
            if (Vt<D_CreateTex2D>(_dev, 5)(_dev, ref stDesc, IntPtr.Zero, out _staging) != 0)
            {
                Release();
                return false;
            }

            // 256x256 procedural noise texture for anisotropic TMU sampling
            uint[] pixels = new uint[TexSize * TexSize];
            for (int i = 0; i < pixels.Length; i++)
                pixels[i] = unchecked((uint)(i * 2654435761u) ^ 0xFF804020u) | 0xFF000000u;
            var txDesc = new Tex2DDesc
            {
                Width = TexSize, Height = TexSize, MipLevels = 1, ArraySize = 1, Format = FormatR8G8B8A8Unorm,
                SampleCount = 1, Usage = UsageDefault, BindFlags = BindShaderResource,
            };
            var hPix = GCHandle.Alloc(pixels, GCHandleType.Pinned);
            try
            {
                var sub = new SubresourceData { SysMem = hPix.AddrOfPinnedObject(), SysMemPitch = TexSize * 4 };
                IntPtr pSub = Marshal.AllocHGlobal(Marshal.SizeOf<SubresourceData>());
                try
                {
                    Marshal.StructureToPtr(sub, pSub, false);
                    if (Vt<D_CreateTex2D>(_dev, 5)(_dev, ref txDesc, pSub, out _tex) != 0 ||
                        Vt<D_CreateSrv>(_dev, 7)(_dev, _tex, IntPtr.Zero, out _srv) != 0)
                    {
                        Release();
                        return false;
                    }
                }
                finally { Marshal.FreeHGlobal(pSub); }
            }
            finally { hPix.Free(); }

            // Constant buffer (16 bytes)
            var cbDesc = new BufDesc { ByteWidth = 16, Usage = UsageDefault, BindFlags = BindConstantBuffer };
            if (Vt<D_CreateBuf>(_dev, 3)(_dev, ref cbDesc, IntPtr.Zero, out _cbuf) != 0)
            {
                Release();
                return false;
            }

            // Anisotropic sampler
            var sampDesc = new SamplerDesc
            {
                Filter = FilterAnisotropic, AddressU = AddressWrap, AddressV = AddressWrap, AddressW = AddressWrap,
                MaxAnisotropy = 16, MaxLod = float.MaxValue,
            };
            if (Vt<D_CreateSampler>(_dev, 23)(_dev, ref sampDesc, out _sampler) != 0)
            {
                Release();
                return false;
            }

            // Alpha blend state for ROP exercise
            var blendDesc = new BlendDesc { RenderTarget0 = new RtBlend { BlendEnable = 1, SrcBlend = 5, DestBlend = 6, BlendOp = 1, SrcBlendAlpha = 2, DestBlendAlpha = 1, BlendOpAlpha = 1, WriteMask = 0xF } };
            if (Vt<D_CreateBlend>(_dev, 20)(_dev, ref blendDesc, out _blend) != 0)
            {
                Release();
                return false;
            }

            // Compile VS and PS via d3dcompiler_47.dll
            IntPtr vsBlob = IntPtr.Zero, psBlob = IntPtr.Zero;
            if (!CompileShader(VsHlsl, "main", "vs_5_0", out vsBlob) ||
                !CompileShader(PsHlsl, "main", "ps_5_0", out psBlob))
            {
                SafeRelease(ref vsBlob);
                SafeRelease(ref psBlob);
                Release();
                return false;
            }
            try
            {
                int r1 = Vt<D_CreateVs>(_dev, 12)(_dev, ReadBlobPtr(vsBlob), ReadBlobLen(vsBlob), IntPtr.Zero, out _vs);
                int r2 = Vt<D_CreatePs>(_dev, 15)(_dev, ReadBlobPtr(psBlob), ReadBlobLen(psBlob), IntPtr.Zero, out _ps);
                if (r1 != 0 || r2 != 0)
                {
                    Release();
                    return false;
                }
            }
            finally
            {
                SafeRelease(ref vsBlob);
                SafeRelease(ref psBlob);
            }
            return true;
        }
        catch
        {
            Release();
            return false;
        }
    }

    static bool CompileShader(string src, string entry, string target, out IntPtr blob)
    {
        blob = IntPtr.Zero;
        if (_compile is null) return false;
        int rc = _compile(src, (UIntPtr)src.Length, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero, entry, target, 0, 0, out blob, out var err);
        SafeRelease(ref err);
        return rc == 0 && blob != IntPtr.Zero;
    }

    static IntPtr ReadBlobPtr(IntPtr blob) => Vt<D_GetBufPtr>(blob, 3)(blob);
    static UIntPtr ReadBlobLen(IntPtr blob) => Vt<D_GetBufSize>(blob, 4)(blob);
    delegate IntPtr D_GetBufPtr(IntPtr blob);
    delegate UIntPtr D_GetBufSize(IntPtr blob);

    // Executes a render pass at (w x h) and reads back a 4x4 staging sample to force completion and detect TDR.
    public string? Step(int w = Size, int h = Size)
    {
        if (!Available) return null;
        w = Math.Clamp(w, 64, Size);
        h = Math.Clamp(h, 64, Size);
        _frame++;
        float[] cb = [_frame * 0.017f, w / (float)Size, 0.5f, 1.0f];
        var hCb = GCHandle.Alloc(cb, GCHandleType.Pinned);
        try
        {
            Vt<D_UpdateSubresource>(_ctx, 48)(_ctx, _cbuf, 0, IntPtr.Zero, hCb.AddrOfPinnedObject(), 0, 0);
        }
        finally { hCb.Free(); }

        IntPtr[] rtvs = [_rtv], srvs = [_srv], samps = [_sampler], bufs = [_cbuf];
        float[] clear = [0.1f, 0.1f, 0.15f, 1.0f];
        float[] bf = [1f, 1f, 1f, 1f];
        var vp = new Viewport { Width = w, Height = h, MaxDepth = 1f };

        Vt<D_IaSetTopology>(_ctx, 24)(_ctx, TopologyTriangleList);
        Vt<D_VsSetShader>(_ctx, 11)(_ctx, _vs, IntPtr.Zero, 0);
        Vt<D_PsSetShader>(_ctx, 9)(_ctx, _ps, IntPtr.Zero, 0);
        Vt<D_PsSetSrvs>(_ctx, 8)(_ctx, 0, 1, srvs);
        Vt<D_PsSetSamplers>(_ctx, 10)(_ctx, 0, 1, samps);
        Vt<D_PsSetCbufs>(_ctx, 7)(_ctx, 0, 1, bufs);
        Vt<D_RsSetViewports>(_ctx, 44)(_ctx, 1, ref vp);
        Vt<D_OmSetRts>(_ctx, 33)(_ctx, 1, rtvs, IntPtr.Zero);
        Vt<D_OmSetBlend>(_ctx, 35)(_ctx, _blend, bf, 0xFFFFFFFFu);
        Vt<D_ClearRtv>(_ctx, 50)(_ctx, _rtv, clear);
        Vt<D_Draw>(_ctx, 13)(_ctx, 3, 0);
        Vt<D_Draw>(_ctx, 13)(_ctx, 3, 0); // second blended pass over the first

        var box = new Box { Left = 0, Top = 0, Front = 0, Right = 4, Bottom = 4, Back = 1 };
        Vt<D_CopySubresourceRegion>(_ctx, 46)(_ctx, _staging, 0, 0, 0, 0, _rt, 0, ref box);

        int rc = Vt<D_Map>(_ctx, 14)(_ctx, _staging, 0, 1 /* D3D11_MAP_READ */, 0, out _);
        if (rc != 0)
        {
            int reason = Vt<D_GetRemovedReason>(_dev, 37)(_dev);
            return reason == DxgiDeviceRemoved || reason == DxgiDeviceReset || rc == DxgiDeviceRemoved || rc == DxgiDeviceReset
                ? "D3D11_DEVICE_RESET"
                : $"D3D11_ERROR_0x{rc:X8}";
        }
        Vt<D_Unmap>(_ctx, 15)(_ctx, _staging, 0);
        return null;
    }

    void Release()
    {
        SafeRelease(ref _vs);
        SafeRelease(ref _ps);
        SafeRelease(ref _blend);
        SafeRelease(ref _sampler);
        SafeRelease(ref _cbuf);
        SafeRelease(ref _srv);
        SafeRelease(ref _tex);
        SafeRelease(ref _staging);
        SafeRelease(ref _rtv);
        SafeRelease(ref _rt);
        SafeRelease(ref _ctx);
        SafeRelease(ref _dev);
    }

    public void Dispose() => Release();

    const string VsHlsl = @"
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
VSOut main(uint id : SV_VertexID) {
    VSOut o;
    o.uv = float2((id << 1) & 2, id & 2);
    o.pos = float4(o.uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return o;
}";

    const string PsHlsl = @"
Texture2D tex0 : register(t0);
SamplerState samp0 : register(s0);
cbuffer CB : register(b0) { float4 p; };
float4 main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target {
    float3 acc = 0;
    float2 q = uv * 2.0 - 1.0;
    [loop] for (int i = 0; i < 16; i++) {
        float fi = (float)i * 0.13 + p.x;
        float2 tuv = uv * (1.5 + 0.5 * sin(fi)) + float2(cos(fi + q.y), sin(fi + q.x)) * 0.25;
        float3 s = tex0.Sample(samp0, tuv).rgb;
        float d = length(q + s.xy * 0.3) - 0.5;
        acc += s * exp(-abs(d) * 3.0) * 0.15;
        q = float2(q.x * q.x - q.y * q.y, 2.0 * q.x * q.y) * 0.45 + uv * 0.5;
    }
    return float4(saturate(acc), 0.75);
}";

    [StructLayout(LayoutKind.Sequential)]
    struct Tex2DDesc { public uint Width, Height, MipLevels, ArraySize, Format, SampleCount, SampleQuality, Usage, BindFlags, CpuAccessFlags, MiscFlags; }
    [StructLayout(LayoutKind.Sequential)]
    struct BufDesc { public uint ByteWidth, Usage, BindFlags, CpuAccessFlags, MiscFlags, StructureByteStride; }
    [StructLayout(LayoutKind.Sequential)]
    struct SubresourceData { public IntPtr SysMem; public uint SysMemPitch, SysMemSlicePitch; }
    [StructLayout(LayoutKind.Sequential)]
    struct SamplerDesc { public uint Filter, AddressU, AddressV, AddressW; public float MipLODBias; public uint MaxAnisotropy, ComparisonFunc; public float Border0, Border1, Border2, Border3, MinLod, MaxLod; }
    [StructLayout(LayoutKind.Sequential)]
    struct RtBlend { public int BlendEnable; public uint SrcBlend, DestBlend, BlendOp, SrcBlendAlpha, DestBlendAlpha, BlendOpAlpha; public byte WriteMask; }
    [StructLayout(LayoutKind.Sequential)]
    struct BlendDesc { public int AlphaToCoverage, IndependentBlend; public RtBlend RenderTarget0, RtBlend1, RtBlend2, RtBlend3, RtBlend4, RtBlend5, RtBlend6, RtBlend7; }
    [StructLayout(LayoutKind.Sequential)]
    struct Viewport { public float TopLeftX, TopLeftY, Width, Height, MinDepth, MaxDepth; }
    [StructLayout(LayoutKind.Sequential)]
    struct Box { public uint Left, Top, Front, Right, Bottom, Back; }
    [StructLayout(LayoutKind.Sequential)]
    struct MappedSubresource { public IntPtr Data; public uint RowPitch, DepthPitch; }
}
