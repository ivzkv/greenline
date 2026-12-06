using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;

namespace Greenline;

// GPU stability test per VF curve point. The graphics clock is pinned (NVML min = max) to the clock of a chosen
// curve point, so the GPU runs at that point's voltage, and a CUDA kernel (driver API through nvcuda.dll; the PTX
// below is JIT-compiled by the driver, so no CUDA SDK is needed) runs there for a while. Every thread iterates the
// logistic map x = 3.9 * (x - x*x) built from a fused multiply-add, in four chains; the map is chaotic, so a single
// wrong bit anywhere grows into a completely different result within ~50 iterations. Each launch is compared
// bit-for-bit with a CPU reference computed with MathF.FusedMultiplyAdd (the same single rounding as fma.rn.f32),
// so silent arithmetic errors that never crash the GPU are caught too. A driver reset (TDR) shows up as a CUDA
// error, is reported, and the pre-test VF curve, offsets and clock cap are restored. Every launch is a few
// milliseconds, far below the TDR timeout.
//
// Limits this test cannot cover: pure compute never touches the RT/RT-core, tensor or texture units, and the
// laptop power limit means the top of the curve will not hold the pinned clock. An "OK" here does not guarantee
// that a game will not crash; final validation is still a real workload.
public static class GpuStress
{
    internal const int Threads = 256, Unroll = 8, Iters = 1 << 15, MicroIters = 1 << 11; // multiples of Unroll
    internal const float R = 3.9f, SeedScale = 0.5f / 65536;
    internal static readonly float[] Bases = [0.1f, 0.2f, 0.3f, 0.4f];

    const int DefaultSeconds = 30, DefaultStepMv = 50, DefaultChaoticSeconds = 20;

    // Held while a test runs, so a host's periodic re-apply can leave the GPU alone: the test pins clocks and edits the
    // curve on purpose (and restores them itself)
    public const string BusyMutex = @"Global\greenline-stress";

    // Markdown report of every run is appended here (relative to the current directory); null = no report
    public static string? ReportFile { get; set; } = "gpu-stress.md";

    public record Step(int TargetMv, uint TargetMhz, bool Chaotic = false);

    public record Result(Step Step, bool Skipped, string? Fault, int Runs, long Errors, double AvgMhz, uint MinMhz,
                         int MaxMv, uint MaxTempC, double MaxWatts, ulong Reasons, bool Held);

    // What the CLI and the GUI ask for (null range = the whole working range; ChaoticSec = 0 skips the chaotic phase)
    public sealed record Request(int? FromMv, int? ToMv, int Sec, int StepMv, int ChaoticSec = DefaultChaoticSeconds);

    public sealed record Summary(bool Available, bool Aborted, int Passed, int Errored, int Faulted, int Skipped,
                                 string RestoreNote, IReadOnlyList<Result> Results);

    // Progress/result callbacks so the CLI prints and the GUI updates live
    public interface ISink
    {
        void Line(string text);
        void Error(string text);
        void Progress(int index, int total, double fraction); // index 1-based, fraction within the step
        void StepDone(int index, int total, Result result);
        void Finished(Summary summary);
    }

    // CLI entry: <from>-<to> <sec> <step> [<chaotic sec>], confirm, then run with console output
    public static int Run(string[] a, bool yes)
    {
        if (Parse(a, out var req, out var perr))
        {
            Console.Error.WriteLine(perr);
            return 1;
        }
        Console.Write("Run the GPU stress test? The clock cap and the VF curve are restored afterwards. [y/N] ");
        if (!yes && !string.Equals(Console.ReadLine()?.Trim(), "y", StringComparison.OrdinalIgnoreCase))
        {
            Console.WriteLine("Aborted.");
            return 1;
        }
        var s = Execute(req, new ConsoleSink(), CancellationToken.None);
        return s.Available && !s.Aborted && s.Errored == 0 && s.Faulted == 0 && s.Results.Count > 0 ? 0 : 3;
    }

    static bool Parse(string[] a, out Request request, out string? error)
    {
        request = new Request(null, null, DefaultSeconds, DefaultStepMv, DefaultChaoticSeconds);
        error = null;
        int? from = null, to = null, seconds = null, stepMv = null, chaoticSec = null;
        foreach (var t in a)
        {
            if (t.Split('-', StringSplitOptions.RemoveEmptyEntries) is [var s1, var s2] &&
                int.TryParse(s1, out int v1) && int.TryParse(s2, out int v2))
                (from, to) = (v1, v2);
            else if (int.TryParse(t, out int v))
            {
                if (seconds is null)
                    seconds = v;
                else if (stepMv is null)
                    stepMv = v;
                else
                    chaoticSec = v;
            }
            else
            {
                error = $"gpu stress: bad argument \"{t}\".";
                return true;
            }
        }
        int sec = seconds ?? DefaultSeconds, step = stepMv ?? DefaultStepMv, chaotic = chaoticSec ?? DefaultChaoticSeconds;
        if (sec < 1)
        {
            error = "Seconds per step must be at least 1.";
            return true;
        }
        if (step is < 10 or > 200)
        {
            error = "Voltage step must be within 10..200 mV.";
            return true;
        }
        if (chaotic < 0)
        {
            error = "Chaotic phase seconds must be 0 or greater.";
            return true;
        }
        request = new Request(from, to, sec, step, chaotic);
        return false;
    }

    // Shared core: pins the clock to each curve point of the range and checks every launch against the CPU
    // reference. Restores the clock cap and the VF curve at the end and after a reset; never touches the stale
    // NVML global offset.
    public static Summary Execute(Request req, ISink sink, CancellationToken ct)
    {
        var none = new Summary(false, false, 0, 0, 0, 0, "", []);
        using var busy = new Mutex(false, BusyMutex);
        if (Gpu.Read(out var err) is not { } info)
        {
            sink.Error($"GPU unavailable: {err}.");
            return none;
        }
        if (Gpu.ReadCurve(out var cerr) is not var (pts, curMv))
        {
            sink.Error($"VF curve unavailable: {cerr}.");
            return none;
        }
        int lo = req.FromMv ?? Math.Max(600, pts[0].Mv), hi = req.ToMv ?? pts[^1].Mv;
        if (lo < pts[0].Mv || hi > pts[^1].Mv || lo >= hi)
        {
            sink.Error($"Range must be within {pts[0].Mv}..{pts[^1].Mv} mV and not empty.");
            return none;
        }

        // One step per distinct clock of the curve inside the range: the clock pins the GPU to that segment's voltage
        var steps = new List<Step>();
        uint prev = 0;
        bool first = true;
        for (int mv = lo; mv <= hi; mv += req.StepMv)
        {
            uint mhz = (uint)ClockAt(pts, mv);
            if (mhz == 0 || (!first && mhz == prev))
                continue;
            steps.Add(new Step(mv, mhz));
            (prev, first) = (mhz, false);
        }
        if (!first && (uint)ClockAt(pts, hi) != prev)
            steps.Add(new Step(hi, (uint)ClockAt(pts, hi)));
        if (steps.Count == 0)
        {
            sink.Error("No curve points in that range.");
            return none;
        }

        int sec = req.Sec, step = req.StepMv, chaoticSec = Math.Max(0, req.ChaoticSec);
        int steppedCount = steps.Count;

        // Pre-test state to restore: the clock cap and the raw VF control buffer (a driver reset wipes both).
        // The NVML core/memory offsets are deliberately not used: after a per-point curve write NVML keeps a stale
        // value (it keeps reporting the last offset set through NVML), so the only faithful snapshot is Gpu.SaveVf().
        int? savedCap = Gpu.ReadMaxClockLock();
        byte[]? savedVf = Gpu.SaveVf();
        int[] beforeOffsets = pts.Select(p => p.OffsetMhz).ToArray();

        if (chaoticSec > 0)
        {
            uint maxMhz = (uint)ClockAt(pts, hi);
            if (savedCap is { } cap && cap > 0)
                maxMhz = Math.Min(maxMhz, (uint)cap);
            steps.Add(new Step(hi, Math.Max(maxMhz, info.MinSupported), Chaotic: true));
        }

        sink.Line($"GPU stress: {steppedCount} steps ({sec} s each)" +
                  (chaoticSec > 0 ? $" + {chaoticSec} s chaotic load (with CPU Dynamic Boost pulses)" : "") +
                  "; the graphics clock is pinned (min = max) to each");
        sink.Line($"curve point ({lo}..{hi} mV, {step} mV step -> {steppedCount} distinct clocks), every launch (FP32+INT32+FP16+VRAM+D3D11)");
        sink.Line($"is verified against the CPU reference. Now: {curMv} mV / {info.Clock} MHz.");

        var results = new List<Result>();
        var samples = new List<(int Step, Gpu.Sample S)>();
        var gate = new object();
        var cur = new int[1] { -1 };
        var running = new bool[1] { true };
        var monitor = new Thread(() =>
        {
            while (running[0])
            {
                if (Gpu.ReadSample() is { } s)
                    lock (gate)
                        samples.Add((cur[0], s));
                Thread.Sleep(100);
            }
        })
        { IsBackground = true, Name = "gpu-stress-monitor" };
        monitor.Start();

        Engine engine;
        sink.Line("Building the CUDA kernel and the CPU reference...");
        try
        {
            engine = new Engine();
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException or InvalidOperationException)
        {
            running[0] = false;
            monitor.Join(500);
            sink.Error($"CUDA недоступна ({e.Message}). Настройки GPU не менялись.");
            return none;
        }

        // Warm-up before touching anything: if CUDA cannot run at all (destroyed context, launch error) or the very
        // first result already disagrees with the reference, stop here. A first-launch error is not a driver reset
        // during the test, so it must not be treated as one.
        var (warmBad, warmFault) = engine.Iterate();
        if (warmFault is null && warmBad == 0)
            (warmBad, warmFault) = engine.StepVram();
        if (warmFault is null && warmBad == 0)
            (warmBad, warmFault) = engine.StepFp16();
        if (warmFault is not null || warmBad > 0)
        {
            running[0] = false;
            monitor.Join(500);
            engine.Dispose();
            sink.Error(warmFault is not null
                ? $"CUDA недоступна ({warmFault}). Настройки GPU не менялись."
                : $"CUDA self-check failed ({warmBad} mismatches at idle). Настройки GPU не менялись.");
            return none;
        }

        using var d3d = new D3d11Stress();
        if (!d3d.Available)
            sink.Line("D3D11 offscreen renderer unavailable; continuing with CUDA stress only.");

        var report = new StringBuilder();
        report.Append($"\n### Стресс-тест GPU по точкам VF-кривой ({DateTime.Now:yyyy-MM-dd HH:mm}, CUDA-ядро, сверка с эталоном)\n\n");
        report.Append($"`{GpuCli.Prog} stress {lo}-{hi} {sec}` — частота ядра зафиксирована (NVML min = max) на частоте каждой точки\n" +
                      $"кривой в диапазоне {lo}..{hi} мВ (шаг {step} мВ, {steppedCount} различных частот), на каждой точке {sec} с" +
                      (chaoticSec > 0 ? $", затем {chaoticSec} с хаотичной нагрузки (резкие скачки, микро-спайки, переключения частот и паузы до {steps[^1].TargetMhz} МГц)" : "") +
                      ".\nЯдро считает 4 цепочки FP32 (`x = 3.9*(x - x*x)` на FMA) + INT32 (`mad.lo.u32`+`xor`) в 2 CUDA-стримах (без пауз между запусками) и прогоняет VRAM; каждое значение сверяется\n" +
                      "бит-в-бит с эталоном, поэтому «тихие» ошибки арифметики и памяти видны как расхождение. Троттлинг — биты NVML\n" +
                      "(SW power cap / HW slowdown / SW/HW thermal). Столбец «держит» — средняя частота в пределах 3% от заданной.\n\n");
        report.Append("| мВ (цель) | МГц (цель) | ср. МГц | мин. МГц | мВ (факт) | T max, °C | W max | ошибки | троттлинг | держит |\n");
        report.Append("|---|---|---|---|---|---|---|---|---|---|\n");

        int passed = 0, errored = 0, faulted = 0, skipped = 0, recovered = 0;
        bool aborted = false;
        var rng = new Random(0x475055);
        uint lowMhz = steps[0].TargetMhz;
        try
        {
            for (int i = 0; i < steps.Count && !ct.IsCancellationRequested; i++)
            {
                var stepSpec = steps[i];
                int stepSec = stepSpec.Chaotic ? chaoticSec : sec;
                cur[0] = i;
                int rc = stepSpec.Chaotic
                    ? (Gpu.SetMaxClock(stepSpec.TargetMhz, info.MinSupported) is var rcCap && rcCap != 0
                        ? Gpu.SetMaxClock(0, info.MinSupported)
                        : rcCap)
                    : Gpu.LockClock(stepSpec.TargetMhz);
                if (rc != 0)
                {
                    var skip = new Result(stepSpec, true, null, 0, 0, 0, 0, 0, 0, 0, 0, false);
                    results.Add(skip);
                    sink.StepDone(i + 1, steps.Count, skip);
                    skipped++;
                    string mvCol = stepSpec.Chaotic ? "хаос" : stepSpec.TargetMv.ToString();
                    string mhzCol = stepSpec.Chaotic ? $"≤{stepSpec.TargetMhz}" : stepSpec.TargetMhz.ToString();
                    report.Append($"| {mvCol} | {mhzCol} | — | — | — | — | — | — | не поддержано | — |\n");
                    continue;
                }

                if (!stepSpec.Chaotic)
                    Thread.Sleep(400); // let the clock and the rail settle
                long errors = 0;
                string? fault = null;
                int runs = 0;
                var sw = Stopwatch.StartNew();
                var lastReport = TimeSpan.Zero;

                void ReportTick()
                {
                    if (sw.Elapsed - lastReport >= TimeSpan.FromMilliseconds(100))
                    {
                        lastReport = sw.Elapsed;
                        sink.Progress(i + 1, steps.Count, Math.Min(1, sw.Elapsed.TotalSeconds / stepSec));
                    }
                }

                bool RunLaunch(int? blocks = null, int? iters = null)
                {
                    var (bad, f) = engine.Iterate(blocks, iters);
                    runs++;
                    if (f is not null)
                    {
                        fault = f;
                        return false;
                    }
                    errors += bad;
                    if (bad > 0)
                        return false; // deterministic: same inputs would fail the next launch too
                    ReportTick();
                    return true;
                }

                bool RunExtraChecks(int d3dW, int d3dH)
                {
                    var (vbad, vf) = engine.StepVram();
                    runs++;
                    if (vf is not null) { fault = vf; return false; }
                    errors += vbad;
                    if (vbad > 0) return false;

                    var (fbad, ff) = engine.StepFp16();
                    runs++;
                    if (ff is not null) { fault = ff; return false; }
                    errors += fbad;
                    if (fbad > 0) return false;

                    if (d3d.Step(d3dW, d3dH) is { } df) { fault = df; return false; }
                    return true;
                }

                if (stepSpec.Chaotic)
                {
                    // Pulsed CPU load in background to trigger Dynamic Boost power-limit shifts on laptops
                    var cpuPulseActive = new bool[1] { true };
                    var cpuPulse = new Thread(() =>
                    {
                        var crng = new Random(0x435055);
                        while (cpuPulseActive[0] && !ct.IsCancellationRequested)
                        {
                            int burstMs = crng.Next(20, 55);
                            var csw = Stopwatch.StartNew();
                            Parallel.For(0, Environment.ProcessorCount, _ =>
                            {
                                float x = 0.37f;
                                while (csw.ElapsedMilliseconds < burstMs && cpuPulseActive[0])
                                    for (int k = 0; k < 4096; k++)
                                        x = MathF.FusedMultiplyAdd(-x, x, x) * 3.9f;
                                GC.KeepAlive(x);
                            });
                            if (!cpuPulseActive[0] || ct.IsCancellationRequested) break;
                            Thread.Sleep(crng.Next(30, 90));
                        }
                    }) { IsBackground = true, Name = "cpu-dynamic-boost-pulse" };
                    cpuPulse.Start();
                    try
                    {
                        while (sw.Elapsed.TotalSeconds < stepSec && !ct.IsCancellationRequested && fault is null && errors == 0)
                        {
                            int mode = rng.Next(5);
                            if (mode == 4 && lowMhz < stepSpec.TargetMhz)
                            {
                                // Explicit low->high VF jump under load
                                Gpu.LockClock(lowMhz);
                                Thread.Sleep(rng.Next(20, 60));
                                ReportTick();
                                if (sw.Elapsed.TotalSeconds >= stepSec || ct.IsCancellationRequested)
                                    break;
                                Gpu.SetMaxClock(stepSpec.TargetMhz, info.MinSupported);
                            }
                            else
                            {
                                int pauseMs = mode switch
                                {
                                    0 => rng.Next(25, 110), // deep idle drop before a full spike
                                    1 => rng.Next(5, 30),   // short dip before a micro-spike
                                    2 => rng.Next(0, 12),   // rapid partial-load oscillation
                                    _ => 0,
                                };
                                if (pauseMs > 0)
                                {
                                    Thread.Sleep(pauseMs);
                                    ReportTick();
                                    if (sw.Elapsed.TotalSeconds >= stepSec || ct.IsCancellationRequested)
                                        break;
                                }
                            }
                            int burst = mode switch
                            {
                                0 => rng.Next(1, 7),
                                1 => rng.Next(1, 4),
                                2 => rng.Next(1, 5),
                                3 => rng.Next(5, 13),
                                _ => rng.Next(3, 8),
                            };
                            int blocks = mode switch
                            {
                                0 or 1 or 4 => engine.MaxBlocks,
                                2 => Math.Max(1, engine.MaxBlocks * rng.Next(10, 86) / 100),
                                _ => Math.Max(1, engine.MaxBlocks * rng.Next(75, 101) / 100),
                            };
                            int? iters = mode == 1 ? MicroIters : null;
                            for (int b = 0; b < burst && sw.Elapsed.TotalSeconds < stepSec && !ct.IsCancellationRequested; b++)
                                if (!RunLaunch(blocks, iters))
                                    break;
                            if (fault is null && errors == 0 && (mode == 0 || mode == 4) &&
                                sw.Elapsed.TotalSeconds < stepSec && !ct.IsCancellationRequested)
                            {
                                int dim = rng.Next(256, 1025);
                                if (!RunExtraChecks(dim, dim))
                                    break;
                            }
                            if (mode == 3 && fault is null && errors == 0 && sw.Elapsed.TotalSeconds < stepSec && !ct.IsCancellationRequested)
                            {
                                Thread.Sleep(rng.Next(20, 80)); // sudden drop after sustained burst
                                ReportTick();
                            }
                        }
                    }
                    finally
                    {
                        cpuPulseActive[0] = false;
                        cpuPulse.Join(500);
                    }
                }
                else
                {
                    // 2-stream pipelined execution: next batch runs on GPU while previous batch is verified on CPU
                    int slot = 0;
                    if (engine.Enqueue(slot, engine.MaxBlocks, Iters) is { } ef0)
                        fault = ef0;
                    else
                    {
                        while (sw.Elapsed.TotalSeconds < stepSec && !ct.IsCancellationRequested)
                        {
                            int next = slot ^ 1;
                            if (engine.Enqueue(next, engine.MaxBlocks, Iters) is { } ef)
                            {
                                fault = ef;
                                break;
                            }
                            var (bad, cf) = engine.Collect(slot, engine.MaxBlocks, Iters);
                            runs++;
                            if (cf is not null) { fault = cf; break; }
                            errors += bad;
                            if (bad > 0) break;
                            slot = next;
                            if (runs % 8 == 0)
                            {
                                // Drain the in-flight stream before running extra checks that reuse stream 0 / _ioutDev[0]
                                var (dbad, dcf) = engine.Collect(slot, engine.MaxBlocks, Iters);
                                runs++;
                                if (dcf is not null) { fault = dcf; break; }
                                errors += dbad;
                                if (dbad > 0) break;
                                if (!RunExtraChecks(1024, 1024))
                                    break;
                                if (sw.Elapsed.TotalSeconds < stepSec && !ct.IsCancellationRequested)
                                {
                                    if (engine.Enqueue(slot, engine.MaxBlocks, Iters) is { } ef2)
                                    {
                                        fault = ef2;
                                        break;
                                    }
                                }
                                else
                                {
                                    slot = -1; // already drained
                                    break;
                                }
                            }
                            ReportTick();
                        }
                        if (slot >= 0 && fault is null && errors == 0)
                        {
                            var (bad, cf) = engine.Collect(slot, engine.MaxBlocks, Iters);
                            runs++;
                            if (cf is not null) fault = cf;
                            else errors += bad;
                        }
                    }
                }
                sw.Stop();

                List<Gpu.Sample> ss;
                lock (gate)
                    ss = samples.Where(x => x.Step == i && x.S.Mhz > 0).Select(x => x.S).ToList();
                double avg = ss.Count == 0 ? 0 : ss.Average(s => (double)s.Mhz);
                uint minMhz = ss.Count == 0 ? 0 : ss.Min(s => s.Mhz);
                int maxMv = ss.Count == 0 ? 0 : ss.Max(s => s.Mv);
                uint maxT = ss.Count == 0 ? 0 : ss.Max(s => s.TempC);
                double maxW = ss.Count == 0 ? 0 : ss.Max(s => s.Watts);
                ulong reasons = ss.Aggregate(0UL, (acc, s) => acc | s.Reasons);
                bool held = stepSpec.Chaotic ? (fault is null && errors == 0) : avg >= stepSpec.TargetMhz * 0.97;

                var result = new Result(stepSpec, false, fault, runs, errors, avg, minMhz, maxMv, maxT, maxW, reasons, held);
                results.Add(result);
                sink.Progress(i + 1, steps.Count, 1);
                sink.StepDone(i + 1, steps.Count, result);
                string mvLabel = stepSpec.Chaotic ? "хаос" : stepSpec.TargetMv.ToString();
                string mhzLabel = stepSpec.Chaotic ? $"≤{stepSpec.TargetMhz}" : stepSpec.TargetMhz.ToString();
                string heldLabel = stepSpec.Chaotic ? (fault is null && errors == 0 ? "да" : "нет") : (held ? "да" : "нет");
                report.Append($"| {mvLabel} | {mhzLabel} | {avg:0} | {minMhz} | {maxMv} | {maxT} | " +
                              $"{maxW:0.0} | {errors} | {ThrottleText(reasons)} | {heldLabel} |\n");

                if (fault is not null)
                {
                    faulted++;
                    report.Append($"| ^ | | | | | | | | | сброс драйвера: {fault} |\n");
                    sink.Line("  driver reset: restoring the VF curve and rebuilding the CUDA context...");
                    Gpu.ResetHandles();
                    if (savedVf is not null)
                        Gpu.RestoreVf(savedVf);
                    if (stepSpec.Chaotic)
                        Gpu.SetMaxClock(stepSpec.TargetMhz, info.MinSupported);
                    else
                        Gpu.LockClock(stepSpec.TargetMhz);
                    if (engine.TryRecover())
                    {
                        d3d.TryRecover();
                        recovered++;
                        sink.Line("  recovered, continuing.");
                    }
                    else
                    {
                        sink.Error("  recovery failed; stopping.");
                        aborted = true;
                        break;
                    }
                }
                else if (errors > 0)
                {
                    errored++;
                }
                else
                {
                    passed++;
                }
            }
            if (ct.IsCancellationRequested)
                aborted = true;
        }
        finally
        {
            running[0] = false;
            monitor.Join(500);
            Gpu.SetMaxClock(savedCap is { } c ? (uint)c : 0, info.MinSupported);
            if (savedVf is not null)
                Gpu.RestoreVf(savedVf);
            engine.Dispose();
        }

        // Verify the curve came back: compare per-point offsets before and after, and shout if they differ
        string restoreNote;
        if (Gpu.ReadCurve(out var aerr) is var (afterPts, _))
        {
            int changed = Math.Abs(beforeOffsets.Length - afterPts.Count);
            for (int i = 0; i < Math.Min(beforeOffsets.Length, afterPts.Count); i++)
                if (afterPts[i].OffsetMhz != beforeOffsets[i])
                    changed++;
            restoreNote = changed == 0
                ? $"VF curve restored from the saved buffer ({beforeOffsets.Length} point offsets unchanged)."
                : $"!!! КРИВАЯ ИЗМЕНИЛАСЬ: {changed} из {beforeOffsets.Length} offset'ов точек отличаются до/после — " +
                  $"перепримените вашу кривую ({GpuCli.Prog} curve set ... / GUI) !!!";
        }
        else
        {
            restoreNote = $"!!! кривую не удалось перечитать после теста ({aerr}) — проверьте настройки вручную !!!";
        }

        int back = Gpu.ReadMaxClockLock() ?? 0;
        sink.Line("");
        sink.Line($"Done: {passed} ok, {errored} with errors, {faulted} driver resets" +
                  (skipped > 0 ? $", {skipped} skipped" : "") + (aborted ? " (aborted)" : "") + ".");
        sink.Line($"Clock cap restored: {(savedCap is { } sc ? $"{sc} MHz" : "removed")} (now {back} MHz)" +
                  (recovered > 0 ? $"; re-applied settings after {recovered} reset(s)." : "."));
        if (restoreNote.StartsWith("!!!"))
            sink.Error(restoreNote);
        else
            sink.Line(restoreNote);

        report.Append($"\nИтог: {passed} ok, {errored} с ошибками, {faulted} со сбросом драйвера" +
                      (skipped > 0 ? $", {skipped} пропущено" : "") + ".\n");
        report.Append(restoreNote.StartsWith("!!!") ? $"\n**{restoreNote}**\n" : $"Восстановление кривой: {restoreNote}\n");
        if (AppendReport(report.ToString()) is { } note)
            sink.Line(note);

        var summary = new Summary(true, aborted, passed, errored, faulted, skipped, restoreNote, results);
        sink.Finished(summary);
        return summary;
    }

    // One console line per step (also used as the GUI status line)
    public static string StepLine(int index, int total, Result r)
    {
        var s = r.Step;
        string target = s.Chaotic ? $"chaotic <= {s.TargetMhz,4} MHz" : $"{s.TargetMv,4} mV -> {s.TargetMhz,4} MHz";
        if (r.Skipped)
            return $"[{index,2}/{total}] {target}: clock not supported, skipped";
        string status = r.Fault is not null ? $"СБОЙ ДРАЙВЕРА ({r.Fault})"
            : r.Errors > 0 ? $"ОШИБКИ: {r.Errors}"
            : s.Chaotic || r.Held ? "ok" : "частота не держится";
        return $"[{index,2}/{total}] {target}: " +
               $"avg {r.AvgMhz:0} / min {r.MinMhz} MHz @ {r.MaxMv} mV, {r.MaxTempC} °C, {r.MaxWatts:0.0} W, " +
               $"err {r.Errors}, {ThrottleText(r.Reasons)}, {status}";
    }

    // Console sink for the CLI
    sealed class ConsoleSink : ISink
    {
        public void Line(string text) => Console.WriteLine(text);
        public void Error(string text) => Console.Error.WriteLine(text);
        public void Progress(int index, int total, double fraction) { }
        public void StepDone(int index, int total, Result result) => Console.WriteLine(StepLine(index, total, result));
        public void Finished(Summary summary) { }
    }

    // Effective clock of the curve at a voltage (step function, points are sorted by voltage)
    static int ClockAt(List<Gpu.VfPoint> pts, int mv)
    {
        int mhz = pts.Count > 0 ? pts[0].Mhz : 0;
        foreach (var p in pts)
        {
            if (p.Mv > mv)
                break;
            mhz = p.Mhz;
        }
        return mhz;
    }

    // nvmlDeviceGetCurrentClocksThrottleReasons bits
    public static string ThrottleText(ulong r)
    {
        var names = new List<string>();
        foreach (var (bit, name) in new (ulong, string)[]
                 {
                     (0x1, "IDLE"), (0x4, "SW power"), (0x8, "HW slowdown"), (0x10, "sync boost"),
                     (0x20, "SW thermal"), (0x40, "HW thermal"), (0x80, "power brake"),
                 })
            if ((r & bit) != 0)
                names.Add(name);
        return names.Count == 0 ? "-" : string.Join("+", names);
    }

    static string? AppendReport(string text)
    {
        if (ReportFile is null)
            return null;
        var path = Path.GetFullPath(ReportFile);
        try
        {
            File.AppendAllText(path, text);
            return $"Log appended to {path}.";
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return $"Could not append to {path}: {e.Message}";
        }
    }

    // PTX source for the stress kernels:
    // - stress: 4 FP32 logistic-map chains (fma.rn.f32 + mul.rn.f32) + 1 INT32 LCG/XOR chain (mad.lo.u32 + xor)
    // - vram_init / vram_step: strided 32-bit pattern fill & read-verify-write across a large VRAM buffer
    internal static string Ptx(string version, string target, bool includeFp16 = false)
    {
        string rf = $"0f{BitConverter.SingleToInt32Bits(R):X8}";
        var sb = new StringBuilder();
        sb.Append($".version {version}\n.target {target}\n.address_size 64\n\n");
        sb.Append(".visible .entry stress(.param .u64 p_in, .param .u64 p_out, .param .u64 p_iout, .param .u32 p_iters)\n{\n");
        sb.Append("  .reg .pred %p<2>;\n");
        sb.Append("  .reg .b32  %r<9>;\n");
        sb.Append("  .reg .b64  %rd<7>;\n");
        sb.Append("  .reg .f32  %x<4>;\n");
        sb.Append("  .reg .f32  %n<4>;\n");
        sb.Append("  ld.param.u64 %rd1, [p_in];\n");
        sb.Append("  ld.param.u64 %rd2, [p_out];\n");
        sb.Append("  ld.param.u64 %rd6, [p_iout];\n");
        sb.Append("  ld.param.u32 %r1, [p_iters];\n");
        sb.Append("  mov.u32 %r6, %r1;\n");
        sb.Append("  mov.u32 %r2, %ntid.x;\n");
        sb.Append("  mov.u32 %r3, %ctaid.x;\n");
        sb.Append("  mov.u32 %r4, %tid.x;\n");
        sb.Append("  mad.lo.u32 %r5, %r3, %r2, %r4;\n");
        sb.Append("  mad.lo.u32 %r7, %r5, 2654435761, 1;\n");
        sb.Append("  cvt.u64.u32 %rd0, %r5;\n");
        sb.Append("  shl.b64 %rd3, %rd0, 4;\n");
        sb.Append("  add.u64 %rd4, %rd1, %rd3;\n");
        sb.Append("  ld.global.f32 %x0, [%rd4+0];\n");
        sb.Append("  ld.global.f32 %x1, [%rd4+4];\n");
        sb.Append("  ld.global.f32 %x2, [%rd4+8];\n");
        sb.Append("  ld.global.f32 %x3, [%rd4+12];\n");
        sb.Append("$L_loop:\n");
        for (int u = 0; u < Unroll; u++)
        {
            for (int k = 0; k < 4; k++)
            {
                sb.Append($"  neg.f32 %n{k}, %x{k};\n");
                sb.Append($"  fma.rn.f32 %x{k}, %n{k}, %x{k}, %x{k};\n");
                sb.Append($"  mul.rn.f32 %x{k}, %x{k}, {rf};\n");
            }
            sb.Append("  mad.lo.u32 %r7, %r7, 1664525, 1013904223;\n");
            sb.Append("  shr.u32 %r8, %r7, 16;\n");
            sb.Append("  xor.b32 %r7, %r7, %r8;\n");
        }
        sb.Append($"  sub.u32 %r6, %r6, {Unroll};\n");
        sb.Append("  setp.ne.u32 %p0, %r6, 0;\n");
        sb.Append("  @%p0 bra $L_loop;\n");
        sb.Append("  add.u64 %rd5, %rd2, %rd3;\n");
        sb.Append("  st.global.f32 [%rd5+0], %x0;\n");
        sb.Append("  st.global.f32 [%rd5+4], %x1;\n");
        sb.Append("  st.global.f32 [%rd5+8], %x2;\n");
        sb.Append("  st.global.f32 [%rd5+12], %x3;\n");
        sb.Append("  shl.b64 %rd0, %rd0, 2;\n");
        sb.Append("  add.u64 %rd6, %rd6, %rd0;\n");
        sb.Append("  st.global.u32 [%rd6], %r7;\n");
        sb.Append("  ret;\n}\n\n");

        sb.Append(".visible .entry vram_init(.param .u64 p_buf, .param .u32 p_words)\n{\n");
        sb.Append("  .reg .pred %p<2>;\n");
        sb.Append("  .reg .b32  %r<8>;\n");
        sb.Append("  .reg .b64  %rd<4>;\n");
        sb.Append("  ld.param.u64 %rd1, [p_buf];\n");
        sb.Append("  ld.param.u32 %r1, [p_words];\n");
        sb.Append("  mov.u32 %r2, %ntid.x;\n");
        sb.Append("  mov.u32 %r3, %ctaid.x;\n");
        sb.Append("  mov.u32 %r4, %tid.x;\n");
        sb.Append("  mov.u32 %r5, %nctaid.x;\n");
        sb.Append("  mad.lo.u32 %r6, %r3, %r2, %r4;\n");
        sb.Append("  mul.lo.u32 %r5, %r5, %r2;\n");
        sb.Append("$L_vi:\n");
        sb.Append("  setp.ge.u32 %p0, %r6, %r1;\n");
        sb.Append("  @%p0 bra $L_vi_end;\n");
        sb.Append("  mul.lo.u32 %r7, %r6, 2654435761;\n");
        sb.Append("  cvt.u64.u32 %rd2, %r6;\n");
        sb.Append("  shl.b64 %rd2, %rd2, 2;\n");
        sb.Append("  add.u64 %rd3, %rd1, %rd2;\n");
        sb.Append("  st.global.u32 [%rd3], %r7;\n");
        sb.Append("  add.u32 %r6, %r6, %r5;\n");
        sb.Append("  bra $L_vi;\n");
        sb.Append("$L_vi_end:\n  ret;\n}\n\n");

        sb.Append(".visible .entry vram_step(.param .u64 p_buf, .param .u32 p_words, .param .u32 p_prev, .param .u32 p_next, .param .u64 p_err)\n{\n");
        sb.Append("  .reg .pred %p<3>;\n");
        sb.Append("  .reg .b32  %r<12>;\n");
        sb.Append("  .reg .b64  %rd<5>;\n");
        sb.Append("  ld.param.u64 %rd1, [p_buf];\n");
        sb.Append("  ld.param.u32 %r1, [p_words];\n");
        sb.Append("  ld.param.u32 %r8, [p_prev];\n");
        sb.Append("  ld.param.u32 %r9, [p_next];\n");
        sb.Append("  ld.param.u64 %rd4, [p_err];\n");
        sb.Append("  mov.u32 %r2, %ntid.x;\n");
        sb.Append("  mov.u32 %r3, %ctaid.x;\n");
        sb.Append("  mov.u32 %r4, %tid.x;\n");
        sb.Append("  mov.u32 %r5, %nctaid.x;\n");
        sb.Append("  mad.lo.u32 %r6, %r3, %r2, %r4;\n");
        sb.Append("  mul.lo.u32 %r5, %r5, %r2;\n");
        sb.Append("$L_vs:\n");
        sb.Append("  setp.ge.u32 %p0, %r6, %r1;\n");
        sb.Append("  @%p0 bra $L_vs_end;\n");
        sb.Append("  mul.lo.u32 %r7, %r6, 2654435761;\n");
        sb.Append("  cvt.u64.u32 %rd2, %r6;\n");
        sb.Append("  shl.b64 %rd2, %rd2, 2;\n");
        sb.Append("  add.u64 %rd3, %rd1, %rd2;\n");
        sb.Append("  ld.global.u32 %r10, [%rd3];\n");
        sb.Append("  xor.b32 %r11, %r7, %r8;\n");
        sb.Append("  setp.ne.u32 %p1, %r10, %r11;\n");
        sb.Append("  @%p1 atom.global.add.u32 %r11, [%rd4], 1;\n");
        sb.Append("  xor.b32 %r11, %r7, %r9;\n");
        sb.Append("  st.global.u32 [%rd3], %r11;\n");
        sb.Append("  add.u32 %r6, %r6, %r5;\n");
        sb.Append("  bra $L_vs;\n");
        sb.Append("$L_vs_end:\n  ret;\n}\n");
        if (includeFp16)
        {
            // Exact period-2 oscillation in IEEE 754 binary16x2: (0.25, 0.5) * (-1, -1) + (1.5, 1.5) -> (1.25, 1.0) -> (0.25, 0.5)
            sb.Append("\n.visible .entry fp16_stress(.param .u64 p_out, .param .u32 p_iters)\n{\n");
            sb.Append("  .reg .pred %p<2>;\n");
            sb.Append("  .reg .b32  %r<12>;\n");
            sb.Append("  .reg .b64  %rd<4>;\n");
            sb.Append("  ld.param.u64 %rd1, [p_out];\n");
            sb.Append("  ld.param.u32 %r1, [p_iters];\n");
            sb.Append("  mov.u32 %r2, %ntid.x;\n");
            sb.Append("  mov.u32 %r3, %ctaid.x;\n");
            sb.Append("  mov.u32 %r4, %tid.x;\n");
            sb.Append("  mad.lo.u32 %r5, %r3, %r2, %r4;\n");
            sb.Append("  mov.b32 %r7, 0x38003400;\n");
            sb.Append("  mov.b32 %r8, 0xBC00BC00;\n");
            sb.Append("  mov.b32 %r9, 0x3E003E00;\n");
            sb.Append("  mov.u32 %r6, %r1;\n");
            sb.Append("$L_fp16:\n");
            for (int u = 0; u < Unroll; u++)
                sb.Append("  fma.rn.f16x2 %r7, %r7, %r8, %r9;\n");
            sb.Append($"  sub.u32 %r6, %r6, {Unroll};\n");
            sb.Append("  setp.ne.u32 %p0, %r6, 0;\n");
            sb.Append("  @%p0 bra $L_fp16;\n");
            sb.Append("  cvt.u64.u32 %rd2, %r5;\n");
            sb.Append("  shl.b64 %rd2, %rd2, 2;\n");
            sb.Append("  add.u64 %rd3, %rd1, %rd2;\n");
            sb.Append("  st.global.u32 [%rd3], %r7;\n");
            sb.Append("  ret;\n}\n");
        }
        return sb.ToString();
    }
}

// Resolves CUDA driver API entry points from nvcuda.dll by their exact export name. The plain and _v2 symbols are
// NOT interchangeable: cuMemAlloc_v2 works while the plain cuMemAlloc fails with 201, and this driver's
// cuCtxSynchronize_v2 always returns 709 (CUDA_ERROR_CONTEXT_IS_DESTROYED) while the plain cuCtxSynchronize works,
// so each call site names the exact symbol it needs.
static class Cu
{
    static readonly IntPtr Lib = Load();

    static IntPtr Load()
    {
        if (NativeLibrary.TryLoad("nvcuda.dll", typeof(GpuStress).Assembly, DllImportSearchPath.System32, out var h))
            return h;
        if (NativeLibrary.TryLoad("nvcuda.dll", out h))
            return h;
        throw new DllNotFoundException("nvcuda.dll not found (no NVIDIA driver)");
    }

    public static T Fn<T>(string name) where T : Delegate =>
        NativeLibrary.TryGetExport(Lib, name, out var p)
            ? Marshal.GetDelegateForFunctionPointer<T>(p)
            : throw new EntryPointNotFoundException($"nvcuda.dll: {name} not found");

    // First existing name, for symbols whose spelling differs between driver versions
    public static T FnAny<T>(params string[] names) where T : Delegate
    {
        foreach (var n in names)
            if (NativeLibrary.TryGetExport(Lib, n, out var p))
                return Marshal.GetDelegateForFunctionPointer<T>(p);
        throw new EntryPointNotFoundException($"nvcuda.dll: {string.Join("/", names)} not found");
    }
}

// One CUDA context, the JIT-compiled stress kernel and its buffers. The host-side seeds and CPU reference are built
// once and survive a driver reset; only the device side is recreated by TryRecover.
sealed class Engine : IDisposable
{
    delegate int D_Init(uint flags);
    delegate int D_DeviceGet(out int dev, int ordinal);
    delegate int D_Attr(out int value, int attrib, int dev);
    delegate int D_PrimaryRetain(out IntPtr ctx, int dev);
    delegate int D_PrimaryRelease(int dev);
    delegate int D_PrimaryReset(int dev);
    delegate int D_Push(IntPtr ctx);
    delegate int D_Pop(out IntPtr ctx);
    delegate int D_ModuleLoad(out IntPtr module, IntPtr image, uint n, IntPtr options, IntPtr values);
    delegate int D_ModuleGetFn(out IntPtr fn, IntPtr module, IntPtr name);
    delegate int D_MemAlloc(out ulong ptr, UIntPtr size);
    delegate int D_MemFree(ulong ptr);
    delegate int D_MemInfo(out UIntPtr free, out UIntPtr total);
    delegate int D_HtoD(ulong dst, IntPtr src, UIntPtr size);
    delegate int D_DtoH(IntPtr dst, ulong src, UIntPtr size);
    delegate int D_DtoHAsync(IntPtr dst, ulong src, UIntPtr size, IntPtr stream);
    delegate int D_StreamCreate(out IntPtr stream, uint flags);
    delegate int D_StreamDestroy(IntPtr stream);
    delegate int D_StreamSync(IntPtr stream);
    delegate int D_Launch(IntPtr fn, uint gx, uint gy, uint gz, uint bx, uint by, uint bz, uint shared, IntPtr stream,
                          IntPtr parameters, IntPtr extra);
    delegate int D_ErrName(int rc, out IntPtr str);

    // Exact ABI per call (see Cu): _v2 memory calls and async DtoH on explicit streams
    static readonly D_Init _init = Cu.Fn<D_Init>("cuInit");
    static readonly D_DeviceGet _deviceGet = Cu.Fn<D_DeviceGet>("cuDeviceGet");
    static readonly D_Attr _attr = Cu.Fn<D_Attr>("cuDeviceGetAttribute");
    static readonly D_PrimaryRetain _retain = Cu.Fn<D_PrimaryRetain>("cuDevicePrimaryCtxRetain");
    static readonly D_PrimaryRelease _release = Cu.FnAny<D_PrimaryRelease>("cuDevicePrimaryCtxRelease", "cuDevicePrimaryCtxRelease_v2");
    static readonly D_PrimaryReset _reset = Cu.Fn<D_PrimaryReset>("cuDevicePrimaryCtxReset");
    static readonly D_Push _push = Cu.Fn<D_Push>("cuCtxPushCurrent");
    static readonly D_Pop _pop = Cu.Fn<D_Pop>("cuCtxPopCurrent");
    static readonly D_ModuleLoad _moduleLoad = Cu.Fn<D_ModuleLoad>("cuModuleLoadDataEx");
    static readonly D_ModuleGetFn _moduleGetFn = Cu.Fn<D_ModuleGetFn>("cuModuleGetFunction");
    static readonly D_MemAlloc _memAlloc = Cu.Fn<D_MemAlloc>("cuMemAlloc_v2");
    static readonly D_MemFree _memFree = Cu.Fn<D_MemFree>("cuMemFree_v2");
    static readonly D_MemInfo _memInfo = Cu.FnAny<D_MemInfo>("cuMemGetInfo_v2", "cuMemGetInfo");
    static readonly D_HtoD _htoD = Cu.Fn<D_HtoD>("cuMemcpyHtoD_v2");
    static readonly D_DtoH _dtoH = Cu.Fn<D_DtoH>("cuMemcpyDtoH_v2");
    static readonly D_DtoHAsync _dtoHAsync = Cu.Fn<D_DtoHAsync>("cuMemcpyDtoHAsync_v2");
    static readonly D_StreamCreate _streamCreate = Cu.Fn<D_StreamCreate>("cuStreamCreate");
    static readonly D_StreamDestroy _streamDestroy = Cu.FnAny<D_StreamDestroy>("cuStreamDestroy_v2", "cuStreamDestroy");
    static readonly D_StreamSync _streamSync = Cu.Fn<D_StreamSync>("cuStreamSynchronize");
    static readonly D_Launch _launch = Cu.Fn<D_Launch>("cuLaunchKernel");
    static readonly D_ErrName _errName = Cu.Fn<D_ErrName>("cuGetErrorName");

    readonly int _device, _blocks, _threads, _smVer;
    readonly string _cc;
    readonly float[] _seeds, _reference, _microRef;
    readonly uint[] _ireference, _microIRef;
    readonly float[][] _hostOut = new float[2][];
    readonly uint[][] _hostIOut = new uint[2][];
    readonly GCHandle[] _hOut = new GCHandle[2], _hIOut = new GCHandle[2];
    readonly uint[] _vramErrHost = new uint[1];
    readonly GCHandle _hErr;
    readonly ulong _bytes, _ibytes;
    IntPtr _ctx, _module, _fn, _fnVramInit, _fnVramStep, _fnFp16;
    readonly IntPtr[] _streams = new IntPtr[2], _paramBuf = new IntPtr[2];
    IntPtr _vramParamBuf;
    ulong _inDev, _vramDev, _vramErrDev;
    readonly ulong[] _outDev = new ulong[2], _ioutDev = new ulong[2];
    uint _vramWords, _vramStep;

    public Engine()
    {
        Check(_init(0), "cuInit");
        Check(_deviceGet(out int device, 0), "cuDeviceGet");
        _device = device;
        _attr(out int sm, 16, _device);        // CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
        _attr(out int maxT, 39, _device);      // CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR
        _attr(out int major, 75, _device);     // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR
        _attr(out int minor, 76, _device);     // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR
        _blocks = Math.Max(1, sm * Math.Max(1, maxT / GpuStress.Threads));
        _smVer = major * 10 + minor;
        _cc = $"sm_{major}{minor}";

        _threads = _blocks * GpuStress.Threads;
        _bytes = (ulong)_threads * 4 * 4;
        _ibytes = (ulong)_threads * 4;
        _seeds = new float[_threads * 4];
        for (int gid = 0; gid < _threads; gid++)
            for (int k = 0; k < 4; k++)
                _seeds[gid * 4 + k] = GpuStress.Bases[k] + (gid & 0xFFFF) * GpuStress.SeedScale;
        _reference = new float[_seeds.Length];
        _microRef = new float[_seeds.Length];
        _ireference = new uint[_threads];
        _microIRef = new uint[_threads];
        for (int s = 0; s < 2; s++)
        {
            _hostOut[s] = new float[_seeds.Length];
            _hostIOut[s] = new uint[_threads];
            _hOut[s] = GCHandle.Alloc(_hostOut[s], GCHandleType.Pinned);
            _hIOut[s] = GCHandle.Alloc(_hostIOut[s], GCHandleType.Pinned);
        }
        _hErr = GCHandle.Alloc(_vramErrHost, GCHandleType.Pinned);

        var seeds = _seeds;
        var reference = _reference;
        var microRef = _microRef;
        var iref = _ireference;
        var microIref = _microIRef;
        Parallel.For(0, _threads, gid =>
        {
            int b = gid * 4;
            float x0 = seeds[b], x1 = seeds[b + 1], x2 = seeds[b + 2], x3 = seeds[b + 3];
            uint u = unchecked((uint)gid * 2654435761u + 1u);
            for (int n = 1; n <= GpuStress.Iters; n++)
            {
                x0 = MathF.FusedMultiplyAdd(-x0, x0, x0) * GpuStress.R;
                x1 = MathF.FusedMultiplyAdd(-x1, x1, x1) * GpuStress.R;
                x2 = MathF.FusedMultiplyAdd(-x2, x2, x2) * GpuStress.R;
                x3 = MathF.FusedMultiplyAdd(-x3, x3, x3) * GpuStress.R;
                u = unchecked(u * 1664525u + 1013904223u);
                u ^= u >> 16;
                if (n == GpuStress.MicroIters)
                {
                    microRef[b] = x0; microRef[b + 1] = x1; microRef[b + 2] = x2; microRef[b + 3] = x3;
                    microIref[gid] = u;
                }
            }
            reference[b] = x0; reference[b + 1] = x1; reference[b + 2] = x2; reference[b + 3] = x3;
            iref[gid] = u;
        });
        Setup();
    }

    void Setup()
    {
        // The primary context pushed current on this thread (the sequence the CUDA runtime and ffmpeg use)
        Check(_retain(out _ctx, _device), "cuDevicePrimaryCtxRetain");
        Check(_push(_ctx), "cuCtxPushCurrent");
        LoadModule();
        Check(_memAlloc(out _inDev, (UIntPtr)_bytes), "cuMemAlloc(in)");
        for (int s = 0; s < 2; s++)
        {
            Check(_streamCreate(out _streams[s], 0), "cuStreamCreate");
            Check(_memAlloc(out _outDev[s], (UIntPtr)_bytes), "cuMemAlloc(out)");
            Check(_memAlloc(out _ioutDev[s], (UIntPtr)_ibytes), "cuMemAlloc(iout)");
            _paramBuf[s] = Marshal.AllocHGlobal(32 + IntPtr.Size * 4);
        }
        var h = GCHandle.Alloc(_seeds, GCHandleType.Pinned);
        try
        {
            Check(_htoD(_inDev, h.AddrOfPinnedObject(), (UIntPtr)_bytes), "cuMemcpyHtoD");
        }
        finally
        {
            h.Free();
        }
        SetupVram();
    }

    void SetupVram()
    {
        _vramWords = 0;
        _vramStep = 0;
        if (_memInfo(out var free, out _) != 0)
            return;
        ulong targetBytes = Math.Min(256UL << 20, (ulong)free / 4);
        if (targetBytes < 16UL << 20)
            return;
        uint words = (uint)(targetBytes / 4);
        if (_memAlloc(out _vramDev, (UIntPtr)((ulong)words * 4)) != 0)
            return;
        if (_memAlloc(out _vramErrDev, 4) != 0)
        {
            _memFree(_vramDev);
            _vramDev = 0;
            return;
        }
        _vramWords = words;
        _vramParamBuf = Marshal.AllocHGlobal(32 + IntPtr.Size * 5);
        // Initialize VRAM buffer on GPU
        IntPtr pBuf = _vramParamBuf, pWords = _vramParamBuf + 8, argv = _vramParamBuf + 32;
        Marshal.WriteInt64(pBuf, (long)_vramDev);
        Marshal.WriteInt32(pWords, (int)_vramWords);
        Marshal.WriteIntPtr(argv, 0, pBuf);
        Marshal.WriteIntPtr(argv, IntPtr.Size, pWords);
        Check(_launch(_fnVramInit, (uint)_blocks, 1, 1, GpuStress.Threads, 1, 1, 0, _streams[0], argv, IntPtr.Zero), "vram_init");
        Check(_streamSync(_streams[0]), "vram_init sync");
    }

    void LoadModule()
    {
        Exception? last = null;
        IntPtr nStress = Marshal.StringToHGlobalAnsi("stress");
        IntPtr nVInit = Marshal.StringToHGlobalAnsi("vram_init");
        IntPtr nVStep = Marshal.StringToHGlobalAnsi("vram_step");
        IntPtr nFp16 = Marshal.StringToHGlobalAnsi("fp16_stress");
        try
        {
            foreach (var (version, target, fp16) in new[] { ("8.0", _cc, _smVer >= 53), ("6.0", "sm_50", false) })
            {
                IntPtr img = Marshal.StringToHGlobalAnsi(GpuStress.Ptx(version, target, fp16));
                try
                {
                    int rc = LoadDataEx(out IntPtr module, img, out string log);
                    if (rc != 0)
                    {
                        last = new InvalidOperationException($"cuModuleLoadData({target}, PTX {version}) failed ({CuErrorName(rc)}){log}");
                        continue;
                    }
                    int fRc = _moduleGetFn(out IntPtr fn, module, nStress);
                    IntPtr fnVi = IntPtr.Zero, fnVs = IntPtr.Zero, fnF16 = IntPtr.Zero;
                    if (fRc == 0) fRc = _moduleGetFn(out fnVi, module, nVInit);
                    if (fRc == 0) fRc = _moduleGetFn(out fnVs, module, nVStep);
                    if (fRc != 0)
                    {
                        last = new InvalidOperationException($"cuModuleGetFunction failed ({CuErrorName(fRc)})");
                        continue;
                    }
                    if (fp16) _moduleGetFn(out fnF16, module, nFp16);
                    (_module, _fn, _fnVramInit, _fnVramStep, _fnFp16) = (module, fn, fnVi, fnVs, fnF16);
                    return;
                }
                finally
                {
                    Marshal.FreeHGlobal(img);
                }
            }
        }
        finally
        {
            Marshal.FreeHGlobal(nStress);
            Marshal.FreeHGlobal(nVInit);
            Marshal.FreeHGlobal(nVStep);
            Marshal.FreeHGlobal(nFp16);
        }
        throw last ?? new InvalidOperationException("CUDA kernel not loaded");
    }

    int LoadDataEx(out IntPtr module, IntPtr image, out string log)
    {
        const int ErrLogBuffer = 5, ErrLogSize = 6; // CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES
        IntPtr buf = Marshal.AllocHGlobal(8192), opts = Marshal.AllocHGlobal(8), vals = Marshal.AllocHGlobal(IntPtr.Size * 2);
        try
        {
            Marshal.WriteInt32(opts, 0, ErrLogBuffer);
            Marshal.WriteInt32(opts, 4, ErrLogSize);
            Marshal.WriteIntPtr(vals, 0, buf);
            Marshal.WriteIntPtr(vals, IntPtr.Size, (IntPtr)8192);
            int rc = _moduleLoad(out module, image, 2, opts, vals);
            log = rc == 0 ? "" : " " + Marshal.PtrToStringAnsi(buf)?.Trim();
            return rc;
        }
        finally
        {
            Marshal.FreeHGlobal(buf);
            Marshal.FreeHGlobal(opts);
            Marshal.FreeHGlobal(vals);
        }
    }

    public int MaxBlocks => _blocks;

    // Queues kernel + async DtoH copies onto stream slot (0 or 1); returns CUDA error name or null
    public string? Enqueue(int slot, int blocks, int iters)
    {
        int gx = Math.Clamp(blocks, 1, _blocks);
        int threads = gx * GpuStress.Threads;
        ulong bytes = (ulong)threads * 4 * 4;
        ulong ibytes = (ulong)threads * 4;
        IntPtr buf = _paramBuf[slot];
        IntPtr p0 = buf, p1 = buf + 8, p2 = buf + 16, p3 = buf + 24, argv = buf + 32;
        Marshal.WriteInt64(p0, (long)_inDev);
        Marshal.WriteInt64(p1, (long)_outDev[slot]);
        Marshal.WriteInt64(p2, (long)_ioutDev[slot]);
        Marshal.WriteInt32(p3, iters);
        Marshal.WriteIntPtr(argv, 0, p0);
        Marshal.WriteIntPtr(argv, IntPtr.Size, p1);
        Marshal.WriteIntPtr(argv, IntPtr.Size * 2, p2);
        Marshal.WriteIntPtr(argv, IntPtr.Size * 3, p3);

        IntPtr stream = _streams[slot];
        int rc = _launch(_fn, (uint)gx, 1, 1, GpuStress.Threads, 1, 1, 0, stream, argv, IntPtr.Zero);
        if (rc != 0) return CuErrorName(rc);
        if ((rc = _dtoHAsync(_hOut[slot].AddrOfPinnedObject(), _outDev[slot], (UIntPtr)bytes, stream)) != 0)
            return CuErrorName(rc);
        if ((rc = _dtoHAsync(_hIOut[slot].AddrOfPinnedObject(), _ioutDev[slot], (UIntPtr)ibytes, stream)) != 0)
            return CuErrorName(rc);
        return null;
    }

    // Waits for stream slot and compares FP32 + INT32 outputs against CPU reference
    public (int Bad, string? Fault) Collect(int slot, int blocks, int iters)
    {
        int rc = _streamSync(_streams[slot]);
        if (rc != 0)
            return (0, CuErrorName(rc));
        int gx = Math.Clamp(blocks, 1, _blocks);
        int threads = gx * GpuStress.Threads;
        int floats = threads * 4;
        float[] fref = iters == GpuStress.MicroIters ? _microRef : _reference;
        uint[] iref = iters == GpuStress.MicroIters ? _microIRef : _ireference;
        float[] fout = _hostOut[slot];
        uint[] iout = _hostIOut[slot];
        int bad = 0;
        for (int i = 0; i < floats; i++)
            if (BitConverter.SingleToInt32Bits(fref[i]) != BitConverter.SingleToInt32Bits(fout[i]))
                bad++;
        for (int i = 0; i < threads; i++)
            if (iref[i] != iout[i])
                bad++;
        return (bad, null);
    }

    // Single synchronous launch (used for warm-up and chaotic mode)
    public (int Bad, string? Fault) Iterate(int? blocks = null, int? iters = null)
    {
        int gx = blocks ?? _blocks;
        int it = iters ?? GpuStress.Iters;
        if (Enqueue(0, gx, it) is { } err)
            return (0, err);
        return Collect(0, gx, it);
    }

    // Exercises fma.rn.f16x2 on sm_53+; every thread must return exact 0x38003400 (0.25, 0.5)
    public (int Bad, string? Fault) StepFp16()
    {
        if (_fnFp16 == IntPtr.Zero)
            return (0, null);
        IntPtr buf = _paramBuf[0];
        IntPtr p0 = buf, p1 = buf + 8, argv = buf + 32;
        Marshal.WriteInt64(p0, (long)_ioutDev[0]);
        Marshal.WriteInt32(p1, GpuStress.Iters);
        Marshal.WriteIntPtr(argv, 0, p0);
        Marshal.WriteIntPtr(argv, IntPtr.Size, p1);
        int rc = _launch(_fnFp16, (uint)_blocks, 1, 1, GpuStress.Threads, 1, 1, 0, _streams[0], argv, IntPtr.Zero);
        if (rc != 0) return (0, CuErrorName(rc));
        if ((rc = _dtoHAsync(_hIOut[0].AddrOfPinnedObject(), _ioutDev[0], (UIntPtr)_ibytes, _streams[0])) != 0)
            return (0, CuErrorName(rc));
        if ((rc = _streamSync(_streams[0])) != 0)
            return (0, CuErrorName(rc));
        int bad = 0;
        uint[] iout = _hostIOut[0];
        for (int i = 0; i < _threads; i++)
            if (iout[i] != 0x38003400u)
                bad++;
        return (bad, null);
    }

    // Full-buffer VRAM read-verify-write pass; checks all 32-bit words on GPU and returns mismatch count
    public (int Bad, string? Fault) StepVram()
    {
        if (_vramWords == 0)
            return (0, null);
        _vramErrHost[0] = 0;
        int rc = _htoD(_vramErrDev, _hErr.AddrOfPinnedObject(), 4);
        if (rc != 0) return (0, CuErrorName(rc));

        uint prevXor = _vramStep * 0x9E3779B9u;
        _vramStep++;
        uint nextXor = _vramStep * 0x9E3779B9u;

        IntPtr buf = _vramParamBuf;
        IntPtr p0 = buf, p1 = buf + 8, p2 = buf + 12, p3 = buf + 16, p4 = buf + 20, argv = buf + 32;
        Marshal.WriteInt64(p0, (long)_vramDev);
        Marshal.WriteInt32(p1, (int)_vramWords);
        Marshal.WriteInt32(p2, (int)prevXor);
        Marshal.WriteInt32(p3, (int)nextXor);
        Marshal.WriteInt64(p4, (long)_vramErrDev);
        Marshal.WriteIntPtr(argv, 0, p0);
        Marshal.WriteIntPtr(argv, IntPtr.Size, p1);
        Marshal.WriteIntPtr(argv, IntPtr.Size * 2, p2);
        Marshal.WriteIntPtr(argv, IntPtr.Size * 3, p3);
        Marshal.WriteIntPtr(argv, IntPtr.Size * 4, p4);

        rc = _launch(_fnVramStep, (uint)_blocks, 1, 1, GpuStress.Threads, 1, 1, 0, _streams[0], argv, IntPtr.Zero);
        if (rc != 0) return (0, CuErrorName(rc));
        if ((rc = _streamSync(_streams[0])) != 0) return (0, CuErrorName(rc));
        if ((rc = _dtoH(_hErr.AddrOfPinnedObject(), _vramErrDev, 4)) != 0) return (0, CuErrorName(rc));
        return ((int)_vramErrHost[0], null);
    }

    public bool TryRecover()
    {
        ReleaseDevice(); // best effort: the context may already be corrupted
        for (int attempt = 0; attempt < 3; attempt++)
        {
            try
            {
                _reset(_device); // a faulty kernel leaves the primary context corrupted; reset clears it
                Setup();
                return true;
            }
            catch (InvalidOperationException)
            {
                Thread.Sleep(1000); // the driver needs a moment to come back after a reset
            }
        }
        return false;
    }

    void ReleaseDevice()
    {
        for (int s = 0; s < 2; s++)
        {
            if (_paramBuf[s] != IntPtr.Zero) { Marshal.FreeHGlobal(_paramBuf[s]); _paramBuf[s] = IntPtr.Zero; }
            if (_streams[s] != IntPtr.Zero) { _streamDestroy(_streams[s]); _streams[s] = IntPtr.Zero; }
            if (_outDev[s] != 0) { _memFree(_outDev[s]); _outDev[s] = 0; }
            if (_ioutDev[s] != 0) { _memFree(_ioutDev[s]); _ioutDev[s] = 0; }
        }
        if (_vramParamBuf != IntPtr.Zero) { Marshal.FreeHGlobal(_vramParamBuf); _vramParamBuf = IntPtr.Zero; }
        if (_vramDev != 0) { _memFree(_vramDev); _vramDev = 0; }
        if (_vramErrDev != 0) { _memFree(_vramErrDev); _vramErrDev = 0; }
        if (_inDev != 0) { _memFree(_inDev); _inDev = 0; }
        _module = _fn = _fnVramInit = _fnVramStep = _fnFp16 = IntPtr.Zero;
        if (_ctx != IntPtr.Zero)
        {
            _pop(out _);        // drop the context we pushed current
            _release(_device);  // release the primary context retain
            _ctx = IntPtr.Zero;
        }
    }

    public void Dispose()
    {
        ReleaseDevice();
        for (int s = 0; s < 2; s++)
        {
            if (_hOut[s].IsAllocated) _hOut[s].Free();
            if (_hIOut[s].IsAllocated) _hIOut[s].Free();
        }
        if (_hErr.IsAllocated) _hErr.Free();
    }

    static void Check(int rc, string what)
    {
        if (rc != 0)
            throw new InvalidOperationException($"{what} ({CuErrorName(rc)})");
    }

    static string CuErrorName(int rc) =>
        _errName(rc, out var p) == 0 && p != IntPtr.Zero ? Marshal.PtrToStringAnsi(p) ?? $"error {rc}" : $"error {rc}";
}
