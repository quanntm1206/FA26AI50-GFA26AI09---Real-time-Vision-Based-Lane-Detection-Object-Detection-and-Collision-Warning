package com.fa26ai71.adas.proto

import java.util.concurrent.atomic.AtomicReference

/**
 * app_fps_protocol_v1 L2 (headless replay_pipeline=on): realtime replay converts a decoded 1080p frame (~32 ms CPU) only when the
 * inference side will take it, and keeps at most one converted frame waiting. Before: every decoded frame (30 /s) was converted and
 * most were dropped by the busy check or the FPS cap. The FPS cap moves upstream to [want]; conversion of the next frame still
 * overlaps the current inference (one-slot look-ahead).
 */
object ReplayGate {
    /**
     * True when a newly decoded frame should be converted now: the slot is empty and, with a cap > 0, the cap window opens before the
     * conversion is expected to finish (nowMs + convertEstMs >= lastInferAtMs + 1000 / capFps). capFps <= 0 = uncapped.
     */
    fun want(nowMs: Long, lastInferAtMs: Long, capFps: Double, convertEstMs: Double, slotEmpty: Boolean): Boolean {
        if (!slotEmpty) return false
        if (capFps <= 0.0) return true
        return nowMs + convertEstMs >= lastInferAtMs + 1000.0 / capFps
    }

    /** Exponential moving average of the conversion time (alpha 0.1), seeded with the first sample. */
    fun ema(prev: Double, sample: Double, alpha: Double = 0.1): Double = if (prev.isNaN()) sample else prev + alpha * (sample - prev)
}

/** One-frame slot: [offer] replaces (and returns) a frame not taken yet, [take] empties it. */
class ReplaySlot<T : Any> {
    private val ref = AtomicReference<T?>(null)
    fun offer(x: T): T? = ref.getAndSet(x)
    fun take(): T? = ref.getAndSet(null)
    fun isEmpty(): Boolean = ref.get() == null
}
