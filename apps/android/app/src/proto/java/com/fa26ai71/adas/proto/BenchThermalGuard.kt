package com.fa26ai71.adas.proto

import android.os.PowerManager

/**
 * Headless bench thermal gate: pause when status ≥ SEVERE; never skip items.
 */
object BenchThermalGuard {
    const val PAUSE_STEP_MS = 5_000L

    /** Pure decision: true → sleep in [PAUSE_STEP_MS] steps until status drops below SEVERE. */
    fun shouldPause(thermalStatus: Int): Boolean =
        thermalStatus >= PowerManager.THERMAL_STATUS_SEVERE

    /**
     * Blocks while [readStatus] reports SEVERE+, sleeping [stepMs] between polls.
     * Returns accumulated pause time in seconds.
     */
    fun awaitBelowSevere(
        readStatus: () -> Int,
        sleepMs: (Long) -> Unit = { Thread.sleep(it) },
        stepMs: Long = PAUSE_STEP_MS,
    ): Double {
        var pausedMs = 0L
        while (shouldPause(readStatus())) {
            sleepMs(stepMs)
            pausedMs += stepMs
        }
        return pausedMs / 1000.0
    }
}
