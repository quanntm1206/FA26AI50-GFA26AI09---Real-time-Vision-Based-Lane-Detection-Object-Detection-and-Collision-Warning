package com.fa26ai71.adas.proto

/**
 * Detections that must not drive range / lead (e.g. excavator filling the frame),
 * but may still be drawn thin/grey on the overlay.
 */
object RangeLeadFilter {
    const val MAX_HEIGHT_FRAC = 0.6f
    const val MIN_BOTTOM_FRAC = 0.40f

    /** False when box is too tall or sits too high in the image. */
    fun usableForRangeLead(box: DetBox, frameH: Int): Boolean {
        if (frameH <= 0) return false
        if (box.h > MAX_HEIGHT_FRAC * frameH) return false
        if (box.bottomY < MIN_BOTTOM_FRAC * frameH) return false
        return true
    }
}
