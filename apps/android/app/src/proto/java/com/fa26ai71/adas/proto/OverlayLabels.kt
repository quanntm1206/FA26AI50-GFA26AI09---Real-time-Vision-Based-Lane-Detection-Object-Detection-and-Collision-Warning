package com.fa26ai71.adas.proto

/** Pure helpers for overlay filtering / labels / HUD text (unit-testable). */
object OverlayLabels {
    /** prototype_v2_alerts addendum_c: below this speed a short following gap is a queue, not something to flag. */
    const val QUEUE_SPEED_KMH = 15.0

    /** How the safe-gap status bar and lead box look. The logged state strings of SafeGapRule are unchanged. */
    enum class GapTone { CLOSE, QUEUE, CLEAR, UNSURE, NONE }

    fun gapTone(state: String, speedKmh: Double?): GapTone = when (state) {
        "TOO_CLOSE" -> if (speedKmh != null && speedKmh < QUEUE_SPEED_KMH) GapTone.QUEUE else GapTone.CLOSE
        "SAFE" -> GapTone.CLEAR
        "UNCERTAIN" -> GapTone.UNSURE
        else -> GapTone.NONE
    }

    /** Wording of the safe-gap state on screen (a following-gap state, not the collision warning). */
    fun gapLabel(state: String, speedKmh: Double?): String = when (state) {
        "TOO_CLOSE" -> when {
            gapTone(state, speedKmh) == GapTone.QUEUE -> "QUEUE"
            speedKmh != null && speedKmh >= 60.0 -> "GAP < LEGAL"
            else -> "GAP < 2 s"
        }
        "SAFE" -> "NO ACTIVE WARNING"
        "UNKNOWN" -> "NO GAP CHECK"
        else -> state
    }

    val VEHICLE_CLASSES = setOf(
        "car", "truck", "bus", "motorcycle", "bicycle", "rider", "pedestrian",
    )
    val TRAFFIC_CLASSES = setOf("traffic light", "traffic sign")

    fun shouldDraw(className: String, showTraffic: Boolean): Boolean {
        if (className in VEHICLE_CLASSES) return true
        if (showTraffic && className in TRAFFIC_CLASSES) return true
        return false
    }

    fun formatTrackLabel(
        className: String,
        id: Int,
        rangeM: Double?,
        sigmaM: Double?,
        held: Boolean = false,
        vehicleTypeLabel: String? = null,
    ): String {
        val type = vehicleTypeLabel?.takeIf { it.isNotBlank() }?.let { "/$it" }.orEmpty()
        val base = when {
            rangeM != null && sigmaM != null ->
                "%s%s #%d %.1f%s%.1f m".format(className, type, id, rangeM, "±", sigmaM)
            rangeM != null ->
                "%s%s #%d %.1f m".format(className, type, id, rangeM)
            else -> "%s%s #%d".format(className, type, id)
        }
        return if (held) "$base HELD" else base
    }

    fun staggerYs(
        desiredY: FloatArray,
        boxLeft: FloatArray,
        boxRight: FloatArray,
        minGap: Float = 28f,
    ): FloatArray {
        require(desiredY.size == boxLeft.size && desiredY.size == boxRight.size)
        val n = desiredY.size
        val out = desiredY.copyOf()
        val order = (0 until n).sortedBy { out[it] }
        for (i in 1 until order.size) {
            val cur = order[i]
            val prev = order[i - 1]
            val overlapX = boxLeft[cur] < boxRight[prev] && boxRight[cur] > boxLeft[prev]
            if (overlapX && out[cur] - out[prev] < minGap) {
                out[cur] = out[prev] + minGap
            }
        }
        return out
    }

    fun formatHud(
        state: String,
        speedKmh: Double?,
        speedSource: String?,
        requiredGapM: Double?,
        rangeM: Double?,
        marginM: Double?,
        ttcS: Double?,
    ): String {
        val parts = ArrayList<String>()
        parts += gapLabel(state, speedKmh)
        if (speedKmh == null) {
            parts += "NO SPEED"
        } else {
            val src = speedSource?.takeIf { it.isNotBlank() }?.let { " $it" } ?: ""
            parts += "%.0f km/h%s".format(speedKmh, src)
            requiredGapM?.let { parts += "req=%.1fm".format(it) }
        }
        if (rangeM == null) {
            parts += "NO LEAD"
        } else {
            parts += "rng=%.1fm".format(rangeM)
            marginM?.let { parts += "mrg=%.1fm".format(it) }
        }
        if (ttcS != null && ttcS > 0.0 && ttcS <= 20.0) {
            parts += "TTC=%.1fs".format(ttcS)
        }
        return parts.joinToString("  ")
    }

    fun displayTtc(ttcS: Double?): Double? =
        ttcS?.takeIf { it > 0.0 && it <= 20.0 }
}
