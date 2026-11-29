package com.fa26ai71.adas.proto

/*
 * amendment 80 addendum_80d: live camera only, not part of the evaluated system. Levels, ttc, range, lead and the logs of them are
 * unchanged; these classes decide what the driver hears and sees. Pure Kotlin, unit tested.
 */

/** When the accelerometer may move the speed filter, and when a live speed is shown at all. */
object SpeedGuard {
    const val MAX_PREDICT_DT_S = 0.5
    const val MAX_GPS_AGE_PREDICT_S = 3.0
    const val MAX_GPS_AGE_SHOW_S = 5.0
    const val MAX_SPEED_MPS = 70.0

    /** A prediction over a pause (or without a recent fix) once gave 260 m/s: dt was the whole pause. */
    fun predictAllowed(dtS: Double, gpsAgeS: Double?): Boolean =
        dtS > 0.0 && dtS <= MAX_PREDICT_DT_S && gpsAgeS != null && gpsAgeS <= MAX_GPS_AGE_PREDICT_S

    /** null = unknown: no fix, an old fix or an impossible value. */
    fun liveSpeed(speedMps: Double?, gpsAgeS: Double?): Double? =
        speedMps?.takeIf { gpsAgeS != null && gpsAgeS <= MAX_GPS_AGE_SHOW_S && it.isFinite() && it <= MAX_SPEED_MPS }
}

/** Continuous imminent alarm: level 2 or a very near road user, only while the car moves. */
class FieldAlarm {
    data class Out(
        val active: Boolean,
        /** "ttc" or "near" while active. */
        val reason: String? = null,
        val started: Boolean = false,
        val ended: Boolean = false,
        /** Play one burst now. */
        val beep: Boolean = false,
    )

    private var active = false
    private var reason: String? = null
    private var lastDangerS = 0.0
    private var lastBeepS = -1e9

    fun reset() {
        active = false
        reason = null
        lastBeepS = -1e9
    }

    /** [centralBoxFrac]: height / frame height of the tallest road user across the image centre column (0 = none). */
    fun update(tS: Double, level: Int, leadRangeM: Double?, centralBoxFrac: Double, speedMps: Double?): Out {
        val moving = speedMps != null && speedMps.isFinite() && speedMps * 3.6 > MIN_SPEED_KMH
        val why = when {
            !moving -> null
            level >= 2 -> "ttc"
            (leadRangeM != null && leadRangeM <= NEAR_RANGE_M) || centralBoxFrac >= NEAR_BOX_FRAC - EPS -> "near"
            else -> null
        }
        var started = false
        var ended = false
        if (why != null) {
            started = !active
            active = true
            reason = why
            lastDangerS = tS
        } else if (active && (!moving || tS - lastDangerS >= HOLD_S - EPS)) {
            active = false
            ended = true
        }
        // a burst lasts about 0.7 s: at a restart do not cut one that is still playing
        val beep = active && tS - lastBeepS >= (if (started) BURST_S else REPEAT_S) - EPS
        if (beep) lastBeepS = tS
        return Out(active, if (active) reason else null, started, ended, beep)
    }

    companion object {
        const val MIN_SPEED_KMH = 5.0
        const val NEAR_RANGE_M = 3.0
        const val NEAR_BOX_FRAC = 0.5
        const val HOLD_S = 1.0
        const val REPEAT_S = 1.0
        const val BURST_S = 0.7
        private const val EPS = 1e-6

        /** Height share of the tallest confirmed road user spanning the centre column. */
        fun centralBoxFrac(tracks: List<Track>, frameW: Int, frameH: Int): Double {
            if (frameW <= 0 || frameH <= 0) return 0.0
            val cx = frameW / 2f
            return tracks.filter { it.hits >= 2 && it.box.className in RightPathGeom.CLASSES && it.box.x1 <= cx && it.box.x2 >= cx }
                .maxOfOrNull { ((it.box.y2 - it.box.y1) / frameH).toDouble() } ?: 0.0
        }
    }
}

/** The banner without flicker: a higher tier shows at once, a lower one (or none) only after [DOWN_S]; the number moves twice a second. */
class BannerHold {
    data class Shown(val tier: AlertTiers.Tier, val ttcS: Double?)

    private var tier = AlertTiers.Tier.NONE
    private var lastSeenS = 0.0
    private var number: Double? = null
    private var numberS = -1e9

    fun reset() {
        tier = AlertTiers.Tier.NONE
        number = null
        numberS = -1e9
    }

    fun update(tS: Double, raw: AlertTiers.Tier, ttcS: Double?): Shown {
        val higher = rank(raw) > rank(tier)
        if (higher || raw == tier) {
            tier = raw
            lastSeenS = tS
        } else if (tS - lastSeenS >= DOWN_S - EPS) {
            tier = raw
            lastSeenS = tS
        }
        if (higher || tS - numberS >= NUMBER_S - EPS) {
            number = ttcS?.takeIf { it.isFinite() && it < 99 }
            numberS = tS
        }
        return Shown(tier, if (tier == AlertTiers.Tier.NONE) null else number)
    }

    companion object {
        const val DOWN_S = 1.5
        const val NUMBER_S = 0.5
        private const val EPS = 1e-6
        fun rank(t: AlertTiers.Tier): Int = when (t) {
            AlertTiers.Tier.NONE -> 0
            AlertTiers.Tier.TAILGATE -> 1
            AlertTiers.Tier.ADVISORY -> 2
            AlertTiers.Tier.IMMINENT -> 3
        }
    }
}

/** A value that is shown for at least [minS] before it changes (top bar gap state). */
class Hold<T>(private val minS: Double) {
    private var value: T? = null
    private var sinceS = 0.0

    fun reset() {
        value = null
    }

    fun update(tS: Double, next: T): T {
        val now = value
        if (now == null || (next != now && tS - sinceS >= minS - 1e-6)) {
            value = next
            sinceS = tS
            return next
        }
        return now
    }
}
