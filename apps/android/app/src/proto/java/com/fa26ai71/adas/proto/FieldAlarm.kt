package com.fa26ai71.adas.proto

import kotlin.math.roundToInt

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
            // the box rule only stands in for a missing lead range (addendum_80f)
            leadRangeM != null -> if (leadRangeM <= NEAR_RANGE_M) "near" else null
            centralBoxFrac >= NEAR_BOX_FRAC - EPS -> "near"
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

/**
 * Level 1 of addendum_80f: closer than the safe distance (SafeGapRule state TOO_CLOSE) or the app's level 1 (TTC <= 2.7 s), only while the
 * car moves. One chime when a source starts; the level 2 alarm silences it.
 */
class GapWarning {
    data class Out(
        /** Level 1 is shown. */
        val active: Boolean,
        /** The distance rule is on (after its hold). */
        val gap: Boolean = false,
        val gapStarted: Boolean = false,
        val gapEnded: Boolean = false,
        val chime: Boolean = false,
    )

    private var gapOn = false
    private var violatingSince: Double? = null
    private var lastViolationS = 0.0
    private var ttcOn = false
    private var lastChimeS = -1e9

    fun reset() {
        gapOn = false
        violatingSince = null
        ttcOn = false
        lastChimeS = -1e9
    }

    fun update(tS: Double, tooClose: Boolean, ttcLevel1: Boolean, speedMps: Double?, alarmActive: Boolean): Out {
        val moving = speedMps != null && speedMps.isFinite() && speedMps * 3.6 > FieldAlarm.MIN_SPEED_KMH
        var started = false
        var ended = false
        var ttcStarted = false
        if (!moving) {
            ended = gapOn
            gapOn = false
            violatingSince = null
            ttcOn = false
        } else {
            if (tooClose) {
                val since = violatingSince ?: tS.also { violatingSince = it }
                lastViolationS = tS
                if (!gapOn && tS - since >= ON_S - EPS) {
                    gapOn = true
                    started = true
                }
            } else if (!gapOn) {
                violatingSince = null
            } else if (tS - lastViolationS >= OFF_S - EPS) {
                gapOn = false
                ended = true
                violatingSince = null
            }
            ttcStarted = ttcLevel1 && !ttcOn
            ttcOn = ttcLevel1
        }
        val chime = (started || ttcStarted) && !alarmActive && tS - lastChimeS >= CHIME_GAP_S - EPS
        if (chime) lastChimeS = tS
        return Out((gapOn || ttcOn) && !alarmActive, gapOn, started, ended, chime)
    }

    companion object {
        const val ON_S = 1.0
        const val OFF_S = 2.0
        const val CHIME_GAP_S = 3.0
        private const val EPS = 1e-6
    }
}

/** Banner words of a live run (addendum_80f); null = nothing new to say, the caller keeps the last text. */
object FieldText {
    private fun m(v: Double) = if (v < 10) String.format(java.util.Locale.US, "%.1f m", v) else "${v.roundToInt()} m"
    private fun s(v: Double) = String.format(java.util.Locale.US, "%.1f s", v)
    private fun usable(v: Double?) = v?.takeIf { it.isFinite() && it >= 0 }

    fun imminent(ttcS: Double?, rangeM: Double?): String {
        val ttc = usable(ttcS)?.takeIf { it < 99 }
        val range = usable(rangeM)
        return "NGUY CƠ VA CHẠM" + when {
            ttc != null && ttc <= 2.7 -> "  ${s(ttc)}"
            range != null -> "  · CÁCH ${m(range)}"
            else -> "  · RẤT GẦN"
        }
    }

    /** [ttcLevel1]: the app's own level 1; else the distance rule with its required distance and source. */
    fun advisory(ttcLevel1: Boolean, ttcS: Double?, gap: Boolean, rangeM: Double?, requiredM: Double?, ruleId: String?): String? {
        val ttc = usable(ttcS)?.takeIf { it < 99 }
        // addendum_80n: the TTC is written only within the level 1 threshold (2.7 s)
        if (ttcLevel1) return "CHÚ Ý XE TRƯỚC" + (ttc?.takeIf { it <= 2.7 }?.let { "  ${s(it)}" } ?: "")
        val range = usable(rangeM)
        val need = usable(requiredM)
        if (!gap || range == null || need == null) return null
        val law = ruleId?.startsWith("vn_tt38") == true
        val source = (if (law) "luật" else "quy tắc 2 giây") + if (ruleId?.contains("adverse") == true) " ×2" else ""
        return "GIỮ KHOẢNG CÁCH  ${m(range)} / cần ${m(need)} ($source)"
    }
}

/**
 * The banner without flicker: a higher tier shows at once, a lower one (or none) only after [downS]; the number moves every [numberS].
 * addendum_80n: [SHORT_DOWN_S] / 0 for built-in scenarios with the evaluated rules only (addendum_80m had 0 / 0).
 */
class BannerHold(private val downS: Double = DOWN_S, private val numberS: Double = NUMBER_S) {
    data class Shown(val tier: AlertTiers.Tier, val ttcS: Double?)

    private var tier = AlertTiers.Tier.NONE
    private var lastSeenS = 0.0
    private var number: Double? = null
    private var numberAtS = -1e9

    fun reset() {
        tier = AlertTiers.Tier.NONE
        number = null
        numberAtS = -1e9
    }

    fun update(tS: Double, raw: AlertTiers.Tier, ttcS: Double?): Shown {
        val higher = rank(raw) > rank(tier)
        if (higher || raw == tier) {
            tier = raw
            lastSeenS = tS
        } else if (tS - lastSeenS >= downS - EPS) {
            tier = raw
            lastSeenS = tS
        }
        if (higher || tS - numberAtS >= numberS - EPS) {
            number = ttcS?.takeIf { it.isFinite() && it < 99 }
            numberAtS = tS
        }
        return Shown(tier, if (tier == AlertTiers.Tier.NONE) null else number)
    }

    companion object {
        const val DOWN_S = 1.5
        /** addendum_80n: built-in scenarios with the evaluated rules only */
        const val SHORT_DOWN_S = 0.5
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

/** addendum_80m: the value written on a banner (lead distance) is the one at the onset of its tier, kept while the tier lasts. */
class OnsetValue {
    private var tier = AlertTiers.Tier.NONE
    private var value: Double? = null

    fun reset() {
        tier = AlertTiers.Tier.NONE
        value = null
    }

    fun update(t: AlertTiers.Tier, v: Double?): Double? {
        if (t != tier) {
            tier = t
            value = if (t == AlertTiers.Tier.NONE) null else v
        }
        return value
    }
}
