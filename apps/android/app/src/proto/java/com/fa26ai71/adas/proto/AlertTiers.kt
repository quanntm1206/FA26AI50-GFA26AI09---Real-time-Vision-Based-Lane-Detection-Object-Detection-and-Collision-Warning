package com.fa26ai71.adas.proto

/**
 * prototype_v2_alerts (protocol app_fps_protocol_v1): presentation of the existing lead level as alert tiers. The level itself is unchanged
 * (WarningEvents.leadLevel after on40 + S12, TtcHysteresis 2.7 / 1.5 s on, 3.2 / 1.8 s off).
 *  - IMMINENT while level == 2 (shown every frame). Its SOUND (addendum_b) starts only when level 2 has been held >= [IMMINENT_HOLD_S] and
 *    the ego speed > [IMMINENT_MIN_SPEED_MPS], at most once per [IMMINENT_GAP_S] ([Event.IMMINENT_SOUND]); otherwise the red tier is silent
 *  - ADVISORY while level == 1 (rise from 0 -> [Event.ADVISORY_ON]; the chime only when >= [CHIME_GAP_S] after the previous chime)
 *  - TAILGATE (only when enabled) while the tailgate tier is on and no FCW tier is active (rise -> [Event.TAILGATE_ON], visual only)
 */
class AlertTiers(var tailgateEnabled: Boolean = false) {
    enum class Tier { NONE, ADVISORY, IMMINENT, TAILGATE }
    enum class Event { ADVISORY_ON, IMMINENT_ON, IMMINENT_SOUND, IMMINENT_OFF, TAILGATE_ON }

    /** [imminentSound]: start the imminent sound on this frame (= [Event.IMMINENT_SOUND] in [events]). */
    data class Out(val tier: Tier, val events: List<Event>, val chime: Boolean, val imminentSound: Boolean = false)

    private var prevLevel = 0
    private var prevTier = Tier.NONE
    private var lastChimeS = Double.NEGATIVE_INFINITY
    private var lastImminentSoundS = Double.NEGATIVE_INFINITY
    private var imminentSinceS: Double? = null
    private var soundedThisEpisode = false

    fun reset() {
        prevLevel = 0; prevTier = Tier.NONE; lastChimeS = Double.NEGATIVE_INFINITY; lastImminentSoundS = Double.NEGATIVE_INFINITY
        imminentSinceS = null; soundedThisEpisode = false
    }

    /** [speedMps]: ego speed of the frame (null / not finite = unknown -> no imminent sound). */
    fun update(tS: Double, level: Int, tailgateOn: Boolean, speedMps: Double? = null): Out {
        val lv = level.coerceIn(0, 2)
        val ev = ArrayList<Event>(2)
        var chime = false
        var imminentSound = false
        if (lv == 2 && prevLevel < 2) {
            ev += Event.IMMINENT_ON
            imminentSinceS = tS
            soundedThisEpisode = false
        }
        if (lv < 2 && prevLevel == 2) {
            ev += Event.IMMINENT_OFF
            imminentSinceS = null
        }
        val since = imminentSinceS
        if (lv == 2 && since != null && !soundedThisEpisode && tS - since >= IMMINENT_HOLD_S - 1e-9 &&
            speedMps != null && speedMps.isFinite() && speedMps > IMMINENT_MIN_SPEED_MPS && tS - lastImminentSoundS >= IMMINENT_GAP_S) {
            imminentSound = true
            soundedThisEpisode = true
            lastImminentSoundS = tS
            ev += Event.IMMINENT_SOUND
        }
        if (lv == 1 && prevLevel == 0) {
            ev += Event.ADVISORY_ON
            if (tS - lastChimeS >= CHIME_GAP_S) { chime = true; lastChimeS = tS }
        }
        val tier = when {
            lv == 2 -> Tier.IMMINENT
            lv == 1 -> Tier.ADVISORY
            tailgateEnabled && tailgateOn -> Tier.TAILGATE
            else -> Tier.NONE
        }
        if (tier == Tier.TAILGATE && prevTier != Tier.TAILGATE) ev += Event.TAILGATE_ON
        prevLevel = lv
        prevTier = tier
        return Out(tier, ev, chime, imminentSound)
    }

    companion object {
        const val CHIME_GAP_S = 3.0
        /** at most one imminent sound per 3 s (NHTSA CWS insights: no continual repetition) */
        const val IMMINENT_GAP_S = 3.0
        /** addendum_b: level 2 must last this long before it sounds (short flickers stay visual) */
        const val IMMINENT_HOLD_S = 0.5
        /** addendum_b: 15 km/h; below it (stop-and-go, parking) the red tier is silent */
        const val IMMINENT_MIN_SPEED_MPS = 15.0 / 3.6
    }
}
