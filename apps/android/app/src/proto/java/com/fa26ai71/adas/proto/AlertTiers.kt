package com.fa26ai71.adas.proto

/**
 * prototype_v2_alerts (protocol app_fps_protocol_v1): presentation of the existing lead level as alert tiers. The level itself is unchanged
 * (WarningEvents.leadLevel after on40 + S12, TtcHysteresis 2.7 / 1.5 s on, 3.2 / 1.8 s off).
 *  - IMMINENT while level == 2 (rise -> [Event.IMMINENT_ON]: pulse bursts; fall -> [Event.IMMINENT_OFF])
 *  - ADVISORY while level == 1 (rise from 0 -> [Event.ADVISORY_ON]; the chime only when >= [CHIME_GAP_S] after the previous chime)
 *  - TAILGATE (only when enabled) while the tailgate tier is on and no FCW tier is active (rise -> [Event.TAILGATE_ON], visual only)
 */
class AlertTiers(var tailgateEnabled: Boolean = false) {
    enum class Tier { NONE, ADVISORY, IMMINENT, TAILGATE }
    enum class Event { ADVISORY_ON, IMMINENT_ON, IMMINENT_OFF, TAILGATE_ON }

    /** [imminentSound]: start the 3-burst imminent sound now (an imminent onset >= [IMMINENT_GAP_S] after the previous sound start). */
    data class Out(val tier: Tier, val events: List<Event>, val chime: Boolean, val imminentSound: Boolean = false)

    private var prevLevel = 0
    private var prevTier = Tier.NONE
    private var lastChimeS = Double.NEGATIVE_INFINITY
    private var lastImminentSoundS = Double.NEGATIVE_INFINITY

    fun reset() { prevLevel = 0; prevTier = Tier.NONE; lastChimeS = Double.NEGATIVE_INFINITY; lastImminentSoundS = Double.NEGATIVE_INFINITY }

    fun update(tS: Double, level: Int, tailgateOn: Boolean): Out {
        val lv = level.coerceIn(0, 2)
        val ev = ArrayList<Event>(2)
        var chime = false
        var imminentSound = false
        if (lv == 2 && prevLevel < 2) {
            ev += Event.IMMINENT_ON
            // one situation = one 3-burst sound (NHTSA CWS insights: <= 3 repetitions per situation); level flicker re-onsets stay silent
            if (tS - lastImminentSoundS >= IMMINENT_GAP_S) { imminentSound = true; lastImminentSoundS = tS }
        }
        if (lv < 2 && prevLevel == 2) ev += Event.IMMINENT_OFF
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
        /** = the 3-burst sound length (2.37 s) rounded up: a new imminent sound only after the previous one has finished + margin */
        const val IMMINENT_GAP_S = 3.0
    }
}
