package com.fa26ai71.adas.proto

/**
 * prototype_v2_alerts: the amendment 70 tailgating tier, a port of scripts/phone/headway_tier.py `tier_on` with the a70 parameters
 * (h = 0.8 s, ego speed > 30 km/h, condition held >= 1.0 s, rows more than 0.3 s apart restart the hold). Range = the lead's v2m range.
 * Visual only and OFF by default in the app (gate 70 FAIL). Parity with the Python function: TailgateTierTest (golden json).
 */
class TailgateTier(
    private val h: Double = 0.8,
    private val holdS: Double = 1.0,
    private val vMin: Double = 30.0 / 3.6,
    private val gapS: Double = 0.3,
) {
    private var prevT: Double? = null
    private var prevCond = false
    private var start: Double? = null
    var on = false
        private set

    fun reset() { prevT = null; prevCond = false; start = null; on = false }

    /** One lead sample; returns true while the tier is on. [rangeM] / [speedMps] null or not finite = condition false. */
    fun update(tS: Double, rangeM: Double?, speedMps: Double?): Boolean {
        val cond = rangeM != null && speedMps != null && rangeM.isFinite() && speedMps.isFinite() && speedMps > vMin && rangeM / speedMps <= h
        val pt = prevT
        if (cond && (pt == null || !prevCond || tS - pt > gapS)) start = tS
        if (!cond) start = null
        val st = start
        on = cond && st != null && tS - st >= holdS - 1e-9
        prevT = tS
        prevCond = cond
        return on
    }
}
