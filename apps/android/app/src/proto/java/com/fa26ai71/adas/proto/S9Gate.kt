package com.fa26ai71.adas.proto

/** Why [S9Gate.blockOnset] blocked: least-squares closing speed (m/s) and median lateral position (m) of the track's window. */
data class S9Block(val trackId: Int, val closingMps: Double, val xMedM: Double)

/**
 * amendment 49 (S9): oncoming-left onset gate. Mirror of `_s9_block` / the S9 part of `mirror` in scripts/phone/warn_rules_replay.py.
 *
 * [observe] is called for every track every frame with its range and lateral position X (m, null = unknown); the gate keeps the rows of the
 * last [winS] seconds per track. [blockOnset] is asked at the lead's NEW onset (previous lead row of that track had level 0, this one >= 1):
 * with the window rows (t, range, X), closing = -(least-squares slope of range vs t, over the rows with finite t and range, at least
 * [minRows]), xMed = median of the finite X (at least [minRows]); block when closing > ego speed + [m] and xMed < -[hw].
 * An unknown / NaN ego speed never blocks. Pure Kotlin.
 */
class S9Gate(
    private val m: Double = 9.0,
    private val hw: Double = 1.0,
    private val winS: Double = 1.0,
    private val minRows: Int = 3,
) {
    private class Rows {
        val t = ArrayList<Double>()
        val r = ArrayList<Double>()
        val x = ArrayList<Double>()
        var lastSeenS = Double.NEGATIVE_INFINITY
    }

    private val tracks = HashMap<Int, Rows>()

    /** Details of the last [blockOnset] call that returned true; null after a call that returned false. */
    var lastBlock: S9Block? = null
        private set

    fun reset() {
        tracks.clear()
        lastBlock = null
    }

    /** One row of track [trackId] at time [tS] (s); [rangeM] / [xM] null = unknown. Also drops tracks not seen for more than [winS]. */
    fun observe(trackId: Int, tS: Double, rangeM: Double?, xM: Double?) {
        val rows = tracks.getOrPut(trackId) { Rows() }
        rows.t.add(tS); rows.r.add(rangeM ?: Double.NaN); rows.x.add(xM ?: Double.NaN)
        rows.lastSeenS = tS
        val cut = tS - winS - EPS
        var drop = 0
        while (drop < rows.t.size && rows.t[drop] < cut) drop++
        if (drop > 0) {
            rows.t.subList(0, drop).clear(); rows.r.subList(0, drop).clear(); rows.x.subList(0, drop).clear()
        }
        val it = tracks.entries.iterator()
        while (it.hasNext()) if (tS - it.next().value.lastSeenS > winS + EPS) it.remove()
    }

    /** True when the new onset of [trackId] at [tS] must be blocked (level stays 0). [egoMps] null / NaN = ego speed unknown = keep. */
    fun blockOnset(trackId: Int, tS: Double, egoMps: Double?): Boolean {
        lastBlock = null
        if (egoMps == null || egoMps.isNaN()) return false
        val rows = tracks[trackId] ?: return false
        val cut = tS - winS - EPS
        val ts = ArrayList<Double>(); val rs = ArrayList<Double>(); val xs = ArrayList<Double>()
        for (i in rows.t.indices) {
            if (rows.t[i] < cut) continue
            val t = rows.t[i]; val r = rows.r[i]; val x = rows.x[i]
            if (x.isFinite()) xs.add(x)
            if (t.isFinite() && r.isFinite()) { ts.add(t); rs.add(r) }
        }
        if (ts.size < minRows || xs.size < minRows) return false
        val tMean = ts.average()
        val rMean = rs.average()
        var den = 0.0
        var num = 0.0
        for (i in ts.indices) {
            val tc = ts[i] - tMean
            den += tc * tc
            num += tc * (rs[i] - rMean)
        }
        if (den <= 0.0) return false
        val closing = -num / den
        xs.sort()
        val n = xs.size
        val xMed = if (n % 2 == 1) xs[n / 2] else (xs[n / 2 - 1] + xs[n / 2]) / 2.0
        if (closing > egoMps + m && xMed < -hw) {
            lastBlock = S9Block(trackId, closing, xMed)
            return true
        }
        return false
    }

    companion object {
        /** Same epsilon as `_LOOM_EPS` of the Python mirror. */
        const val EPS = 1e-9
    }
}
