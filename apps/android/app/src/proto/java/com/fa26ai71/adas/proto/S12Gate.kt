package com.fa26ai71.adas.proto

import kotlin.math.abs

/** Why [S12Gate.blockOnset] blocked: least-squares closing speed (m/s), lateral speed (m/s) of the track's window and the matched way (-1 = unknown). */
data class S12Block(val trackId: Int, val closingMps: Double, val vLatMps: Double, val wayId: Long)

/**
 * amendment 59 (S12): divided-road onset gate. Mirror of `_s12_block` / the S12 part of `mirror` in scripts/phone/warn_rules_replay.py,
 * same lifecycle as [S9Gate].
 *
 * [observe] is called for every track every frame with its range and lateral position X (m, null = unknown; the calibrated ground-plane X of
 * [OnlineCalib], as S9); the gate keeps the rows of the last [winS] seconds per track. [blockOnset] is asked at the lead's NEW onset (previous
 * lead row of that track had level 0, this one >= 1) with the current road match: with the window rows (t, range, X), closing = -(least-squares
 * slope of range vs t) and vLat = slope of X vs t (each over the rows with finite values, at least [minRows]); block when the road is
 * divided AND closing > ego speed + [m] AND |vLat| < [vLatMax]. An unknown / NaN ego speed or a road that is not divided never blocks.
 * (The point: on a divided road a "closing faster than we drive" track in our lane is the opposite carriageway or a barrier artefact.) Pure Kotlin.
 */
class S12Gate(
    private val m: Double = 2.0,
    private val winS: Double = 1.0,
    private val minRows: Int = 3,
    private val vLatMax: Double = 0.5,
) {
    private class Rows {
        val t = ArrayList<Double>()
        val r = ArrayList<Double>()
        val x = ArrayList<Double>()
        var lastSeenS = Double.NEGATIVE_INFINITY
    }

    private val tracks = HashMap<Int, Rows>()

    /** Details of the last [blockOnset] call that returned true; null after a call that returned false. */
    var lastBlock: S12Block? = null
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

    /** Least-squares slope of [y] over [t] (rows with finite t and y); NaN with fewer than [minRows] rows or no time spread (`_slope`). */
    private fun slope(t: List<Double>, y: List<Double>): Double {
        val ts = ArrayList<Double>(); val ys = ArrayList<Double>()
        for (i in t.indices) if (t[i].isFinite() && y[i].isFinite()) { ts.add(t[i]); ys.add(y[i]) }
        if (ts.size < minRows) return Double.NaN
        val tMean = ts.average(); val yMean = ys.average()
        var den = 0.0; var num = 0.0
        for (i in ts.indices) {
            val tc = ts[i] - tMean
            den += tc * tc
            num += tc * (ys[i] - yMean)
        }
        return if (den > 0.0) num / den else Double.NaN
    }

    /**
     * True when the new onset of [trackId] at [tS] must be blocked (level stays 0). [egoMps] null / NaN = unknown = keep; [divided] = the road
     * match of this frame is divided; [wayId] only goes into [lastBlock].
     */
    fun blockOnset(trackId: Int, tS: Double, egoMps: Double?, divided: Boolean, wayId: Long = -1L): Boolean {
        lastBlock = null
        if (!divided || egoMps == null || egoMps.isNaN()) return false
        val rows = tracks[trackId] ?: return false
        val cut = tS - winS - EPS
        val t = ArrayList<Double>(); val r = ArrayList<Double>(); val x = ArrayList<Double>()
        for (i in rows.t.indices) if (rows.t[i] >= cut) { t.add(rows.t[i]); r.add(rows.r[i]); x.add(rows.x[i]) }
        if (t.isEmpty()) return false
        val closing = -slope(t, r)
        val vLat = slope(t, x)
        if (closing.isNaN() || vLat.isNaN()) return false
        if (closing > egoMps + m && abs(vLat) < vLatMax) {
            lastBlock = S12Block(trackId, closing, vLat, wayId)
            return true
        }
        return false
    }

    companion object {
        /** Same epsilon as `_LOOM_EPS` of the Python mirror. */
        const val EPS = 1e-9
    }
}
