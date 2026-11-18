package com.fa26ai71.adas.proto

import kotlin.math.PI
import kotlin.math.abs

/**
 * Display-only 1 Euro filter (Casiez, Roussel, Vogel, CHI 2012, doi:10.1145/2207676.2208639): a first-order low-pass whose cutoff
 * rises with the filtered speed, cutoff = [minCutoffHz] + [beta] * |filtered dx/dt|. Still input is smoothed hard (low jitter), fast
 * input passes with little lag. The speed is the derivative of the raw signal, low-passed at [dCutoffHz]. Time comes from the caller
 * (frame timestamps, seconds); a call whose time is not after the previous one returns the previous output unchanged.
 * Mirrored in scripts/phone/box_flicker.py (OneEuroFilterMirror).
 */
class OneEuroFilter(
    private val minCutoffHz: Double = BoxSmoother.MIN_CUTOFF_HZ,
    private val beta: Double = BoxSmoother.BETA,
    private val dCutoffHz: Double = BoxSmoother.D_CUTOFF_HZ,
) {
    private var started = false
    private var prevRaw = 0.0
    private var prevT = 0.0
    private var xHat = 0.0
    private var dxHat = 0.0

    /** Cutoff (Hz) used by the last accepted sample; [minCutoffHz] for the first one. */
    var lastCutoffHz: Double = minCutoffHz
        private set

    /** Last filtered value (0 before the first sample). */
    val value: Double get() = xHat

    fun filter(x: Double, tS: Double): Double {
        if (!started) {
            started = true
            prevRaw = x; prevT = tS; xHat = x; dxHat = 0.0
            lastCutoffHz = minCutoffHz
            return xHat
        }
        val dt = tS - prevT
        if (dt <= 0.0) return xHat
        val dx = (x - prevRaw) / dt
        dxHat += alpha(dCutoffHz, dt) * (dx - dxHat)
        val cutoff = minCutoffHz + beta * abs(dxHat)
        xHat += alpha(cutoff, dt) * (x - xHat)
        lastCutoffHz = cutoff
        prevRaw = x
        prevT = tS
        return xHat
    }

    private fun alpha(cutoffHz: Double, dt: Double): Double {
        val tau = 1.0 / (2.0 * PI * cutoffHz)
        return 1.0 / (1.0 + tau / dt)
    }
}

/** A box to draw: [track] carries the smoothed box; [alpha] 1 = tracker box, [BoxSmoother.MISSED_ALPHA] = kept from earlier frames. */
data class SmoothedTrack(val track: Track, val alpha: Float = 1f, val missedFrames: Int = 0)

/**
 * HUD box smoothing (app_fps_protocol_v1 amendment 4, B1, `box_smooth=on`). Display only: tracks.csv, warnings, TTC and the lead are
 * computed from the tracker's boxes and never see this class.
 *
 * Per track_id a [OneEuroFilter] on the box centre x, y, width and height (minCutoff [MIN_CUTOFF_HZ], beta [BETA], dCutoff
 * [D_CUTOFF_HZ]; time = frame timestamps). A track that is missing from a frame is drawn from its last smoothed box for up to
 * [MAX_MISSED_FRAMES] frames at [MISSED_ALPHA] opacity, then dropped (SORT keeps tracks through short misses instead of dropping them
 * at once, Bewley et al., ICIP 2016, doi:10.1109/ICIP.2016.7533003). A track that comes back within that time continues its filter.
 * Mirrored in scripts/phone/box_flicker.py (BoxSmootherMirror).
 */
class BoxSmoother(
    private val minCutoffHz: Double = MIN_CUTOFF_HZ,
    private val beta: Double = BETA,
    private val dCutoffHz: Double = D_CUTOFF_HZ,
) {
    private class State(minCutoff: Double, beta: Double, dCutoff: Double, var track: Track) {
        val cx = OneEuroFilter(minCutoff, beta, dCutoff)
        val cy = OneEuroFilter(minCutoff, beta, dCutoff)
        val w = OneEuroFilter(minCutoff, beta, dCutoff)
        val h = OneEuroFilter(minCutoff, beta, dCutoff)
        var missed = 0
    }

    private val states = LinkedHashMap<Int, State>()

    /**
     * Smoothed boxes of this frame: the tracks of [tracks] in their order (alpha 1), then the recently missed ones (alpha
     * [MISSED_ALPHA]). [tS] = frame time in seconds. Call once per processed frame, also with an empty list.
     */
    @Synchronized
    fun update(tracks: List<Track>, tS: Double): List<SmoothedTrack> {
        val out = ArrayList<SmoothedTrack>(tracks.size + states.size)
        val seen = HashSet<Int>()
        for (tr in tracks) {
            seen += tr.id
            val b = tr.box
            val st = states.getOrPut(tr.id) { State(minCutoffHz, beta, dCutoffHz, tr) }
            val cx = st.cx.filter(b.cx.toDouble(), tS)
            val cy = st.cy.filter(b.cy.toDouble(), tS)
            val w = st.w.filter(b.w.toDouble(), tS)
            val h = st.h.filter(b.h.toDouble(), tS)
            val shown = tr.copy(box = b.copy(
                x1 = (cx - w / 2.0).toFloat(), y1 = (cy - h / 2.0).toFloat(),
                x2 = (cx + w / 2.0).toFloat(), y2 = (cy + h / 2.0).toFloat(),
            ))
            st.track = shown
            st.missed = 0
            out += SmoothedTrack(shown, 1f, 0)
        }
        val iter = states.entries.iterator()
        while (iter.hasNext()) {
            val e = iter.next()
            val st = e.value
            if (e.key in seen) continue
            st.missed++
            if (st.missed > MAX_MISSED_FRAMES) {
                iter.remove()
            } else {
                out += SmoothedTrack(st.track, MISSED_ALPHA, st.missed)
            }
        }
        return out
    }

    @Synchronized
    fun reset() { states.clear() }

    companion object {
        /** 1 Euro filter parameters (Casiez et al. 2012 names: mincutoff, beta, dcutoff) */
        const val MIN_CUTOFF_HZ = 1.0
        const val BETA = 0.007
        const val D_CUTOFF_HZ = 1.0
        /** a track absent from a frame is still drawn for this many frames */
        const val MAX_MISSED_FRAMES = 3
        /** opacity of a box drawn from an earlier frame */
        const val MISSED_ALPHA = 0.5f
    }
}
