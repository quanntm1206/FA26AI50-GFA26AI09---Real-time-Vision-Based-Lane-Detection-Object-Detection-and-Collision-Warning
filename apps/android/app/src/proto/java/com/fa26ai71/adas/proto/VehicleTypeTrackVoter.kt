package com.fa26ai71.adas.proto

import android.graphics.Bitmap

/**
 * Port of Python `VehicleTypeTrackVoter`:
 * classify first frame, then at most every [classifyEvery] appearances,
 * stop after [stableAfter] agreeing non-null decisions,
 * label = largest summed confidence, confidence = mean conf of that label,
 * reset on detector class change, forget after [forgetAfter] frames unseen.
 */
class VehicleTypeTrackVoter(
    private val classifier: VehicleTypeClassifier,
    private val classifyEvery: Int = 5,
    private val stableAfter: Int = 3,
    private val forgetAfter: Int = 60,
) {
    private var frameI = 0
    private val tracks = HashMap<String, TrackState>()

    private data class TrackState(
        var detectorLabel: String,
        val decisions: ArrayList<Pair<String, Double>> = ArrayList(),
        var lastClassifyAt: Int? = null,
        var appearances: Int = 0,
        var lastSeen: Int = 0,
        var stable: Boolean = false,
        var modelId: String? = null,
    )

    fun reset() {
        frameI = 0
        tracks.clear()
    }

    /**
     * Update one tracked detection (the live lead). Returns aggregated decision or null.
     */
    fun updateLead(
        bitmap: Bitmap,
        trackId: String,
        detectorLabel: String,
        x1: Double,
        y1: Double,
        x2: Double,
        y2: Double,
    ): VehicleTypeDecide.Decision? {
        frameI++
        val stale = tracks.filter { frameI - it.value.lastSeen > forgetAfter }.keys.toList()
        for (k in stale) tracks.remove(k)

        if (VehicleTypeDecide.HEAD_OF[detectorLabel] == null) return null

        var st = tracks[trackId]
        if (st == null) {
            st = TrackState(detectorLabel = detectorLabel, lastSeen = frameI)
            tracks[trackId] = st
        }
        st.lastSeen = frameI
        st.appearances++
        if (st.detectorLabel != detectorLabel) {
            st.detectorLabel = detectorLabel
            st.decisions.clear()
            st.stable = false
            st.lastClassifyAt = null
            st.modelId = null
        }

        var should = false
        if (!st.stable) {
            if (st.lastClassifyAt == null) {
                should = true
            } else if (st.appearances - st.lastClassifyAt!! >= classifyEvery) {
                should = true
            }
        }
        if (should) {
            val (decision, _) = classifier.classifyBitmap(bitmap, detectorLabel, x1, y1, x2, y2)
            st.lastClassifyAt = st.appearances
            if (decision != null) {
                st.decisions.add(decision.label to decision.confidence)
                st.modelId = decision.modelId
                maybeStable(st)
            }
        }
        return aggregate(st)
    }

    /**
     * Test / bench helper: inject a precomputed decide() result for the schedule logic.
     */
    fun updateWithDecision(
        trackId: String,
        detectorLabel: String,
        decision: VehicleTypeDecide.Decision?,
        forceClassify: Boolean = false,
    ): VehicleTypeDecide.Decision? {
        frameI++
        val stale = tracks.filter { frameI - it.value.lastSeen > forgetAfter }.keys.toList()
        for (k in stale) tracks.remove(k)
        if (VehicleTypeDecide.HEAD_OF[detectorLabel] == null) return null

        var st = tracks[trackId]
        if (st == null) {
            st = TrackState(detectorLabel = detectorLabel, lastSeen = frameI)
            tracks[trackId] = st
        }
        st.lastSeen = frameI
        st.appearances++
        if (st.detectorLabel != detectorLabel) {
            st.detectorLabel = detectorLabel
            st.decisions.clear()
            st.stable = false
            st.lastClassifyAt = null
            st.modelId = null
        }
        var should = forceClassify
        if (!should && !st.stable) {
            if (st.lastClassifyAt == null) should = true
            else if (st.appearances - st.lastClassifyAt!! >= classifyEvery) should = true
        }
        if (should) {
            st.lastClassifyAt = st.appearances
            if (decision != null) {
                st.decisions.add(decision.label to decision.confidence)
                st.modelId = decision.modelId
                maybeStable(st)
            }
        }
        return aggregate(st)
    }

    private fun maybeStable(st: TrackState) {
        if (st.decisions.size < stableAfter) return
        val recent = st.decisions.takeLast(stableAfter)
        if (recent.map { it.first }.toSet().size == 1) {
            st.stable = true
        }
    }

    private fun aggregate(st: TrackState): VehicleTypeDecide.Decision? {
        if (st.decisions.isEmpty()) return null
        val sums = HashMap<String, Double>()
        val confs = HashMap<String, ArrayList<Double>>()
        for ((lab, conf) in st.decisions) {
            sums[lab] = (sums[lab] ?: 0.0) + conf
            confs.getOrPut(lab) { ArrayList() }.add(conf)
        }
        val best = sums.maxByOrNull { it.value }!!.key
        val mean = confs[best]!!.sum() / confs[best]!!.size
        return VehicleTypeDecide.Decision(
            best,
            kotlin.math.round(mean * 10000.0) / 10000.0,
            st.modelId ?: "vt",
        )
    }
}
