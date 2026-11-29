package com.fa26ai71.adas.proto.depth

import kotlin.math.max

/** One tracked object of a frame for D5: track id, KITTI prior class (Car, Van, Truck, Tram, Pedestrian, Cyclist) and box in source pixels. */
data class D5Object(val trackId: Int, val priorCls: String, val x1: Double, val y1: Double, val x2: Double, val y2: Double)

/** Intrinsics and size of the frame the boxes live in (px). */
data class D5Cam(val fx: Double, val fy: Double, val cx: Double, val cy: Double, val imgW: Double, val imgH: Double)

/**
 * Online D5 depth, port of dtt.v13.online.OnlineDepth mode "math" (boxes only, no image, no ONNX): D4 ladder depth with the ground-cue
 * offset self-calibrated label-free from the detections seen so far (every calib_every_frames frames once min_dets are buffered),
 * then one TrackDepth (HybridEKF on ln Z) per track id. Frames must be fed in time order.
 */
class RangeD5(private val p: D5Params, fps: Double = 10.0) {
    private val ladder = LadderD4(p)
    private val buf = ArrayDeque<LadderDet>()
    private var nFrames = 0
    private val alphaDt = 1.0 / fps

    private class Entry(val depth: TrackDepth, var tS: Double)

    private val tracks = HashMap<Int, Entry>()

    /** True once the offsets were self-calibrated at least once (OnlineDepth.calibrated). */
    var calibrated: Boolean = false
        private set

    /** (z, sigma_log) of D4 for the objects of the last [estimate] call, under the parameters used for that frame. */
    internal var lastD4: List<Pair<Double, Double>> = emptyList()
        private set

    /** Ground-cue offsets of mode D4 in force: camera key (dtt.v6.camera_key) -> offset. */
    fun offsets(): Map<String, Double> = ladder.offsets

    fun reset() {
        ladder.reset()
        buf.clear()
        nFrames = 0
        calibrated = false
        tracks.clear()
        lastD4 = emptyList()
    }

    /** OnlineDepth._calibrate for mode math (not a fixed parameter set). */
    private fun calibrate(dets: List<LadderDet>) {
        val c = p.depth
        for (d in dets) {
            buf.addLast(d)
            if (buf.size > c.calibWindow) buf.removeFirst()
        }
        nFrames += 1
        if (buf.size >= c.minDets && (!calibrated || nFrames % c.calibEveryFrames == 0)) {
            ladder.selfCalibrate(buf.toList(), c.minDets)
            calibrated = true
        }
    }

    /** D5 depth z (m) of every object of the frame at time tS (s); NaN where no depth could be computed. An empty frame changes no state. */
    fun estimate(tS: Double, objects: List<D5Object>, cam: D5Cam): List<Double> {
        if (objects.isEmpty()) {
            lastD4 = emptyList()
            return emptyList()
        }
        val key = cameraKey(cam.fy, cam.cy)
        val dets = objects.map { o ->
            LadderDet(o.x1, o.y1, o.x2, o.y2, o.priorCls, cam.fx, cam.fy, cam.cy, cam.imgW, cam.imgH, key)
        }
        calibrate(dets)
        val d4 = ArrayList<Pair<Double, Double>>(objects.size)
        val out = ArrayList<Double>(objects.size)
        for (i in objects.indices) {
            val o = objects[i]
            val (z, s) = ladder.depth(dets[i])
            d4.add(z to s)
            val e = tracks.getOrPut(o.trackId) { Entry(TrackDepth(p.ekf, p.depth.kappa, p.depth.floor, alphaDt), tS) }
            e.tS = tS
            val h = max(o.y2 - o.y1, 1.0)
            val hint = cam.fy * (p.priorsM[o.priorCls] ?: D5Params.DEFAULT_H) / h
            val st = e.depth.step(tS, max(o.x2 - o.x1, 1.0), h, hint, z, s)
            out.add(if (st.z.isFinite()) st.z else z)
        }
        lastD4 = d4
        return out
    }

    /** Drops the filters of tracks not seen for more than maxAgeS seconds. */
    fun prune(tNow: Double, maxAgeS: Double) {
        tracks.entries.removeAll { tNow - it.value.tS > maxAgeS }
    }
}
