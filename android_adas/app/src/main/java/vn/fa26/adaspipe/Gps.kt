package vn.fa26.adaspipe

import java.io.File

/** Port of adas.ego_speed.EgoSpeed (LaneTeach gps.csv: speed_mps interpolated at video_ms). */
class Gps(f: File, private val maxGapMs: Double = 2000.0, maxSpeedAcc: Double = 2.0) {
    private val t = ArrayList<Double>(); private val v = ArrayList<Double>()

    init {
        val lines = f.readLines()
        val hdr = lines.first().split(",")
        val iT = hdr.indexOf("video_ms"); val iV = hdr.indexOf("speed_mps"); val iA = hdr.indexOf("speed_acc_mps")
        for (ln in lines.drop(1)) {
            val p = ln.split(",")
            val tt = p.getOrNull(iT)?.toDoubleOrNull() ?: continue
            val vv = p.getOrNull(iV)?.toDoubleOrNull() ?: continue
            val acc = p.getOrNull(iA)?.toDoubleOrNull()
            if (acc != null && acc > maxSpeedAcc) continue
            if (t.isNotEmpty() && tt <= t.last()) continue
            t.add(tt); v.add(vv)
        }
    }

    fun at(ms: Double): Double? {
        if (t.isEmpty() || ms < t.first() || ms > t.last()) return null
        var i = t.binarySearch(ms)
        if (i >= 0) return v[i]
        i = -i - 1
        val t0 = t[i - 1]; val t1 = t[i]
        if (t1 - t0 > maxGapMs) return null
        val w = (ms - t0) / (t1 - t0)
        return v[i - 1] * (1 - w) + v[i] * w
    }
}
