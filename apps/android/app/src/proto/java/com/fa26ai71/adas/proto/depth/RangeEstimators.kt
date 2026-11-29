package com.fa26ai71.adas.proto.depth

import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max

/** fy, principal row cy (px), image height and camera height above the road (m) of the frames being ranged. */
data class CamIntrinsics(val fy: Double, val cy: Double, val imgH: Int, val camH: Double)

/** One detection of a frame, in source-image pixels. */
data class RangeInput(val trackId: Int, val cls: String, val x1: Double, val y1: Double, val x2: Double, val y2: Double) {
    /** Box height as the reference uses it: max(y2 - y1, 1). */
    val hPx: Double get() = max(y2 - y1, 1.0)
}

/** rangeM = distance from the camera to the near face (m), null when the class has no prior; fucStatus only for FUc. */
data class RangeResult(val rangeM: Double?, val fucStatus: String? = null)

/** Distance of every detection of one frame. Frame-level because FUc keeps a running camera offset over all detections. */
interface RangeEstimator {
    val name: String
    fun estimate(objects: List<RangeInput>, cam: CamIntrinsics): List<RangeResult>
    fun reset() {}
}

/** V2-M: Z = f_y * H_near[class] / h (dtt.geometry.z_from_height with the priors_near_v2m.json prior). */
class RangeV2M(private val p: DepthTtcParams) : RangeEstimator {
    override val name = "v2m"
    override fun estimate(objects: List<RangeInput>, cam: CamIntrinsics): List<RangeResult> =
        objects.map { o -> RangeResult(p.heightM(o.cls)?.let { cam.fy * it / o.hPx }) }
}

/**
 * FUc online, port of ADAS_Pipeline_v1 adas.range_fusion.GroundFusion (exp/range-v6..v7) on dtt.geometry.ground_plane_z and
 * dtt.fusion.fuse_log: running median of log(Z_gp / Z_V2M) over the last offsetWindow usable detections is the camera offset;
 * V2-M until offsetMinN detections (warmup) and while exp(offset) is outside [ratioLo, ratioHi] (offset_rejected); otherwise
 * inverse-variance log fusion of V2-M and Z_gp * exp(-offset) (fused).
 */
class RangeFuc(private val p: DepthTtcParams) : RangeEstimator {
    override val name = "fuc"
    private val logs = ArrayDeque<Double>()
    private val logLo = ln(max(p.fuc.ratioLo, 1e-12))
    private val logHi = ln(p.fuc.ratioHi)

    override fun reset() = logs.clear()

    fun offset(): Double? {
        if (logs.size < p.fuc.offsetMinN) return null
        val s = logs.sorted()
        val n = s.size
        return if (n % 2 == 1) s[n / 2] else (s[n / 2 - 1] + s[n / 2]) / 2.0
    }

    override fun estimate(objects: List<RangeInput>, cam: CamIntrinsics): List<RangeResult> {
        if (objects.isEmpty()) return emptyList()
        val f = p.fuc
        val zv = objects.map { o -> p.heightM(o.cls)?.let { cam.fy * it / o.hPx } }
        val zg = objects.map { o ->
            val dy = o.y2 - (cam.cy + f.horizonOffsetPx)
            if (dy > f.gpMinPx && o.y2 < cam.imgH - f.gpBottomEdgePx) cam.fy * cam.camH / dy else Double.NaN
        }
        for (i in objects.indices) {
            val v = zv[i] ?: continue
            if (!zg[i].isNaN() && objects[i].y2 - objects[i].y1 >= f.minDetBoxHPx) {
                logs.addLast(ln(zg[i] / v))
                if (logs.size > f.offsetWindow) logs.removeFirst()
            }
        }
        val off = offset()
        val status = when {
            off == null -> "warmup"
            off in logLo..logHi -> "fused"
            else -> "offset_rejected"
        }
        return objects.indices.map { i ->
            val v = zv[i]
            if (status != "fused" || v == null) RangeResult(v, status)
            else RangeResult(fuseLog(v, if (zg[i].isNaN()) Double.NaN else zg[i] * exp(-off!!)), status)
        }
    }

    /** dtt.fusion.fuse_log for the two cues (V2-M always present; NaN ground cue drops out). */
    private fun fuseLog(zV2m: Double, zGp: Double): Double {
        var num = 0.0
        var den = 0.0
        for ((z, c) in listOf(zV2m to p.fuc.cueV2m, zGp to p.fuc.cueGpc)) {
            val zc = z * exp(-c.bias)
            if (zc.isNaN() || zc <= 0.0) continue
            val s = max(c.a + c.b * zc, c.sigmaMin)
            val w = 1.0 / (s * s)
            num += w * ln(zc)
            den += w
        }
        return if (den > 0) exp(num / den) else Double.NaN
    }
}
