package com.fa26ai71.adas.proto

/**
 * lanes.csv (lane_smooth=v2 headless runs): one row per new lane result, read by scripts/phone/score_g3_frame.py.
 * Lanes are the ones the pipeline uses for warnings (not the HUD-interpolated ones), in image pixels of the bitmap the lane
 * model saw: points `x:y` joined by `;`, lanes joined by `|`, 1 decimal.
 */
object LanesCsv {
    const val HEADER = "seq,video_ms,img_w,img_h,n_lanes,lanes"

    fun row(seq: Long, videoMs: Long?, imgW: Int, imgH: Int, lanes: List<List<Pair<Float, Float>>>): String {
        val enc = lanes.joinToString("|") { ln ->
            ln.joinToString(";") { (x, y) -> "%.1f:%.1f".format(java.util.Locale.US, x, y) }
        }
        return listOf(seq, videoMs ?: "", imgW, imgH, lanes.size, enc).joinToString(",")
    }
}
