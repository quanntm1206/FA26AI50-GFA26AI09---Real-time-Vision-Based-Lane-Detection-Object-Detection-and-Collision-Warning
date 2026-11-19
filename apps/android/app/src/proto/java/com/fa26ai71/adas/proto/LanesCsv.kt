package com.fa26ai71.adas.proto

/**
 * lanes.csv (lane_smooth=v2 headless runs): one row per new lane result, read by scripts/phone/score_g3_frame.py.
 * Lanes are the ones the pipeline uses for warnings (not the HUD-interpolated ones), in image pixels of the bitmap the lane
 * model saw: points `x:y` joined by `;`, lanes joined by `|`, 1 decimal.
 *
 * Amendment 6 (VP): [HEADER_VP] / [rowVp] add two trailing columns vp_x, vp_y = the vanishing point of the VanishingPoint estimator
 * when the row was written (1 decimal, pixels of the same bitmap; empty while the estimator has not seen a frame). The existing
 * columns are unchanged, readers that pick columns by name (csv.DictReader) do not notice them. [LaneLog] writes this form.
 */
object LanesCsv {
    const val HEADER = "seq,video_ms,img_w,img_h,n_lanes,lanes"
    const val HEADER_VP = "$HEADER,vp_x,vp_y"

    fun row(seq: Long, videoMs: Long?, imgW: Int, imgH: Int, lanes: List<List<Pair<Float, Float>>>): String {
        val enc = lanes.joinToString("|") { ln ->
            ln.joinToString(";") { (x, y) -> "%.1f:%.1f".format(java.util.Locale.US, x, y) }
        }
        return listOf(seq, videoMs ?: "", imgW, imgH, lanes.size, enc).joinToString(",")
    }

    /** [row] + ",vp_x,vp_y" (1 decimal each, empty for null). */
    fun rowVp(
        seq: Long, videoMs: Long?, imgW: Int, imgH: Int, lanes: List<List<Pair<Float, Float>>>, vpX: Float?, vpY: Float?,
    ): String = row(seq, videoMs, imgW, imgH, lanes) + "," + vpCell(vpX) + "," + vpCell(vpY)

    private fun vpCell(v: Float?): String = if (v == null) "" else "%.1f".format(java.util.Locale.US, v)
}
