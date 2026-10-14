package com.fa26ai71.adas.proto

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.util.AttributeSet
import android.view.View

data class OverlayState(
    val lanes: List<List<Pair<Float, Float>>> = emptyList(),
    val tracks: List<Track> = emptyList(),
    val leadId: Int? = null,
    val leadHeld: Boolean = false,
    val state: String = "UNKNOWN",
    val speedKmh: Double? = null,
    val speedSource: String? = null,
    val requiredGapM: Double? = null,
    val rangeM: Double? = null,
    val marginM: Double? = null,
    val ttcS: Double? = null,
    val showMetrics: Boolean = false,
    val showTraffic: Boolean = false,
    val fpsIn: Double = 0.0,
    val fpsOut: Double = 0.0,
    val detMs: Double = 0.0,
    val laneMs: Double = 0.0,
    val totalP50: Double = 0.0,
    val totalP95: Double = 0.0,
    val thermal: String = "",
    val batteryTempC: Float = 0f,
    val batteryPct: Int = 0,
    val throttle: String = "",
    val modelLabel: String = "yolov8s 320",
    val ortEp: String = "",
    val detectorPrecision: String = "",
    val ortThreads: Int = 0,
    val notice: String? = null,
    val noticeError: Boolean = false,
    val hudVisible: Boolean = false,
    val srcW: Int = 1280,
    val srcH: Int = 720,
    val fitCenter: Boolean = false,
)

class ProtoOverlayView @JvmOverloads constructor(
    context: Context, attrs: AttributeSet? = null,
) : View(context, attrs) {
    @Volatile var state = OverlayState()
        set(value) { field = value; postInvalidateOnAnimation() }

    /** Video / PC-stream frame drawn under HUD (camera preview unused in replay). */
    @Volatile var replayBackground: Bitmap? = null
        set(value) { field = value; postInvalidateOnAnimation() }

    private val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeWidth = 3f; color = Color.GREEN }
    private val decoPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE; strokeWidth = 1.5f; color = Color.GRAY
    }
    private val leadPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeWidth = 8f }
    private val lanePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeWidth = 4f; color = Color.CYAN }
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE; textSize = 36f }
    private val small = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE; textSize = 28f }
    private val banner = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(240, 192, 64); textSize = 30f; isFakeBoldText = true }
    private val noticePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE; textSize = 36f; isFakeBoldText = true }
    private val barPaint = Paint()

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val s = state
        val top = paddingTop.toFloat()
        val left = paddingLeft.toFloat()
        val vw = width
        val vh = height
        replayBackground?.let { bmp ->
            if (!bmp.isRecycled && vw > 0 && vh > 0) {
                val dest = if (s.fitCenter) {
                    val scale = minOf(vw.toFloat() / bmp.width, vh.toFloat() / bmp.height)
                    val dw = bmp.width * scale
                    val dh = bmp.height * scale
                    val dx = (vw - dw) / 2f
                    val dy = (vh - dh) / 2f
                    android.graphics.RectF(dx, dy, dx + dw, dy + dh)
                } else {
                    android.graphics.RectF(0f, 0f, vw.toFloat(), vh.toFloat())
                }
                canvas.drawBitmap(bmp, null, dest, null)
            }
        }
        fun map(x: Float, y: Float): Pair<Float, Float> =
            if (s.fitCenter) LaneCoords.fitCenter(x, y, s.srcW, s.srcH, vw, vh)
            else LaneCoords.fillCenter(x, y, s.srcW, s.srcH, vw, vh)
        for (lane in s.lanes) {
            if (lane.size < 2) continue
            val path = Path()
            val p0 = map(lane[0].first, lane[0].second)
            path.moveTo(p0.first, p0.second)
            for (i in 1 until lane.size) {
                val pi = map(lane[i].first, lane[i].second)
                path.lineTo(pi.first, pi.second)
            }
            canvas.drawPath(path, lanePaint)
        }
        val visible = s.tracks.filter { OverlayLabels.shouldDraw(it.box.className, s.showTraffic) }
        val desiredY = FloatArray(visible.size)
        val boxLeft = FloatArray(visible.size)
        val boxRight = FloatArray(visible.size)
        for (i in visible.indices) {
            val tr = visible[i]
            val tl = map(tr.box.x1, tr.box.y1)
            val br = map(tr.box.x2, tr.box.y2)
            desiredY[i] = (tl.second - 8f).coerceAtLeast(top + 40f)
            boxLeft[i] = tl.first
            boxRight[i] = br.first
        }
        val labelY = OverlayLabels.staggerYs(desiredY, boxLeft, boxRight)
        leadPaint.color = when (s.state) {
            "SAFE" -> Color.rgb(40, 200, 80)
            "TOO_CLOSE" -> Color.rgb(220, 40, 40)
            "UNCERTAIN" -> Color.rgb(240, 192, 64)
            else -> Color.YELLOW
        }
        for (i in visible.indices) {
            val tr = visible[i]
            val p = when {
                tr.decorative -> decoPaint
                tr.id == s.leadId -> leadPaint
                else -> boxPaint
            }
            val b = tr.box
            val tl = map(b.x1, b.y1)
            val br = map(b.x2, b.y2)
            canvas.drawRect(tl.first, tl.second, br.first, br.second, p)
            val label = OverlayLabels.formatTrackLabel(
                b.className, tr.id, tr.rangeM, tr.rangeSigmaM,
                held = tr.id == s.leadId && s.leadHeld,
                vehicleTypeLabel = if (tr.id == s.leadId) tr.vehicleTypeLabel else null,
            )
            canvas.drawText(label, tl.first, labelY[i], small)
        }
        if (s.hudVisible) {
            barPaint.color = when (s.state) {
                "SAFE" -> Color.rgb(20, 120, 40)
                "TOO_CLOSE" -> Color.rgb(160, 30, 30)
                "UNCERTAIN" -> Color.rgb(160, 120, 20)
                else -> Color.rgb(60, 60, 60)
            }
            canvas.drawRect(0f, top, width.toFloat(), top + 72f, barPaint)
            val hud = OverlayLabels.formatHud(
                s.state, s.speedKmh, s.speedSource, s.requiredGapM, s.rangeM, s.marginM,
                OverlayLabels.displayTtc(s.ttcS),
            )
            canvas.drawText(hud, left + 16f, top + 48f, textPaint)
            if (s.showMetrics) {
                val m = "in=%.1f out=%.1f det=%.0fms lane=%.0fms tot p50=%.0f p95=%.0f | %s bat=%.0fC %d%% thr=%s %s | ep=%s prec=%s thrds=%d".format(
                    s.fpsIn, s.fpsOut, s.detMs, s.laneMs, s.totalP50, s.totalP95,
                    s.thermal, s.batteryTempC, s.batteryPct, s.throttle, s.modelLabel,
                    s.ortEp, s.detectorPrecision, s.ortThreads,
                )
                canvas.drawText(m, left + 16f, top + 110f, small)
            }
        }
        canvas.drawText(
            "Research prototype - not a safety system",
            left + 16f,
            (height - paddingBottom - 24).toFloat(),
            banner,
        )
        s.notice?.let {
            noticePaint.color = if (s.noticeError) Color.rgb(255, 80, 80) else Color.WHITE
            canvas.drawText(it, left + 16f, height / 2f, noticePaint)
        }
    }
}
