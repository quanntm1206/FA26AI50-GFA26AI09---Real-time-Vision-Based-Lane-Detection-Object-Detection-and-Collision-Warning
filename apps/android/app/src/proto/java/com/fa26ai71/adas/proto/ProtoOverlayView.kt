package com.fa26ai71.adas.proto

import android.content.Context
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
    val state: String = "UNKNOWN",
    val speedKmh: Double? = null,
    val requiredGapM: Double? = null,
    val rangeM: Double? = null,
    val marginM: Double? = null,
    val ttcS: Double? = null,
    val showMetrics: Boolean = false,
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
    val notice: String? = null,
    val noticeError: Boolean = false,
    val hudVisible: Boolean = false,
    val srcW: Int = 1280,
    val srcH: Int = 720,
)

class ProtoOverlayView @JvmOverloads constructor(
    context: Context, attrs: AttributeSet? = null,
) : View(context, attrs) {
    @Volatile var state = OverlayState()
        set(value) { field = value; postInvalidateOnAnimation() }

    private val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeWidth = 3f; color = Color.GREEN }
    private val leadPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeWidth = 6f; color = Color.YELLOW }
    private val lanePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeWidth = 4f; color = Color.CYAN }
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE; textSize = 36f }
    private val small = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE; textSize = 28f }
    private val banner = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(240, 192, 64); textSize = 30f; isFakeBoldText = true }
    private val noticePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE; textSize = 36f; isFakeBoldText = true }
    private val barPaint = Paint()

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val s = state
        val sx = width.toFloat() / s.srcW.coerceAtLeast(1)
        val sy = height.toFloat() / s.srcH.coerceAtLeast(1)
        val top = paddingTop.toFloat()
        val left = paddingLeft.toFloat()
        for (lane in s.lanes) {
            if (lane.size < 2) continue
            val path = Path()
            path.moveTo(lane[0].first * sx, lane[0].second * sy)
            for (i in 1 until lane.size) path.lineTo(lane[i].first * sx, lane[i].second * sy)
            canvas.drawPath(path, lanePaint)
        }
        for (t in s.tracks) {
            val p = if (t.id == s.leadId) leadPaint else boxPaint
            val b = t.box
            canvas.drawRect(b.x1 * sx, b.y1 * sy, b.x2 * sx, b.y2 * sy, p)
            val rng = t.rangeM
            val sig = t.rangeSigmaM
            val label = if (rng != null) {
                if (sig != null) "%s %d %.1f±%.1f m".format(b.className, t.id, rng, sig)
                else "%s %d %.1f m".format(b.className, t.id, rng)
            } else "%s %d".format(b.className, t.id)
            canvas.drawText(label, b.x1 * sx, (b.y1 * sy - 8f).coerceAtLeast(top + 40f), small)
        }
        if (s.hudVisible) {
            barPaint.color = when (s.state) {
                "SAFE" -> Color.rgb(20, 120, 40)
                "TOO_CLOSE" -> Color.rgb(160, 30, 30)
                "UNCERTAIN" -> Color.rgb(160, 120, 20)
                else -> Color.rgb(60, 60, 60)
            }
            canvas.drawRect(0f, top, width.toFloat(), top + 72f, barPaint)
            val parts = ArrayList<String>()
            parts += s.state
            s.speedKmh?.let { parts += "%.0f km/h".format(it) }
            s.requiredGapM?.let { parts += "req=%.1fm".format(it) }
            s.rangeM?.let { parts += "rng=%.1fm".format(it) }
            s.marginM?.let { parts += "mrg=%.1fm".format(it) }
            s.ttcS?.let { parts += "TTC=%.1fs".format(it) }
            canvas.drawText(parts.joinToString("  "), left + 16f, top + 48f, textPaint)
            if (s.showMetrics) {
                val m = "in=%.1f out=%.1f det=%.0fms lane=%.0fms tot p50=%.0f p95=%.0f | %s bat=%.0fC %d%% thr=%s %s".format(
                    s.fpsIn, s.fpsOut, s.detMs, s.laneMs, s.totalP50, s.totalP95,
                    s.thermal, s.batteryTempC, s.batteryPct, s.throttle, s.modelLabel,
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
