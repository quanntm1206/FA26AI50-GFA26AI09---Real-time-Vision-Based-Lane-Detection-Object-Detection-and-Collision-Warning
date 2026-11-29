package com.fa26ai71.adas.proto

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.DashPathEffect
import android.graphics.Paint
import android.graphics.Path
import android.media.AudioManager
import android.media.ToneGenerator
import android.util.AttributeSet
import android.view.View
import kotlin.math.sqrt

data class EgoMarkStyle(
    val points: List<Pair<Float, Float>>,
    val type: String?,
    val multiplicity: String?,
    val color: String?,
)

/** amendment 80: the right-wheel path overlay; [cal] null = enabled but no calibration stored. */
data class RightPathHud(
    val cal: VirtualLaneCalibration.Result?, val active: Boolean, val box: DetBox?,
    /** addendum_80h: the calibration was not measured (replay demo); said on the picture. */
    val assumed: Boolean = false,
)

data class OverlayState(
    /** Lanes to draw: last result / HUD lanes, or with lane_hud_smooth=on (amendment 5, HS) the smoothed HUD lanes; [egoMarks] hold the same point lists, so those lanes are drawn once, styled. */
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
    val egoMarks: List<EgoMarkStyle> = emptyList(),
    val laneState: String? = null,
    val laneBanner: String? = null,
    /** box_smooth=on (amendment 4, B1): the boxes to draw (smoothed, plus recently missed ones at half opacity) instead of [tracks]; null = draw [tracks]. */
    val smoothed: List<SmoothedTrack>? = null,
    /** cutin=on (amendment 5, CI): tracks with an active cut-in warning (orange box + "CUT-IN"), and the number of cut-in events so far (a rise = one beep). */
    val cutInIds: Set<Int> = emptySet(),
    val cutInSeq: Long = 0L,
    /**
     * lane_virtual=on (amendment 6, VL): the virtual corridor and how much of it is drawn (0 = none .. 1 = fully, [VirtualFallback]). While
     * [virtualAlpha] > 0 it is drawn dashed cyan with a thin horizon line at its vanishing point and the real lanes are not drawn.
     */
    val virtualLane: com.fa26ai71.adas.marking.VirtualLane? = null,
    val virtualAlpha: Float = 0f,
    /** Vanishing point marker (x, y in source pixels) of the setup screen ([CalibrationActivity]); null = none. */
    val vpMarker: Pair<Float, Float>? = null,
    /** prototype_v2_alerts: the alert tier (AlertTiers.Tier name) and the lead TTC / range shown in its banner. */
    val alertTier: String = "NONE",
    val alertTtcS: Double? = null,
    val alertRangeM: Double? = null,
    /** addendum_80d: live camera = no flashing; near = very close without a time to collision. */
    val alertSteady: Boolean = false,
    val alertNear: Boolean = false,
    /** addendum_80f: banner words of a live run; null = the default text of the tier. */
    val alertText: String? = null,
    /** amendment 80: null = feature off. */
    val rightPath: RightPathHud? = null,
    /** Field status line of a live camera run (FieldCheck.status); null = none. */
    val fieldStatus: String? = null,
    val fieldAlert: Boolean = false,
)

class ProtoOverlayView @JvmOverloads constructor(
    context: Context, attrs: AttributeSet? = null,
) : View(context, attrs) {
    @Volatile var state = OverlayState()
        set(value) {
            // cut-in beep: once per event (the event counter rose), never on the frames that keep the warning
            if (value.cutInSeq > lastCutInSeq) beepCutIn()
            lastCutInSeq = value.cutInSeq
            field = value; postInvalidateOnAnimation()
        }

    private var lastCutInSeq = 0L
    private var tone: ToneGenerator? = null

    /** The beep of the lane-crossing warning of the main app (MainActivity: TONE_PROP_BEEP2, 300 ms); the proto build has no other warning sound. */
    private fun beepCutIn() {
        val t = tone ?: runCatching { ToneGenerator(AudioManager.STREAM_MUSIC, 100) }.getOrNull()?.also { tone = it }
        runCatching { t?.startTone(ToneGenerator.TONE_PROP_BEEP2, 300) }
    }

    override fun onDetachedFromWindow() {
        tone?.release()
        tone = null
        super.onDetachedFromWindow()
    }

    /** Video / PC-stream frame drawn under HUD (camera preview unused in replay). */
    @Volatile var replayBackground: Bitmap? = null
        set(value) { field = value; postInvalidateOnAnimation() }

    private val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeWidth = 3f; color = Color.GREEN }
    private val decoPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE; strokeWidth = 1.5f; color = Color.GRAY
    }
    private val leadPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeWidth = 8f }
    /** cut-in warning: orange box and label (amendment 5, CI) */
    private val cutInPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE; strokeWidth = 8f; color = Color.rgb(255, 140, 0)
    }
    private val cutInText = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(255, 140, 0); textSize = 28f; isFakeBoldText = true }
    private val lanePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeWidth = 4f; color = Color.CYAN }
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE; textSize = 36f }
    private val small = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE; textSize = 28f }
    private val banner = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(240, 192, 64); textSize = 30f; isFakeBoldText = true }
    private val noticePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE; textSize = 36f; isFakeBoldText = true }
    private val barPaint = Paint()
    /** virtual corridor (amendment 6, VL): dashed cyan, alpha by the fade; horizon: thin solid cyan */
    private val virtualPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE; strokeWidth = 5f; color = Color.CYAN; pathEffect = DashPathEffect(floatArrayOf(28f, 18f), 0f)
    }
    private val horizonPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeWidth = 2f; color = Color.CYAN }
    private val vpPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeWidth = 4f; color = Color.YELLOW }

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
        // amendment 6 (VL): while the virtual corridor is on screen the real lanes are not drawn
        val virtual = s.virtualLane?.takeIf { s.virtualAlpha > 0f }
        if (virtual == null) {
            for (lane in s.lanes) {
                if (lane.size < 2) continue
                if (s.egoMarks.any { it.points == lane }) continue
                val path = Path()
                val p0 = map(lane[0].first, lane[0].second)
                path.moveTo(p0.first, p0.second)
                for (i in 1 until lane.size) {
                    val pi = map(lane[i].first, lane[i].second)
                    path.lineTo(pi.first, pi.second)
                }
                canvas.drawPath(path, lanePaint)
            }
            for (ego in s.egoMarks) {
                drawEgoMark(canvas, ego, ::map)
            }
        } else {
            drawVirtual(canvas, virtual, s.virtualAlpha, ::map)
        }
        s.vpMarker?.let { (vx, vy) ->
            val c = map(vx, vy)
            canvas.drawCircle(c.first, c.second, 14f, vpPaint)
            canvas.drawLine(c.first - 24f, c.second, c.first + 24f, c.second, vpPaint)
            canvas.drawLine(c.first, c.second - 24f, c.first, c.second + 24f, vpPaint)
        }
        val drawn = s.smoothed ?: s.tracks.map { SmoothedTrack(it) }
        val visible = drawn.filter { OverlayLabels.shouldDraw(it.track.box.className, s.showTraffic) }
        val desiredY = FloatArray(visible.size)
        val boxLeft = FloatArray(visible.size)
        val boxRight = FloatArray(visible.size)
        for (i in visible.indices) {
            val tr = visible[i].track
            val tl = map(tr.box.x1, tr.box.y1)
            val br = map(tr.box.x2, tr.box.y2)
            desiredY[i] = (tl.second - 8f).coerceAtLeast(top + 40f)
            boxLeft[i] = tl.first
            boxRight[i] = br.first
        }
        val labelY = OverlayLabels.staggerYs(desiredY, boxLeft, boxRight)
        val tone = OverlayLabels.gapTone(s.state, s.speedKmh)
        leadPaint.color = when (tone) {
            OverlayLabels.GapTone.CLEAR -> Color.rgb(40, 200, 80)
            OverlayLabels.GapTone.CLOSE -> Color.rgb(240, 150, 0)
            OverlayLabels.GapTone.UNSURE -> Color.rgb(240, 192, 64)
            else -> Color.YELLOW
        }
        for (i in visible.indices) {
            val tr = visible[i].track
            val cut = tr.id in s.cutInIds
            val p = when {
                cut -> cutInPaint
                tr.decorative -> decoPaint
                tr.id == s.leadId -> leadPaint
                else -> boxPaint
            }
            // a box kept from an earlier frame (box_smooth) is drawn at half opacity, box and label alike
            val a = (visible[i].alpha.coerceIn(0f, 1f) * 255f).toInt()
            val b = tr.box
            val tl = map(b.x1, b.y1)
            val br = map(b.x2, b.y2)
            val textPaint2 = if (cut) cutInText else small
            if (a < 255) { p.alpha = a; textPaint2.alpha = a }
            canvas.drawRect(tl.first, tl.second, br.first, br.second, p)
            val label = OverlayLabels.formatTrackLabel(
                b.className, tr.id, tr.rangeM, tr.rangeSigmaM,
                held = tr.id == s.leadId && s.leadHeld,
                vehicleTypeLabel = if (tr.id == s.leadId) tr.vehicleTypeLabel else null,
            )
            canvas.drawText(if (cut) "CUT-IN $label" else label, tl.first, labelY[i], textPaint2)
            if (a < 255) { p.alpha = 255; textPaint2.alpha = 255 }
        }
        if (s.hudVisible) {
            barPaint.color = when (OverlayLabels.gapTone(s.state, s.speedKmh)) {
                OverlayLabels.GapTone.CLEAR -> Color.rgb(55, 75, 95)
                OverlayLabels.GapTone.CLOSE -> Color.rgb(140, 95, 0)
                OverlayLabels.GapTone.UNSURE -> Color.rgb(160, 120, 20)
                else -> Color.rgb(60, 60, 60)
            }
            canvas.drawRect(0f, top, width.toFloat(), top + 72f, barPaint)
            val hudBase = OverlayLabels.formatHud(
                s.state, s.speedKmh, s.speedSource, s.requiredGapM, s.rangeM, s.marginM,
                OverlayLabels.displayTtc(s.ttcS),
            )
            val hud = if (s.laneState.isNullOrBlank()) hudBase else "$hudBase | lane=${s.laneState}"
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
        // field status: right end of the top bar
        s.fieldStatus?.let { line ->
            fieldPaint.color = if (s.fieldAlert) Color.rgb(255, 90, 70) else Color.rgb(150, 255, 150)
            val w = fieldPaint.measureText(line)
            fieldBack.color = Color.argb(215, 0, 0, 0)
            canvas.drawRect(width - w - 40f, top + 8f, width - 8f, top + 64f, fieldBack)
            canvas.drawText(line, width - w - 24f, top + 48f, fieldPaint)
        }
        s.laneBanner?.let { b ->
            barPaint.color = Color.argb(180, 20, 20, 20)
            canvas.drawRect(0f, top + 72f, width.toFloat(), top + 128f, barPaint)
            noticePaint.color = Color.rgb(255, 200, 60)
            canvas.drawText(b, left + 16f, top + 112f, noticePaint)
        }
        s.rightPath?.let { drawRightPath(canvas, it, top, ::map) }
        drawAlert(canvas, s, top)
        canvas.drawText(
            "Research prototype - not a safety system  |  Cảnh báo khẩn = TTC ≤ 1.5 s, chưa đạt gate amendment 64",
            left + 16f,
            (height - paddingBottom - 24).toFloat(),
            banner,
        )
        s.notice?.let {
            noticePaint.color = if (s.noticeError) Color.rgb(255, 80, 80) else Color.WHITE
            canvas.drawText(it, left + 16f, height / 2f, noticePaint)
        }
    }

    private val fieldPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { textSize = 34f; isFakeBoldText = true }
    private val fieldBack = Paint()
    private val pathPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeWidth = 5f }
    private val pathText = Paint(Paint.ANTI_ALIAS_FLAG).apply { textSize = 40f; isFakeBoldText = true; textAlign = Paint.Align.RIGHT }

    /** amendment 80: the two wheel paths; on a warning the right one and the object turn orange, with a banner on the right side. */
    private fun drawRightPath(canvas: Canvas, r: RightPathHud, top: Float, map: (Float, Float) -> Pair<Float, Float>) {
        val cal = r.cal
        if (cal == null) {
            pathText.color = Color.rgb(240, 192, 64)
            canvas.drawText("Đường bánh phải: chưa Setup lane ảo", width - 24f, height - 210f, pathText)
            return
        }
        val bottom = cal.imageH.toFloat()
        val far = cal.vpY + 0.2f * (bottom - cal.vpY)
        for (right in listOf(false, true)) {
            val x = if (right) cal.xRight else cal.xLeft
            val a = map(x, bottom)
            val b = map(RightPathGeom.edgeX(cal, x, far), far)
            pathPaint.color = if (right && r.active) Color.rgb(255, 120, 0) else Color.argb(190, 190, 140, 255)
            pathPaint.strokeWidth = if (right && r.active) 12f else 5f
            canvas.drawLine(a.first, a.second, b.first, b.second, pathPaint)
        }
        if (r.assumed) {
            pathText.color = Color.argb(230, 200, 170, 255)
            val size = pathText.textSize
            pathText.textSize = 30f
            canvas.drawText("Vệt bánh xe: giá trị giả định", width - 24f, height - 210f, pathText)
            pathText.textSize = size
        }
        if (!r.active) return
        r.box?.let {
            val tl = map(it.x1, it.y1)
            val br = map(it.x2, it.y2)
            pathPaint.color = Color.rgb(255, 120, 0)
            pathPaint.strokeWidth = 10f
            canvas.drawRect(tl.first, tl.second, br.first, br.second, pathPaint)
        }
        pathPaint.style = Paint.Style.FILL
        pathPaint.color = Color.argb(225, 255, 120, 0)
        canvas.drawRect(width - pathText.measureText("VẬT BÊN PHẢI ▶") - 64f, top + 250f, width - 24f, top + 330f, pathPaint)
        pathPaint.style = Paint.Style.STROKE
        pathText.color = Color.BLACK
        canvas.drawText("VẬT BÊN PHẢI ▶", width - 44f, top + 305f, pathText)
    }

    private val alertBorder = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeWidth = 22f }
    private val alertFill = Paint()
    private val alertText = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE; textSize = 64f; isFakeBoldText = true; textAlign = Paint.Align.CENTER }

    /** prototype_v2_alerts: full-screen border + big banner by tier; IMMINENT flashes at 2 Hz (redraws itself while active). */
    private fun drawAlert(canvas: Canvas, s: OverlayState, top: Float) {
        val tier = s.alertTier
        if (tier == "NONE") return
        val ttc = s.alertTtcS?.takeIf { it.isFinite() && it < 99 }?.let { "  %.1f s".format(it) }
            ?: if (s.alertNear && tier == "IMMINENT") "  · RẤT GẦN" else ""
        val (color, text) = when (tier) {
            "IMMINENT" -> Color.rgb(230, 30, 30) to "ĐANG GẦN XE TRƯỚC$ttc"     // addendum_b (was "PHANH!")
            "ADVISORY" -> Color.rgb(245, 190, 20) to "CHÚ Ý XE TRƯỚC$ttc"
            "TAILGATE" -> Color.rgb(40, 120, 230) to "GIỮ KHOẢNG CÁCH" + (s.alertRangeM?.let { "  %.0f m".format(it) } ?: "")
            else -> return
        }
        val flashOff = !s.alertSteady && tier == "IMMINENT" && (System.currentTimeMillis() / 250) % 2 == 1L     // 2 Hz (addendum_b)
        if (!flashOff) {
            alertBorder.color = color
            canvas.drawRect(11f, 11f, width - 11f, height - 11f, alertBorder)
            alertFill.color = Color.argb(215, Color.red(color), Color.green(color), Color.blue(color))
            val y0 = top + 140f
            canvas.drawRect(width * 0.15f, y0, width * 0.85f, y0 + 96f, alertFill)
            alertText.color = if (tier == "ADVISORY") Color.BLACK else Color.WHITE
            val words = s.alertText ?: text
            val size = alertText.textSize
            val room = width * 0.68f
            if (alertText.measureText(words) > room) alertText.textSize = size * room / alertText.measureText(words)
            canvas.drawText(words, width / 2f, y0 + 70f, alertText)
            alertText.textSize = size
        }
        if (tier == "IMMINENT" && !s.alertSteady) postInvalidateDelayed(60)
    }

    /** Virtual corridor: both boundaries dashed cyan and the horizon row (the VP row) across the frame, all at [alpha] (0..1). */
    private fun drawVirtual(
        canvas: Canvas,
        vl: com.fa26ai71.adas.marking.VirtualLane,
        alpha: Float,
        map: (Float, Float) -> Pair<Float, Float>,
    ) {
        val a = (alpha.coerceIn(0f, 1f) * 255f).toInt()
        virtualPaint.alpha = a
        horizonPaint.alpha = a
        val (left, right) = vl.lines(10f)
        for (ln in listOf(left, right)) {
            if (ln.size < 2) continue
            val path = Path()
            val p0 = map(ln[0].first, ln[0].second)
            path.moveTo(p0.first, p0.second)
            for (i in 1 until ln.size) {
                val pi = map(ln[i].first, ln[i].second)
                path.lineTo(pi.first, pi.second)
            }
            canvas.drawPath(path, virtualPaint)
        }
        val h0 = map(0f, vl.y0)
        val h1 = map(vl.imageW.toFloat(), vl.y0)
        canvas.drawLine(h0.first, h0.second, h1.first, h1.second, horizonPaint)
    }

    private fun drawEgoMark(
        canvas: Canvas,
        ego: EgoMarkStyle,
        map: (Float, Float) -> Pair<Float, Float>,
    ) {
        if (ego.points.size < 2) return
        val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = 5f
            color = when {
                ego.type == null -> Color.GRAY
                ego.color == "yellow" -> Color.rgb(240, 200, 40)
                else -> Color.WHITE
            }
        }
        val mapped = ego.points.map { map(it.first, it.second) }
        when {
            ego.multiplicity == "double" -> {
                drawOffsetPolyline(canvas, mapped, paint, -4f)
                drawOffsetPolyline(canvas, mapped, paint, 4f)
            }
            ego.type == "broken" -> drawDashedPolyline(canvas, mapped, paint)
            else -> drawSolidPolyline(canvas, mapped, paint)
        }
    }

    private fun drawSolidPolyline(canvas: Canvas, pts: List<Pair<Float, Float>>, paint: Paint) {
        val path = Path()
        path.moveTo(pts[0].first, pts[0].second)
        for (i in 1 until pts.size) path.lineTo(pts[i].first, pts[i].second)
        canvas.drawPath(path, paint)
    }

    private fun drawDashedPolyline(canvas: Canvas, pts: List<Pair<Float, Float>>, paint: Paint) {
        var draw = true
        var remain = 24f
        for (i in 0 until pts.size - 1) {
            var x0 = pts[i].first; var y0 = pts[i].second
            val x1 = pts[i + 1].first; val y1 = pts[i + 1].second
            var dx = x1 - x0; var dy = y1 - y0
            var seg = sqrt(dx * dx + dy * dy)
            if (seg < 1e-3f) continue
            dx /= seg; dy /= seg
            while (seg > 0f) {
                val step = minOf(remain, seg)
                val nx = x0 + dx * step
                val ny = y0 + dy * step
                if (draw) canvas.drawLine(x0, y0, nx, ny, paint)
                x0 = nx; y0 = ny
                seg -= step
                remain -= step
                if (remain <= 0f) {
                    remain = 24f
                    draw = !draw
                }
            }
        }
    }

    private fun drawOffsetPolyline(
        canvas: Canvas,
        pts: List<Pair<Float, Float>>,
        paint: Paint,
        offset: Float,
    ) {
        if (pts.size < 2) return
        val out = ArrayList<Pair<Float, Float>>(pts.size)
        for (i in pts.indices) {
            val (x, y) = pts[i]
            val (tx, ty) = when (i) {
                0 -> {
                    val dx = pts[1].first - x; val dy = pts[1].second - y
                    val len = sqrt(dx * dx + dy * dy).coerceAtLeast(1e-3f)
                    -dy / len to dx / len
                }
                pts.lastIndex -> {
                    val dx = x - pts[i - 1].first; val dy = y - pts[i - 1].second
                    val len = sqrt(dx * dx + dy * dy).coerceAtLeast(1e-3f)
                    -dy / len to dx / len
                }
                else -> {
                    val dx = pts[i + 1].first - pts[i - 1].first
                    val dy = pts[i + 1].second - pts[i - 1].second
                    val len = sqrt(dx * dx + dy * dy).coerceAtLeast(1e-3f)
                    -dy / len to dx / len
                }
            }
            out += (x + tx * offset) to (y + ty * offset)
        }
        drawSolidPolyline(canvas, out, paint)
    }
}
