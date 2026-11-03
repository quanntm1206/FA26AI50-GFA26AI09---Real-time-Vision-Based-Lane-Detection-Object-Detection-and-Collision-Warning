package com.fa26ai71.adas.teach

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.DashPathEffect
import android.graphics.Path
import android.graphics.Paint
import android.util.AttributeSet
import android.view.View
import com.fa26ai71.adas.marking.MarkDecision
import com.fa26ai71.adas.marking.MarkingFrame
import com.fa26ai71.adas.marking.MarkingRuntime

/** Draws detected lines, the processing crop and the taught columns over a FIT_CENTER preview of the same frame size. */
class LaneOverlayView @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) : View(context, attrs) {
    @Volatile var imageWidth = 0
    @Volatile var imageHeight = 0
    @Volatile var lines: List<List<Pt>> = emptyList()
    @Volatile var crop: CropSpec? = null
    @Volatile var profile: TeachProfile? = null
    @Volatile var marking: MarkingFrame? = null

    private val linePaint = Paint().apply { color = Color.rgb(60, 220, 120); strokeWidth = 6f; style = Paint.Style.STROKE; isAntiAlias = true }
    private val cropPaint = Paint().apply { color = Color.argb(160, 255, 255, 255); strokeWidth = 2f; style = Paint.Style.STROKE }
    private val touchPaint = Paint().apply { color = Color.rgb(255, 70, 60); strokeWidth = 8f }
    private val centerPaint = Paint().apply { color = Color.rgb(80, 160, 255); strokeWidth = 8f }
    private val horizonPaint = Paint().apply { color = Color.rgb(255, 210, 0); strokeWidth = 3f; pathEffect = DashPathEffect(floatArrayOf(24f, 12f), 0f) }
    private val textPaint = Paint().apply { color = Color.WHITE; textSize = 40f; isFakeBoldText = true; isAntiAlias = true; setShadowLayer(6f, 0f, 0f, Color.BLACK) }

    private fun markPaint(d: MarkDecision): Paint = Paint().apply {
        style = Paint.Style.STROKE; isAntiAlias = true; strokeWidth = 14f
        when (d.type) {
            "solid" -> color = Color.rgb(255, 60, 60)
            "broken" -> { color = Color.rgb(0, 220, 255); pathEffect = DashPathEffect(floatArrayOf(40f, 28f), 0f) }
            "mixed" -> { color = Color.rgb(255, 0, 220); pathEffect = DashPathEffect(floatArrayOf(60f, 14f), 0f) }
            else -> { color = Color.argb(200, 255, 255, 255); strokeWidth = 5f }
        }
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val iw = imageWidth; val ih = imageHeight
        if (iw <= 0 || ih <= 0) return
        val s = minOf(width.toFloat() / iw, height.toFloat() / ih)
        val ox = (width - iw * s) / 2f; val oy = (height - ih * s) / 2f
        fun px(x: Double) = (ox + x * s).toFloat()
        fun py(y: Double) = (oy + y * s).toFloat()
        crop?.let { c -> canvas.drawRect(px(0.0), py(c.top.toDouble()), px(iw.toDouble()), py(c.bottom.toDouble()), cropPaint) }
        for (l in lines) {
            val pts = l.sortedBy { it.y }
            for (i in 1 until pts.size) canvas.drawLine(px(pts[i - 1].x), py(pts[i - 1].y), px(pts[i].x), py(pts[i].y), linePaint)
        }
        marking?.let { m ->
            m.yVp?.let { y -> canvas.drawLine(px(0.0), py(y), px(iw.toDouble()), py(y), horizonPaint) }
            for (s in listOf(m.left, m.right)) {
                val lane = s.lane ?: continue
                val pts = lane.sortedBy { it.y }
                val path = Path().apply { moveTo(px(pts[0].x), py(pts[0].y)); for (q in pts.drop(1)) lineTo(px(q.x), py(q.y)) }
                canvas.drawPath(path, markPaint(s.voted))
                val b = pts.last()
                canvas.drawText(MarkingRuntime.label(s.voted), (px(b.x) - 120f).coerceIn(10f, width - 360f), (py(b.y) - 30f).coerceAtMost(height - 80f), textPaint)
            }
        }
        profile?.let { p ->
            p.rows.forEachIndexed { i, y ->
                fun tick(x: Double?, paint: Paint) { if (x != null) canvas.drawLine(px(x), py(y) - 14f, px(x), py(y) + 14f, paint) }
                tick(p.leftTouch.getOrNull(i), touchPaint); tick(p.rightTouch.getOrNull(i), touchPaint)
                tick(p.leftCenter.getOrNull(i), centerPaint); tick(p.rightCenter.getOrNull(i), centerPaint)
            }
        }
    }
}
