package com.fa26ai71.adas.proto

import kotlin.math.max
import kotlin.math.min

/** Pure coordinate helpers for lane points (crop/model → frame → view). */
object LaneCoords {
    /**
     * Map a point from crop/model space into full-frame pixels.
     * Model point (mx, my) in a [modelW×modelH] grid covering the crop rectangle.
     */
    fun cropModelToFrame(
        mx: Float,
        my: Float,
        cropLeft: Int,
        cropTop: Int,
        cropW: Int,
        cropH: Int,
        modelW: Int,
        modelH: Int,
    ): Pair<Float, Float> {
        require(cropW > 0 && cropH > 0 && modelW > 0 && modelH > 0)
        val x = cropLeft + mx * cropW / modelW
        val y = cropTop + my * cropH / modelH
        return x to y
    }

    fun mapLaneCropModelToFrame(
        lane: List<Pair<Float, Float>>,
        cropLeft: Int,
        cropTop: Int,
        cropW: Int,
        cropH: Int,
        modelW: Int,
        modelH: Int,
    ): List<Pair<Float, Float>> =
        lane.map { (x, y) ->
            cropModelToFrame(x, y, cropLeft, cropTop, cropW, cropH, modelW, modelH)
        }

    /** FIT_CENTER: letterbox so the full source is visible (matches ImageView fitCenter). */
    fun fitCenter(
        srcX: Float,
        srcY: Float,
        srcW: Int,
        srcH: Int,
        viewW: Int,
        viewH: Int,
    ): Pair<Float, Float> {
        val sw = srcW.coerceAtLeast(1)
        val sh = srcH.coerceAtLeast(1)
        val scale = min(viewW.toFloat() / sw, viewH.toFloat() / sh)
        val ox = (viewW - sw * scale) / 2f
        val oy = (viewH - sh * scale) / 2f
        return ox + srcX * scale to oy + srcY * scale
    }

    /** FILL_CENTER: cover the view (matches PreviewView default). */
    fun fillCenter(
        srcX: Float,
        srcY: Float,
        srcW: Int,
        srcH: Int,
        viewW: Int,
        viewH: Int,
    ): Pair<Float, Float> {
        val sw = srcW.coerceAtLeast(1)
        val sh = srcH.coerceAtLeast(1)
        val scale = max(viewW.toFloat() / sw, viewH.toFloat() / sh)
        val ox = (viewW - sw * scale) / 2f
        val oy = (viewH - sh * scale) / 2f
        return ox + srcX * scale to oy + srcY * scale
    }
}
