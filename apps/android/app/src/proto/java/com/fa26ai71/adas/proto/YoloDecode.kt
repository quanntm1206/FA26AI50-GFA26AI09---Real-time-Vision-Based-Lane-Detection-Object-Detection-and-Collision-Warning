package com.fa26ai71.adas.proto

import kotlin.math.max
import kotlin.math.min

data class LetterboxMeta(
    val inputSize: Int,
    val scale: Float,
    val padX: Float,
    val padY: Float,
    val srcW: Int,
    val srcH: Int,
    val inputW: Int = inputSize,
    val inputH: Int = inputSize,
)

data class DetBox(
    val x1: Float,
    val y1: Float,
    val x2: Float,
    val y2: Float,
    val score: Float,
    val classId: Int,
    val className: String,
) {
    val cx: Float get() = (x1 + x2) * 0.5f
    val cy: Float get() = (y1 + y2) * 0.5f
    val w: Float get() = x2 - x1
    val h: Float get() = y2 - y1
    val bottomCenterX: Float get() = cx
    val bottomY: Float get() = y2
}

object YoloDecode {
    fun letterboxMeta(srcW: Int, srcH: Int, inputSize: Int = 320): LetterboxMeta {
        val scale = min(inputSize.toFloat() / srcW, inputSize.toFloat() / srcH)
        val newW = (srcW * scale).toInt()
        val newH = (srcH * scale).toInt()
        val padX = (inputSize - newW) / 2f
        val padY = (inputSize - newH) / 2f
        return LetterboxMeta(inputSize, scale, padX, padY, srcW, srcH)
    }

    /** Non-square letterbox (E5 TFLite 544x960): same rules as the square one, per axis. */
    fun letterboxMeta(srcW: Int, srcH: Int, dstW: Int, dstH: Int): LetterboxMeta {
        val scale = min(dstW.toFloat() / srcW, dstH.toFloat() / srcH)
        val newW = (srcW * scale).toInt()
        val newH = (srcH * scale).toInt()
        val padX = (dstW - newW) / 2f
        val padY = (dstH - newH) / 2f
        return LetterboxMeta(max(dstW, dstH), scale, padX, padY, srcW, srcH, dstW, dstH)
    }

    fun decodeAndNms(
        output: FloatArray,
        numClasses: Int,
        numAnchors: Int,
        classNames: List<String>,
        meta: LetterboxMeta,
        confThresh: Float = 0.30f,
        iouThresh: Float = 0.50f,
        maxBoxes: Int? = null,
    ): List<DetBox> {
        val channels = 4 + numClasses
        require(output.size == channels * numAnchors) {
            "unexpected output size ${output.size} vs ${channels * numAnchors}"
        }
        val candidates = ArrayList<DetBox>()
        for (i in 0 until numAnchors) {
            var bestCls = 0
            var bestScore = output[(4 + 0) * numAnchors + i]
            for (c in 1 until numClasses) {
                val s = output[(4 + c) * numAnchors + i]
                if (s > bestScore) {
                    bestScore = s
                    bestCls = c
                }
            }
            if (bestScore < confThresh) continue
            val cx = output[0 * numAnchors + i]
            val cy = output[1 * numAnchors + i]
            val w = output[2 * numAnchors + i]
            val h = output[3 * numAnchors + i]
            var x1 = (cx - w / 2f - meta.padX) / meta.scale
            var y1 = (cy - h / 2f - meta.padY) / meta.scale
            var x2 = (cx + w / 2f - meta.padX) / meta.scale
            var y2 = (cy + h / 2f - meta.padY) / meta.scale
            x1 = x1.coerceIn(0f, meta.srcW.toFloat())
            y1 = y1.coerceIn(0f, meta.srcH.toFloat())
            x2 = x2.coerceIn(0f, meta.srcW.toFloat())
            y2 = y2.coerceIn(0f, meta.srcH.toFloat())
            if (x2 <= x1 || y2 <= y1) continue
            val name = classNames.getOrElse(bestCls) { "cls$bestCls" }
            candidates += DetBox(x1, y1, x2, y2, bestScore, bestCls, name)
        }
        val nmsed = nmsPerClass(candidates, iouThresh)
        return if (maxBoxes != null && nmsed.size > maxBoxes) {
            nmsed.sortedByDescending { it.score }.take(maxBoxes)
        } else {
            nmsed
        }
    }

    fun nmsPerClass(boxes: List<DetBox>, iouThresh: Float): List<DetBox> {
        val out = ArrayList<DetBox>()
        for (cls in boxes.map { it.classId }.toSet()) {
            val group = boxes.filter { it.classId == cls }.sortedByDescending { it.score }
            val kept = ArrayList<DetBox>()
            for (b in group) {
                if (kept.none { iou(it, b) >= iouThresh }) kept += b
            }
            out += kept
        }
        return out.sortedByDescending { it.score }
    }

    fun iou(a: DetBox, b: DetBox): Float {
        val ix1 = max(a.x1, b.x1)
        val iy1 = max(a.y1, b.y1)
        val ix2 = min(a.x2, b.x2)
        val iy2 = min(a.y2, b.y2)
        val iw = max(0f, ix2 - ix1)
        val ih = max(0f, iy2 - iy1)
        val inter = iw * ih
        val uni = a.w * a.h + b.w * b.h - inter
        return if (uni <= 0f) 0f else inter / uni
    }
}
