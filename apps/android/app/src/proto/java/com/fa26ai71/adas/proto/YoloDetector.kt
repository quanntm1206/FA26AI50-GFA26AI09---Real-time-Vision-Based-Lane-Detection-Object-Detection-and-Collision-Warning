package com.fa26ai71.adas.proto

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import android.graphics.Bitmap
import com.fa26ai71.adas.inference.BenchResizeMode
import com.fa26ai71.adas.inference.Cv2BilinearResize
import com.fa26ai71.adas.inference.InferenceSession
import java.nio.FloatBuffer

data class YoloResult(
    val boxes: List<DetBox>,
    val inferMs: Double,
    val meta: LetterboxMeta,
)

/** Bench detector: ONNX square YOLO ([YoloDetector]) or LiteRT E5 TFLite ([TfliteYoloDetector]). */
interface ObjectDetector {
    fun detect(
        bitmap: Bitmap,
        confThresh: Float = 0.30f,
        iouThresh: Float = 0.50f,
        maxBoxes: Int? = null,
        resizeMode: BenchResizeMode = BenchResizeMode.ANDROID,
    ): YoloResult
}

class YoloDetector(
    private val session: InferenceSession,
    private val classNames: List<String>,
    private val inputSize: Int = 320,
) : ObjectDetector {
    private val padColor = 114

    override fun detect(
        bitmap: Bitmap,
        confThresh: Float,
        iouThresh: Float,
        maxBoxes: Int?,
        resizeMode: BenchResizeMode,
    ): YoloResult {
        val meta = YoloDecode.letterboxMeta(bitmap.width, bitmap.height, inputSize)
        val floats = letterboxNchw(bitmap, meta, resizeMode)
        val env = OrtEnvironment.getEnvironment()
        val shape = longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong())
        val t0 = System.nanoTime()
        val output = OnnxTensor.createTensor(env, FloatBuffer.wrap(floats), shape).use { input ->
            val inputName = session.inputNames.first()
            session.run(mapOf(inputName to input)).use { result ->
                val tensor = result.get(0) as OnnxTensor
                val buf = tensor.floatBuffer
                FloatArray(buf.remaining()).also { buf.get(it) }
            }
        }
        val inferMs = (System.nanoTime() - t0) / 1e6
        val numClasses = classNames.size
        val channels = 4 + numClasses
        require(output.size % channels == 0) { "bad yolo output ${output.size}" }
        val numAnchors = output.size / channels
        val boxes = YoloDecode.decodeAndNms(
            output, numClasses, numAnchors, classNames, meta, confThresh, iouThresh, maxBoxes,
        )
        return YoloResult(boxes, inferMs, meta)
    }

    private fun letterboxNchw(
        bitmap: Bitmap,
        meta: LetterboxMeta,
        resizeMode: BenchResizeMode,
    ): FloatArray {
        val out = FloatArray(3 * inputSize * inputSize)
        val pad = padColor / 255f
        for (i in out.indices) out[i] = pad
        val newW = (bitmap.width * meta.scale).toInt().coerceAtLeast(1)
        val newH = (bitmap.height * meta.scale).toInt().coerceAtLeast(1)
        val pixels = IntArray(newW * newH)
        when (resizeMode) {
            BenchResizeMode.ANDROID -> {
                val scaled = Bitmap.createScaledBitmap(bitmap, newW, newH, true)
                scaled.getPixels(pixels, 0, newW, 0, 0, newW, newH)
                if (scaled !== bitmap) scaled.recycle()
            }
            BenchResizeMode.CV2 -> {
                val src = IntArray(bitmap.width * bitmap.height)
                bitmap.getPixels(src, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)
                val resized = Cv2BilinearResize.resizeArgb(src, bitmap.width, bitmap.height, newW, newH)
                System.arraycopy(resized, 0, pixels, 0, pixels.size)
            }
        }
        val padX = meta.padX.toInt()
        val padY = meta.padY.toInt()
        val plane = inputSize * inputSize
        for (y in 0 until newH) {
            for (x in 0 until newW) {
                val px = pixels[y * newW + x]
                val dx = x + padX
                val dy = y + padY
                if (dx !in 0 until inputSize || dy !in 0 until inputSize) continue
                val idx = dy * inputSize + dx
                out[0 * plane + idx] = ((px shr 16) and 0xff) / 255f
                out[1 * plane + idx] = ((px shr 8) and 0xff) / 255f
                out[2 * plane + idx] = (px and 0xff) / 255f
            }
        }
        return out
    }
}
