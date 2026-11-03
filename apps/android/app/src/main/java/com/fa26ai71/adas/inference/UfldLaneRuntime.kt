package com.fa26ai71.adas.inference

import android.graphics.Bitmap
import android.graphics.Matrix
import android.graphics.Rect
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import java.nio.FloatBuffer
import kotlin.math.exp

data class LanePoint(val x: Double, val y: Double)

data class CameraFrameGeometry(
    val sourceWidth: Int,
    val sourceHeight: Int,
    val cropLeft: Int,
    val cropTop: Int,
    val cropRight: Int,
    val cropBottom: Int,
    val rotationDegrees: Int,
    val modelWidth: Int,
    val modelHeight: Int,
) {
    init {
        require(sourceWidth > 1 && sourceHeight > 1)
        require(modelWidth > 1 && modelHeight > 1)
        require(cropLeft in 0 until cropRight && cropRight <= sourceWidth)
        require(cropTop in 0 until cropBottom && cropBottom <= sourceHeight)
        require(rotationDegrees in setOf(0, 90, 180, 270))
    }

    private val cropWidth = cropRight - cropLeft
    private val cropHeight = cropBottom - cropTop
    private val rotatedWidth = if (rotationDegrees in setOf(0, 180)) cropWidth else cropHeight
    private val rotatedHeight = if (rotationDegrees in setOf(0, 180)) cropHeight else cropWidth

    fun originalToModel(point: LanePoint): LanePoint {
        require(point.x >= cropLeft && point.x < cropRight && point.y >= cropTop && point.y < cropBottom)
        val x = point.x - cropLeft
        val y = point.y - cropTop
        val rotated = when (rotationDegrees) {
            0 -> LanePoint(x, y)
            90 -> LanePoint(cropHeight - 1.0 - y, x)
            180 -> LanePoint(cropWidth - 1.0 - x, cropHeight - 1.0 - y)
            else -> LanePoint(y, cropWidth - 1.0 - x)
        }
        return LanePoint(
            rotated.x * (modelWidth - 1.0) / (rotatedWidth - 1.0),
            rotated.y * (modelHeight - 1.0) / (rotatedHeight - 1.0),
        )
    }

    fun modelToOriginal(point: LanePoint): LanePoint {
        require(point.x in 0.0..(modelWidth - 1.0) && point.y in 0.0..(modelHeight - 1.0))
        val rotatedX = point.x * (rotatedWidth - 1.0) / (modelWidth - 1.0)
        val rotatedY = point.y * (rotatedHeight - 1.0) / (modelHeight - 1.0)
        val cropPoint = when (rotationDegrees) {
            0 -> LanePoint(rotatedX, rotatedY)
            90 -> LanePoint(rotatedY, cropHeight - 1.0 - rotatedX)
            180 -> LanePoint(cropWidth - 1.0 - rotatedX, cropHeight - 1.0 - rotatedY)
            else -> LanePoint(cropWidth - 1.0 - rotatedY, rotatedX)
        }
        return LanePoint(cropPoint.x + cropLeft, cropPoint.y + cropTop)
    }

    companion object {
        fun identity() = CameraFrameGeometry(800, 288, 0, 0, 800, 288, 0, 800, 288)
    }
}

object UfldLaneDecoder {
    const val GRIDING_NUM = 200
    const val CLASSES = GRIDING_NUM + 1
    const val ROWS = 18
    const val LANES = 4
    const val OUTPUT_SIZE = CLASSES * ROWS * LANES

    fun index(grid: Int, row: Int, lane: Int): Int = (grid * ROWS + row) * LANES + lane

    fun decode(
        logits: FloatArray,
        geometry: CameraFrameGeometry,
        mode: UfldDecodeMode = UfldDecodeMode.Full,
    ): List<List<LanePoint>> {
        require(logits.size == OUTPUT_SIZE) { "unexpected UFLD output size: ${logits.size}" }
        val locations = Array(ROWS) { DoubleArray(LANES) }
        for (outputRow in 0 until ROWS) {
            val sourceRow = ROWS - 1 - outputRow
            for (lane in 0 until LANES) {
                var winner = 0
                var winnerValue = Float.NEGATIVE_INFINITY
                for (grid in 0 until CLASSES) {
                    val value = logits[index(grid, sourceRow, lane)]
                    if (value > winnerValue) {
                        winner = grid
                        winnerValue = value
                    }
                }
                if (winner == GRIDING_NUM) continue

                var maximum = Float.NEGATIVE_INFINITY
                for (grid in 0 until GRIDING_NUM) {
                    maximum = maxOf(maximum, logits[index(grid, sourceRow, lane)])
                }
                val probs = DoubleArray(GRIDING_NUM)
                var denomAll = 0.0
                for (grid in 0 until GRIDING_NUM) {
                    val p = exp((logits[index(grid, sourceRow, lane)] - maximum).toDouble())
                    probs[grid] = p
                    denomAll += p
                }
                for (grid in 0 until GRIDING_NUM) probs[grid] /= denomAll

                var argmax = 0
                for (grid in 1 until GRIDING_NUM) {
                    if (probs[grid] > probs[argmax]) argmax = grid
                }

                when (mode) {
                    is UfldDecodeMode.Gate -> {
                        var peakOutside = 0.0
                        for (grid in 0 until GRIDING_NUM) {
                            if (grid < argmax - 3 || grid > argmax + 3) {
                                peakOutside = maxOf(peakOutside, probs[grid])
                            }
                        }
                        val ratio = if (probs[argmax] > 0.0) peakOutside / probs[argmax] else 0.0
                        if (ratio > mode.tau) continue
                        var numerator = 0.0
                        for (grid in 0 until GRIDING_NUM) {
                            numerator += probs[grid] * (grid + 1)
                        }
                        locations[outputRow][lane] = numerator
                    }
                    UfldDecodeMode.Local1 -> {
                        val lo = maxOf(0, argmax - 1)
                        val hi = minOf(GRIDING_NUM - 1, argmax + 1)
                        var denom = 0.0
                        var numerator = 0.0
                        for (grid in lo..hi) {
                            denom += probs[grid]
                            numerator += probs[grid] * (grid + 1)
                        }
                        if (denom > 0.0) {
                            locations[outputRow][lane] = numerator / denom
                        }
                    }
                    UfldDecodeMode.Full -> {
                        var numerator = 0.0
                        for (grid in 0 until GRIDING_NUM) {
                            numerator += probs[grid] * (grid + 1)
                        }
                        locations[outputRow][lane] = numerator
                    }
                }
            }
        }

        val result = mutableListOf<List<LanePoint>>()
        val columnStep = 799.0 / (GRIDING_NUM - 1.0)
        for (lane in 0 until LANES) {
            if ((0 until ROWS).count { locations[it][lane] > 0.0 } <= 2) continue
            val points = mutableListOf<LanePoint>()
            for (row in 0 until ROWS) {
                val location = locations[row][lane]
                if (location <= 0.0) continue
                val culaneX = location * columnStep * 1640.0 / 800.0 - 1.0
                val culaneY = 590.0 - row * 20.0 - 1.0
                val modelPoint = LanePoint(
                    culaneX / 1640.0 * (geometry.modelWidth - 1.0),
                    culaneY / 590.0 * (geometry.modelHeight - 1.0),
                )
                points += geometry.modelToOriginal(modelPoint)
            }
            result += points
        }
        return result
    }
}

data class UfldLaneInferenceResult(
    val lanes: List<List<LanePoint>>,
    val preprocessMs: Double,
    val inferenceMs: Double,
    val postprocessMs: Double,
    val logits: FloatArray? = null,
    val inputTensor: FloatArray? = null,
)

class UfldLaneRuntime(private val session: InferenceSession) {
    init {
        require("images" in session.inputNames) { "UFLD session must expose images input" }
        require("logits" in session.outputNames) { "UFLD session must expose logits output" }
    }

    fun run(
        bitmap: Bitmap,
        crop: Rect,
        rotationDegrees: Int,
        resizeMode: BenchResizeMode = BenchResizeMode.ANDROID,
        decodeMode: UfldDecodeMode = UfldDecodeMode.Full,
        dumpLogits: Boolean = false,
    ): UfldLaneInferenceResult {
        val preprocessStarted = System.nanoTime()
        val cropped = Bitmap.createBitmap(bitmap, crop.left, crop.top, crop.width(), crop.height())
        val rotated = if (rotationDegrees == 0) {
            cropped
        } else {
            Bitmap.createBitmap(
                cropped,
                0,
                0,
                cropped.width,
                cropped.height,
                Matrix().apply { postRotate(rotationDegrees.toFloat()) },
                true,
            )
        }
        val floats = FloatArray(3 * MODEL_WIDTH * MODEL_HEIGHT)
        when (resizeMode) {
            BenchResizeMode.ANDROID -> {
                val resized = Bitmap.createScaledBitmap(rotated, MODEL_WIDTH, MODEL_HEIGHT, true)
                val pixels = IntArray(MODEL_WIDTH * MODEL_HEIGHT)
                resized.getPixels(pixels, 0, MODEL_WIDTH, 0, 0, MODEL_WIDTH, MODEL_HEIGHT)
                fillNormalized(floats, pixels)
                if (resized !== rotated) resized.recycle()
            }
            BenchResizeMode.CV2 -> {
                val src = IntArray(rotated.width * rotated.height)
                rotated.getPixels(src, 0, rotated.width, 0, 0, rotated.width, rotated.height)
                val rgb = Cv2BilinearResize.resizeArgbToRgbFloat(
                    src, rotated.width, rotated.height, MODEL_WIDTH, MODEL_HEIGHT,
                )
                val plane = MODEL_WIDTH * MODEL_HEIGHT
                for (i in 0 until plane) {
                    floats[i] = (rgb[i * 3] / 255.0f - MEAN[0]) / STD[0]
                    floats[plane + i] = (rgb[i * 3 + 1] / 255.0f - MEAN[1]) / STD[1]
                    floats[2 * plane + i] = (rgb[i * 3 + 2] / 255.0f - MEAN[2]) / STD[2]
                }
            }
        }
        if (rotated !== cropped) rotated.recycle()
        if (cropped !== bitmap) cropped.recycle()
        val preprocessMs = (System.nanoTime() - preprocessStarted) / 1_000_000.0

        val environment = OrtEnvironment.getEnvironment()
        val tensor = OnnxTensor.createTensor(
            environment,
            FloatBuffer.wrap(floats),
            longArrayOf(1, 3, MODEL_HEIGHT.toLong(), MODEL_WIDTH.toLong()),
        )
        val inferenceStarted = System.nanoTime()
        val logits = tensor.use { input ->
            session.run(mapOf("images" to input)).use { output ->
                (output.get(0) as OnnxTensor).floatBuffer.let { buffer ->
                    FloatArray(buffer.remaining()).also { buffer.get(it) }
                }
            }
        }
        val inferenceMs = (System.nanoTime() - inferenceStarted) / 1_000_000.0
        val postprocessStarted = System.nanoTime()
        val geometry = CameraFrameGeometry(
            sourceWidth = bitmap.width,
            sourceHeight = bitmap.height,
            cropLeft = crop.left,
            cropTop = crop.top,
            cropRight = crop.right,
            cropBottom = crop.bottom,
            rotationDegrees = rotationDegrees,
            modelWidth = MODEL_WIDTH,
            modelHeight = MODEL_HEIGHT,
        )
        val lanes = UfldLaneDecoder.decode(logits, geometry, decodeMode)
        return UfldLaneInferenceResult(
            lanes,
            preprocessMs,
            inferenceMs,
            (System.nanoTime() - postprocessStarted) / 1_000_000.0,
            logits = if (dumpLogits) logits else null,
            inputTensor = if (dumpLogits) floats else null,
        )
    }

    private fun fillNormalized(floats: FloatArray, pixels: IntArray) {
        for (index in pixels.indices) {
            val pixel = pixels[index]
            floats[index] = (((pixel shr 16) and 0xff) / 255.0f - MEAN[0]) / STD[0]
            floats[MODEL_WIDTH * MODEL_HEIGHT + index] = (((pixel shr 8) and 0xff) / 255.0f - MEAN[1]) / STD[1]
            floats[2 * MODEL_WIDTH * MODEL_HEIGHT + index] = ((pixel and 0xff) / 255.0f - MEAN[2]) / STD[2]
        }
    }

    private companion object {
        const val MODEL_WIDTH = 800
        const val MODEL_HEIGHT = 288
        val MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
        val STD = floatArrayOf(0.229f, 0.224f, 0.225f)
    }
}
