package com.fa26ai71.adas.proto

import android.graphics.Bitmap
import com.fa26ai71.adas.inference.BenchResizeMode
import com.fa26ai71.adas.inference.Cv2BilinearResize
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.GpuDelegate
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * E5 phone student (yolo11n, Ultralytics TFLite fp16 export at 544x960) on the LiteRT Interpreter (XNNPACK CPU or GpuDelegate). Input NHWC float32 RGB / 255,
 * letterbox pad 114 with the same rules as [YoloDetector]; output [1, 4+nc, N] with cx, cy, w, h normalised by the input
 * width / height (Ultralytics TFLite head), scaled back to input pixels before [YoloDecode.decodeAndNms].
 */
class TfliteYoloDetector(
    modelFile: File,
    private val classNames: List<String>,
    private val inputW: Int = 960,
    private val inputH: Int = 544,
    useGpu: Boolean = false,
    cpuThreads: Int = 4,
) : ObjectDetector, AutoCloseable {
    private val padColor = 114
    private val gpu: GpuDelegate? = if (useGpu) GpuDelegate() else null
    private val interpreter: Interpreter
    private val inBuf: ByteBuffer
    private val outBuf: ByteBuffer
    val backend: String

    init {
        val options = Interpreter.Options()
        if (gpu != null) options.addDelegate(gpu) else options.setNumThreads(cpuThreads).setUseXNNPACK(true)
        interpreter = Interpreter(modelFile, options)
        inBuf = ByteBuffer.allocateDirect(4 * 3 * inputW * inputH).order(ByteOrder.nativeOrder())
        outBuf = ByteBuffer.allocateDirect(interpreter.getOutputTensor(0).numBytes()).order(ByteOrder.nativeOrder())
        backend = if (useGpu) "litert_gpu_delegate" else "litert_cpu_xnnpack_t$cpuThreads"
    }

    override fun detect(
        bitmap: Bitmap,
        confThresh: Float,
        iouThresh: Float,
        maxBoxes: Int?,
        resizeMode: BenchResizeMode,
    ): YoloResult {
        val meta = YoloDecode.letterboxMeta(bitmap.width, bitmap.height, inputW, inputH)
        val nhwc = letterboxNhwc(bitmap, meta, resizeMode)
        val t0 = System.nanoTime()
        inBuf.rewind(); inBuf.asFloatBuffer().put(nhwc)
        outBuf.rewind()
        interpreter.run(inBuf, outBuf)
        outBuf.rewind()
        val output = FloatArray(outBuf.capacity() / 4).also { outBuf.asFloatBuffer().get(it) }
        val inferMs = (System.nanoTime() - t0) / 1e6
        val channels = 4 + classNames.size
        require(output.size % channels == 0) { "bad yolo output ${output.size}" }
        val numAnchors = output.size / channels
        scaleBoxChannels(output, numAnchors, inputW, inputH)
        val boxes = YoloDecode.decodeAndNms(
            output, classNames.size, numAnchors, classNames, meta, confThresh, iouThresh, maxBoxes,
        )
        return YoloResult(boxes, inferMs, meta)
    }

    private fun letterboxNhwc(bitmap: Bitmap, meta: LetterboxMeta, resizeMode: BenchResizeMode): FloatArray {
        val out = FloatArray(3 * inputW * inputH)
        out.fill(padColor / 255f)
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
        for (y in 0 until newH) {
            val dy = y + padY
            if (dy !in 0 until inputH) continue
            for (x in 0 until newW) {
                val dx = x + padX
                if (dx !in 0 until inputW) continue
                val px = pixels[y * newW + x]
                val o = (dy * inputW + dx) * 3
                out[o] = ((px shr 16) and 0xff) / 255f
                out[o + 1] = ((px shr 8) and 0xff) / 255f
                out[o + 2] = (px and 0xff) / 255f
            }
        }
        return out
    }

    override fun close() {
        interpreter.close()
        gpu?.close()
    }

    companion object {
        /** Ultralytics TFLite boxes are normalised: x and w by the input width, y and h by the input height. */
        fun scaleBoxChannels(output: FloatArray, numAnchors: Int, inputW: Int, inputH: Int) {
            for (i in 0 until numAnchors) {
                output[i] *= inputW
                output[numAnchors + i] *= inputH
                output[2 * numAnchors + i] *= inputW
                output[3 * numAnchors + i] *= inputH
            }
        }
    }
}
