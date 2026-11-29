package com.fa26ai71.adas.proto

import android.content.Context
import android.graphics.Bitmap
import com.fa26ai71.adas.inference.BenchResizeMode
import com.fa26ai71.adas.inference.Cv2BilinearResize
import com.fa26ai71.adas.inference.ModelAsset
import org.json.JSONObject
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.GpuDelegate
import org.tensorflow.lite.gpu.GpuDelegateFactory
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

/**
 * E5 phone student (yolo11n, Ultralytics TFLite export, fp16 or int8 with float32 IO) on the LiteRT Interpreter (XNNPACK CPU
 * or GpuDelegate). Input NHWC float32 RGB / 255, size read from the model, letterbox pad 114 with the same rules as
 * [YoloDetector]; output [1, 4+nc, N] with cx, cy, w, h normalised by the input width / height (Ultralytics TFLite head),
 * scaled back to input pixels before [YoloDecode.decodeAndNms]. Input and output buffers are allocated once and reused.
 */
class TfliteYoloDetector(
    modelFile: File,
    private val classNames: List<String>,
    useGpu: Boolean = false,
    cpuThreads: Int = 4,
    /** GPU: allow fp16 compute, prefer sustained speed, cache the compiled program under [gpuCacheDir]. */
    gpuTuned: Boolean = false,
    gpuCacheDir: File? = null,
    /** auto | opencl | gl (FpsConfig.gpuBackend). */
    private val gpuBackend: String = "auto",
) : ObjectDetector, AutoCloseable {
    private val padColor = 114
    private val gpu: GpuDelegate?
    private val interpreter: Interpreter
    private val inputW: Int
    private val inputH: Int
    private val inBuf: ByteBuffer
    private val inFloats: FloatBuffer
    private val outBuf: ByteBuffer
    private val output: FloatArray
    private val padRow: FloatArray
    private var pixels = IntArray(0)
    val backend: String

    /** app_fps_protocol_v1 amendment 1: true when a forced [gpuBackend] could not be created and LiteRT's own choice was used. */
    val gpuBackendFallback: Boolean

    init {
        fun gpuOptions(force: String): GpuDelegateFactory.Options {
            val o = GpuDelegateFactory.Options()
            if (gpuTuned) {
                o.setPrecisionLossAllowed(true)
                    .setInferencePreference(GpuDelegateFactory.Options.INFERENCE_PREFERENCE_SUSTAINED_SPEED)
                if (gpuCacheDir != null) {
                    gpuCacheDir.mkdirs()
                    o.setSerializationParams(gpuCacheDir.absolutePath, modelFile.name.substringBefore('.') + if (force == "auto") "" else "-$force")
                }
            }
            when (force) {
                "opencl" -> o.setForceBackend(GpuDelegateFactory.Options.GpuBackend.OPENCL)
                "gl" -> o.setForceBackend(GpuDelegateFactory.Options.GpuBackend.OPENGL)
            }
            return o
        }
        var g: GpuDelegate? = null
        var fallback = false
        val itp = if (useGpu) {
            try {
                g = GpuDelegate(gpuOptions(gpuBackend))
                Interpreter(modelFile, Interpreter.Options().addDelegate(g))
            } catch (t: Throwable) {
                if (gpuBackend == "auto") throw t
                android.util.Log.w("AdasProto", "GPU backend $gpuBackend unavailable, LiteRT auto: ${t.message}")
                g?.close()
                fallback = true
                g = GpuDelegate(gpuOptions("auto"))
                Interpreter(modelFile, Interpreter.Options().addDelegate(g))
            }
        } else {
            Interpreter(modelFile, Interpreter.Options().setNumThreads(cpuThreads).setUseXNNPACK(true))
        }
        gpu = g
        gpuBackendFallback = fallback
        interpreter = itp
        val inT = interpreter.getInputTensor(0)
        val outT = interpreter.getOutputTensor(0)
        require(inT.dataType() == DataType.FLOAT32 && outT.dataType() == DataType.FLOAT32) {
            "E5 TFLite must have float32 IO, got ${inT.dataType()} / ${outT.dataType()}"
        }
        val shape = inT.shape()                                    // [1, H, W, 3]
        require(shape.size == 4 && shape[3] == 3) { "unexpected input shape ${shape.joinToString()}" }
        inputH = shape[1]
        inputW = shape[2]
        inBuf = ByteBuffer.allocateDirect(4 * 3 * inputW * inputH).order(ByteOrder.nativeOrder())
        inFloats = inBuf.asFloatBuffer()
        outBuf = ByteBuffer.allocateDirect(outT.numBytes()).order(ByteOrder.nativeOrder())
        output = FloatArray(outT.numBytes() / 4)
        padRow = FloatArray(3 * inputW) { padColor / 255f }
        backend = when {
            useGpu && gpuTuned -> "litert_gpu_delegate_tuned"
            useGpu -> "litert_gpu_delegate"
            else -> "litert_cpu_xnnpack_t$cpuThreads"
        } + "_${inputH}x$inputW"
    }

    override fun detect(
        bitmap: Bitmap,
        confThresh: Float,
        iouThresh: Float,
        maxBoxes: Int?,
        resizeMode: BenchResizeMode,
    ): YoloResult {
        val meta = YoloDecode.letterboxMeta(bitmap.width, bitmap.height, inputW, inputH)
        letterboxInto(bitmap, meta, resizeMode)
        val t0 = System.nanoTime()
        outBuf.rewind()
        interpreter.run(inBuf, outBuf)
        outBuf.rewind()
        outBuf.asFloatBuffer().get(output)
        val inferMs = (System.nanoTime() - t0) / 1e6
        val channels = 4 + classNames.size
        require(output.size % channels == 0) { "bad yolo output ${output.size}" }
        val numAnchors = output.size / channels
        val work = output.copyOf()
        scaleBoxChannels(work, numAnchors, inputW, inputH)
        val boxes = YoloDecode.decodeAndNms(
            work, classNames.size, numAnchors, classNames, meta, confThresh, iouThresh, maxBoxes,
        )
        return YoloResult(boxes, inferMs, meta)
    }

    /** Same pixels as the NCHW path of [YoloDetector], written NHWC straight into the reused direct input buffer. */
    private fun letterboxInto(bitmap: Bitmap, meta: LetterboxMeta, resizeMode: BenchResizeMode) {
        val newW = (bitmap.width * meta.scale).toInt().coerceAtLeast(1)
        val newH = (bitmap.height * meta.scale).toInt().coerceAtLeast(1)
        if (pixels.size != newW * newH) pixels = IntArray(newW * newH)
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
        val row = FloatArray(3 * inputW)
        inFloats.rewind()
        for (dy in 0 until inputH) {
            val y = dy - padY
            if (y !in 0 until newH) { inFloats.put(padRow); continue }
            System.arraycopy(padRow, 0, row, 0, row.size)
            val base = y * newW
            for (x in 0 until newW) {
                val dx = x + padX
                if (dx !in 0 until inputW) continue
                val px = pixels[base + x]
                val o = dx * 3
                row[o] = ((px shr 16) and 0xff) / 255f
                row[o + 1] = ((px shr 8) and 0xff) / 255f
                row[o + 2] = (px and 0xff) / 255f
            }
            inFloats.put(row)
        }
        inBuf.rewind()
    }

    override fun close() {
        interpreter.close()
        gpu?.close()
    }

    companion object {
        const val VARIANTS_ASSET = "models/e5_phone_variants.json"

        /** Ultralytics TFLite boxes are normalised: x and w by the input width, y and h by the input height. */
        fun scaleBoxChannels(output: FloatArray, numAnchors: Int, inputW: Int, inputH: Int) {
            for (i in 0 until numAnchors) {
                output[i] *= inputW
                output[numAnchors + i] *= inputH
                output[2 * numAnchors + i] *= inputW
                output[3 * numAnchors + i] *= inputH
            }
        }

        /** Asset path and pinned sha256 of an E5 variant `<H>x<W>_<fp16|int8>` from [VARIANTS_ASSET] (written by e5_phone_variants.py). */
        fun variantAsset(variantsJson: String, variant: String): ModelAsset {
            val file = "yolo11n_e5_$variant.tflite"
            val entry = JSONObject(variantsJson).getJSONObject("variants").optJSONObject(file)
                ?: throw IllegalArgumentException("unknown det_variant $variant (no $file in $VARIANTS_ASSET)")
            return ModelAsset("yolo", "models/$file", entry.getString("sha256"), "yolo11n-e5-$variant")
        }

        fun readVariants(context: Context): String =
            context.assets.open(VARIANTS_ASSET).bufferedReader().use { it.readText() }
    }
}
