package com.fa26ai71.adas.proto

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import android.content.res.AssetManager
import android.graphics.Bitmap
import com.fa26ai71.adas.inference.InferenceSession
import com.fa26ai71.adas.inference.ModelAsset
import com.fa26ai71.adas.inference.ModelSessionOpenResult
import com.fa26ai71.adas.inference.OnnxSessionFactory
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.abs
import kotlin.math.exp

data class VehicleTypeProbs(
    val classes: List<String>,
    val probs: FloatArray,
    val top1: String,
    val top1Conf: Float,
    val appliedSoftmax: Boolean,
)

/**
 * ONNX vehicle-type heads (car / truck) with crop_v1 preprocess.
 *
 * Output handling: if the ONNX already emits probabilities (sum≈1 within 1e-2),
 * do **not** re-softmax; otherwise apply softmax. Documented in [probsFromLogits].
 */
class VehicleTypeClassifier(
    private val sessions: Map<String, InferenceSession>,
    val manifest: VehicleTypeManifest,
    private val modelIds: Map<String, String> = sessions.keys.associateWith { it },
) {
    val thresholds: VehicleTypeDecide.Thresholds = manifest.thresholds()
    val imgsz: Int = manifest.imgsz

    fun close() {
        for (s in sessions.values) {
            runCatching { s.close() }
        }
    }

    fun classifyBitmap(
        bitmap: Bitmap,
        detectorLabel: String,
        x1: Double,
        y1: Double,
        x2: Double,
        y2: Double,
    ): Pair<VehicleTypeDecide.Decision?, VehicleTypeProbs?> {
        val head = VehicleTypeDecide.HEAD_OF[detectorLabel] ?: return null to null
        val session = sessions[head] ?: return null to null
        val boxH = y2 - y1
        if (boxH < thresholds.minBoxHeightPx) return null to null
        val pixels = IntArray(bitmap.width * bitmap.height)
        bitmap.getPixels(pixels, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)
        val nchw = VehicleTypeCropV1.preprocessArgb(
            pixels, bitmap.width, bitmap.height, x1, y1, x2, y2, imgsz,
        ) ?: return null to null
        val probs = infer(session, head, nchw)
        val decision = VehicleTypeDecide.decide(
            detectorLabel, boxH, probs.top1, probs.top1Conf.toDouble(),
            thresholds, modelIds[head] ?: head,
        )
        return decision to probs
    }

    /** Classify from a precomputed NCHW crop (bench / tests). */
    fun classifyNchw(
        detectorLabel: String,
        boxH: Double,
        nchw: FloatArray,
    ): Pair<VehicleTypeDecide.Decision?, VehicleTypeProbs?> {
        val head = VehicleTypeDecide.HEAD_OF[detectorLabel] ?: return null to null
        val session = sessions[head] ?: return null to null
        if (boxH < thresholds.minBoxHeightPx) return null to null
        val probs = infer(session, head, nchw)
        val decision = VehicleTypeDecide.decide(
            detectorLabel, boxH, probs.top1, probs.top1Conf.toDouble(),
            thresholds, modelIds[head] ?: head,
        )
        return decision to probs
    }

    private fun infer(session: InferenceSession, head: String, nchw: FloatArray): VehicleTypeProbs {
        val classes = manifest.heads[head]?.classes
            ?: error("missing classes for head $head")
        val env = OrtEnvironment.getEnvironment()
        val shape = longArrayOf(1, 3, imgsz.toLong(), imgsz.toLong())
        val raw = OnnxTensor.createTensor(env, FloatBuffer.wrap(nchw), shape).use { input ->
            val name = session.inputNames.first()
            session.run(mapOf(name to input)).use { out ->
                val buf = (out.get(0) as OnnxTensor).floatBuffer
                FloatArray(buf.remaining()).also { buf.get(it) }
            }
        }
        require(raw.size >= classes.size) { "vt output ${raw.size} < ${classes.size}" }
        return probsFromLogits(raw.copyOf(classes.size), classes)
    }

    companion object {
        /**
         * If sum≈1 the export already produced probabilities — do not re-softmax.
         * Otherwise treat [raw] as logits and softmax.
         */
        fun probsFromLogits(raw: FloatArray, classes: List<String>): VehicleTypeProbs {
            require(raw.size == classes.size)
            val sum = raw.sum()
            val alreadyProbs = abs(sum - 1.0f) <= 1e-2f && raw.all { it >= -1e-4f }
            val probs = if (alreadyProbs) {
                raw
            } else {
                var max = Float.NEGATIVE_INFINITY
                for (v in raw) max = maxOf(max, v)
                val exps = FloatArray(raw.size) { exp((raw[it] - max).toDouble()).toFloat() }
                val den = exps.sum()
                FloatArray(exps.size) { exps[it] / den }
            }
            var best = 0
            for (i in 1 until probs.size) if (probs[i] > probs[best]) best = i
            return VehicleTypeProbs(
                classes = classes,
                probs = probs,
                top1 = classes[best],
                top1Conf = probs[best],
                appliedSoftmax = !alreadyProbs,
            )
        }

        /**
         * Load heads when assets exist; return null if manifest or either ONNX is missing
         * (caller falls back to class prior).
         */
        fun tryOpen(
            assets: AssetManager,
            modelDir: File,
        ): VehicleTypeClassifier? {
            val text = try {
                assets.open(VehicleTypeManifest.ASSET_PATH).bufferedReader().use { it.readText() }
            } catch (_: Exception) {
                return null
            }
            val manifest = try {
                VehicleTypeManifest.parse(text)
            } catch (_: Exception) {
                return null
            }
            if (manifest.preprocess != "crop_v1") return null
            val sessions = HashMap<String, InferenceSession>()
            val modelIds = HashMap<String, String>()
            try {
                for ((head, spec) in manifest.heads) {
                    val path = "models/${spec.file}"
                    val asset = ModelAsset("vt_$head", path, spec.sha256, "yolo11s-cls-$head")
                    when (val r = OnnxSessionFactory.open(assets, asset, modelDir)) {
                        is ModelSessionOpenResult.Ready -> {
                            sessions[head] = r.session
                            modelIds[head] = "yolo11s-cls-$head"
                        }
                        is ModelSessionOpenResult.Unavailable -> {
                            sessions.values.forEach { runCatching { it.close() } }
                            return null
                        }
                    }
                }
            } catch (_: Exception) {
                sessions.values.forEach { runCatching { it.close() } }
                return null
            }
            return VehicleTypeClassifier(sessions, manifest, modelIds)
        }

        fun assetsPresent(assets: AssetManager): Boolean {
            return try {
                assets.open(VehicleTypeManifest.ASSET_PATH).close()
                val m = VehicleTypeManifest.parse(
                    assets.open(VehicleTypeManifest.ASSET_PATH).bufferedReader().use { it.readText() },
                )
                for (spec in m.heads.values) {
                    assets.open("models/${spec.file}").close()
                }
                true
            } catch (_: Exception) {
                false
            }
        }
    }
}
