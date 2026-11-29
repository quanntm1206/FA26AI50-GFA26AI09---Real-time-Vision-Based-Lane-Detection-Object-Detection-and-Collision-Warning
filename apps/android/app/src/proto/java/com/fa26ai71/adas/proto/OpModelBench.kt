package com.fa26ai71.adas.proto

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtLoggingLevel
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.graphics.Bitmap
import android.graphics.Color
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import android.system.Os
import android.util.Log
import com.fa26ai71.adas.inference.BenchResizeMode
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Random

/**
 * amendment 58 step 6 (level 3): latency of one model variant with inputs generated from the model metadata (a multi-input onnx such as
 * the openpilot supercombo cannot go through [BenchRunner], which is image-item based). `BenchActivity --es op_variant <name> --es op_file <file>`;
 * the model file is read from getExternalFilesDir("opbench") (adb push, never committed). 30 s warm-up, then [OpBenchPlan.RUNS] timed runs of
 * [OpBenchPlan.INFERENCES_PER_RUN] inferences; battery / thermal state sampled around every run; refuses to start on the charger.
 * Result: opbench/<tag>.json next to the model, plus DONE_<tag>.
 */
class OpModelBench(private val context: Context, private val onStatus: (String) -> Unit = {}) {
    private val tag = "AdasOpBench"
    private val dir = File(context.getExternalFilesDir(null), "opbench").also { it.mkdirs() }
    private val power = context.getSystemService(PowerManager::class.java)

    private data class Battery(val pct: Int, val plugged: Int, val tempC: Double)

    private fun battery(): Battery {
        val i = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val level = i?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
        val scale = i?.getIntExtra(BatteryManager.EXTRA_SCALE, 100) ?: 100
        return Battery(
            if (level < 0) -1 else level * 100 / scale,
            i?.getIntExtra(BatteryManager.EXTRA_PLUGGED, -1) ?: -1,
            (i?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0) ?: 0) / 10.0,
        )
    }

    private fun thermal(): Int =
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) power?.currentThermalStatus ?: 0 else 0

    fun run(variantName: String, fileName: String, runTag: String, placementOnly: Boolean = false, durationS: Int = 0): JSONObject {
        val v = OpBenchPlan.VARIANTS[variantName] ?: throw IllegalArgumentException("unknown op_variant: $variantName")
        val doc = JSONObject().put("variant", variantName).put("tag", runTag).put("file", fileName)
            .put("device", "${Build.MANUFACTURER} ${Build.MODEL}").put("backend", v.backend)
        val b0 = battery()
        // battery-only rule: a plugged phone is never benched, whatever the other state
        OpBenchPlan.startRefusal(b0.plugged, b0.pct, thermal())?.let { reason ->
            doc.put("ok", false).put("refused", reason).put("battery_start", batteryJson(b0))
            return finish(doc, runTag)
        }
        try {
            val file = File(dir, fileName)
            require(file.isFile) { "missing model: ${file.absolutePath}" }
            doc.put("model_bytes", file.length())
            val infer: () -> Double
            val closer: () -> Unit
            when (v.kind) {
                OpBenchPlan.Kind.ORT_RANDOM -> {
                    val s = openOrt(file, v, doc, placementOnly)
                    if (placementOnly) { s.close(); return finish(doc.put("ok", true).put("placement_only", true), runTag) }
                    val env = OrtEnvironment.getEnvironment()
                    val inputs = makeInputs(env, s)
                    doc.put("inputs", JSONArray(s.inputInfo.map { (n, ni) ->
                        val ti = ni.info as TensorInfo
                        JSONObject().put("name", n).put("type", ti.type.toString()).put("shape", JSONArray(ti.shape.toList()))
                    }))
                    infer = {
                        val t0 = System.nanoTime()
                        s.run(inputs).close()
                        (System.nanoTime() - t0) / 1e6
                    }
                    closer = { inputs.values.forEach { it.close() }; s.close() }
                }
                OpBenchPlan.Kind.TFLITE_DET -> {
                    val manifest = context.assets.open("models/phone_models_manifest.json").bufferedReader().use { it.readText() }
                    val names = JSONObject(manifest).getJSONArray("class_names").let { a -> (0 until a.length()).map { a.getString(it) } }
                    val det = TfliteYoloDetector(
                        file, names, useGpu = true, gpuTuned = true, gpuCacheDir = File(context.filesDir, "gpu_cache"),
                    )
                    doc.put("det_backend_used", det.backend)
                    val bmp = syntheticFrame(1920, 1080)
                    infer = {
                        val t0 = System.nanoTime()
                        det.detect(bmp, confThresh = 0.30f, maxBoxes = null, resizeMode = BenchResizeMode.ANDROID)
                        (System.nanoTime() - t0) / 1e6
                    }
                    closer = { runCatching { det.close() }; bmp.recycle() }
                }
            }
            try {
                val runs = JSONArray()
                onStatus("$variantName warm-up ${OpBenchPlan.WARMUP_S} s")
                val w0 = System.nanoTime()
                var warm = 0
                while ((System.nanoTime() - w0) / 1e9 < OpBenchPlan.WARMUP_S) { infer(); warm++ }
                doc.put("warmup_inferences", warm)
                if (durationS > 0) {
                    val sus = sustained(infer, durationS, variantName)
                    doc.put("sustained", sus)
                    if (!doc.has("ok")) doc.put("ok", sus.optString("aborted").isEmpty())
                } else {
                for (r in 1..OpBenchPlan.RUNS) {
                    val bs = battery()
                    if (OpBenchPlan.onCharger(bs.plugged)) {
                        runs.put(JSONObject().put("run", r).put("aborted", "on_charger").put("battery_start", batteryJson(bs)))
                        doc.put("ok", false).put("refused", "on_charger_during_run_$r")
                        break
                    }
                    val lat = DoubleArray(OpBenchPlan.INFERENCES_PER_RUN)
                    var maxBatT = bs.tempC
                    var maxThermal = thermal()
                    var pluggedSeen = false
                    for (k in lat.indices) {
                        lat[k] = infer()
                        if (k % 25 == 24) {
                            val b = battery()
                            maxBatT = maxOf(maxBatT, b.tempC); maxThermal = maxOf(maxThermal, thermal())
                            if (OpBenchPlan.onCharger(b.plugged)) pluggedSeen = true
                        }
                        if (k % 50 == 49) onStatus("$variantName run $r/${OpBenchPlan.RUNS} ${k + 1}/${lat.size}")
                    }
                    val be = battery()
                    val st = OpBenchPlan.stats(lat)
                    runs.put(
                        JSONObject().put("run", r).put("n", st.n).put("p50_ms", st.p50).put("p95_ms", st.p95)
                            .put("mean_ms", st.mean).put("hz", st.hz)
                            .put("battery_start", batteryJson(bs)).put("battery_end", batteryJson(be))
                            .put("battery_drop_pct", bs.pct - be.pct).put("max_battery_temp_c", maxOf(maxBatT, be.tempC))
                            .put("max_thermal_status", maxOf(maxThermal, thermal())).put("plugged_seen", pluggedSeen)
                            .put("latency_ms", JSONArray(lat.toList())),
                    )
                }
                doc.put("runs", runs)
                if (!doc.has("ok")) doc.put("ok", true)
                }
            } finally {
                closer()
            }
        } catch (t: Throwable) {
            Log.w(tag, "variant $variantName failed: ${t.message}", t)
            doc.put("ok", false).put("error", "${t.javaClass.simpleName}: ${t.message}")
        }
        doc.put("battery_end", batteryJson(battery()))
        return finish(doc, runTag)
    }

    private fun batteryJson(b: Battery) = JSONObject().put("pct", b.pct).put("plugged", b.plugged).put("temp_c", b.tempC)

    /**
     * amendment 58c part A: [durationS] seconds of continuous inference (after the warm-up). Every inference start offset and latency is
     * recorded, battery / thermal sampled every [OpBenchPlan.SAMPLE_EVERY_S] s; stops early (`aborted`) on a charger or battery < 25 %.
     */
    private fun sustained(infer: () -> Double, durationS: Int, name: String): JSONObject {
        val starts = ArrayList<Double>()
        val lats = ArrayList<Double>()
        val samples = JSONArray()
        val b0 = battery()
        var aborted = ""
        var maxBatT = b0.tempC
        var maxThermal = thermal()
        val t0 = System.nanoTime()
        var nextSample = 0.0
        while (true) {
            val el = (System.nanoTime() - t0) / 1e9
            if (el >= durationS) break
            if (el >= nextSample) {
                val b = battery()
                val th = thermal()
                maxBatT = maxOf(maxBatT, b.tempC); maxThermal = maxOf(maxThermal, th)
                samples.put(JSONObject().put("t_s", el).put("pct", b.pct).put("plugged", b.plugged).put("temp_c", b.tempC).put("thermal", th))
                nextSample += OpBenchPlan.SAMPLE_EVERY_S
                val stop = OpBenchPlan.sustainedStop(b.plugged, b.pct)
                if (stop != null) { aborted = "${stop}_at_${el.toInt()}s"; break }
                onStatus("$name sustained ${el.toInt()}/$durationS s")
            }
            val s = (System.nanoTime() - t0) / 1e6
            lats.add(infer()); starts.add(s)
        }
        val be = battery()
        val bins = OpBenchPlan.timeBins(starts.toDoubleArray(), lats.toDoubleArray())
        return JSONObject().put("duration_s", durationS).put("aborted", aborted).put("n", lats.size)
            .put("battery_start", batteryJson(b0)).put("battery_end", batteryJson(be)).put("battery_drop_pct", b0.pct - be.pct)
            .put("max_battery_temp_c", maxOf(maxBatT, be.tempC)).put("max_thermal_status", maxOf(maxThermal, thermal()))
            .put("samples", samples)
            .put("bins", JSONArray(bins.map { JSONObject().put("minute", it.index).put("n", it.n).put("p50_ms", it.p50).put("p95_ms", it.p95) }))
            .put("start_ms", JSONArray(starts)).put("latency_ms", JSONArray(lats))
    }

    private fun finish(doc: JSONObject, runTag: String): JSONObject {
        File(dir, "$runTag.json").writeText(doc.toString(1))
        File(dir, "DONE_$runTag").writeText("done")
        return doc
    }

    /**
     * htp: QNN EP with the CPU EP fallback disabled first (as [QnnLaneRuntime]); when the graph cannot be placed completely on the HTP and the
     * variant is not the strict one-shot, the session is reopened with fallback allowed and that is recorded (`htp_strict_ok = false`),
     * never silent. cpu: ORT CPU EP, 4 threads (as the app's CPU lane sessions).
     */
    private fun openOrt(file: File, v: OpBenchPlan.Variant, doc: JSONObject, placementOnly: Boolean): OrtSession {
        val env = OrtEnvironment.getEnvironment()
        if (v.backend == "cpu") {
            return OrtSession.SessionOptions().use { so ->
                so.setIntraOpNumThreads(4)
                env.createSession(file.absolutePath, so).also { doc.put("ep", "cpu").put("intra_op_threads", 4) }
            }
        }
        Os.setenv("ADSP_LIBRARY_PATH", QnnLaneRuntime.adspLibraryPath(context.applicationInfo.nativeLibraryDir), true)
        fun open(strict: Boolean, verbose: Boolean): OrtSession =
            OrtSession.SessionOptions().use { so ->
                so.addConfigEntry("session.disable_cpu_ep_fallback", if (strict) "1" else "0")
                if (verbose) {
                    so.setSessionLogLevel(OrtLoggingLevel.ORT_LOGGING_LEVEL_VERBOSE)
                    so.setSessionLogVerbosityLevel(1)
                }
                so.addQnn(QnnLaneRuntime.qnnOptions("burst"))
                env.createSession(file.absolutePath, so)
            }
        if (placementOnly) {
            // verbose ORT log (logcat tag onnxruntime) lists the node -> EP placement; the script greps it
            doc.put("ep", "qnn_htp_with_cpu_fallback_verbose")
            return open(strict = false, verbose = true)
        }
        return try {
            open(strict = true, verbose = false).also { doc.put("ep", "qnn_htp").put("htp_strict_ok", true) }
        } catch (t: Throwable) {
            doc.put("htp_strict_ok", false).put("htp_strict_error", "${t.javaClass.simpleName}: ${t.message}")
            Log.w(tag, "strict HTP failed: ${t.message}")
            open(strict = false, verbose = false).also { doc.put("ep", "qnn_htp_with_cpu_fallback") }
        }
    }

    private fun makeInputs(env: OrtEnvironment, s: OrtSession): Map<String, OnnxTensor> {
        val rnd = Random(58)
        val out = LinkedHashMap<String, OnnxTensor>()
        for ((name, ni) in s.inputInfo) {
            val ti = ni.info as TensorInfo
            val shape = OpBenchPlan.resolveShape(ti.shape)
            val n = OpBenchPlan.elementCount(ti.shape)
            out[name] = when (ti.type) {
                OnnxJavaType.UINT8 -> OnnxTensor.createTensor(env, ByteBuffer.wrap(ByteArray(n).also { rnd.nextBytes(it) }), shape, OnnxJavaType.UINT8)
                OnnxJavaType.FLOAT -> OnnxTensor.createTensor(env, java.nio.FloatBuffer.wrap(FloatArray(n) { rnd.nextFloat() }), shape)
                OnnxJavaType.INT64 -> OnnxTensor.createTensor(env, java.nio.LongBuffer.wrap(LongArray(n) { 0L }), shape)
                OnnxJavaType.INT32 -> OnnxTensor.createTensor(env, java.nio.IntBuffer.wrap(IntArray(n) { 0 }), shape)
                OnnxJavaType.FLOAT16 -> OnnxTensor.createTensor(
                    env, ByteBuffer.allocateDirect(n * 2).order(ByteOrder.nativeOrder()), shape, OnnxJavaType.FLOAT16,
                )
                else -> throw IllegalArgumentException("input $name: unsupported type ${ti.type}")
            }
        }
        return out
    }

    private fun syntheticFrame(w: Int, h: Int): Bitmap {
        val rnd = Random(58)
        val px = IntArray(w * h) { Color.rgb(rnd.nextInt(256), rnd.nextInt(256), rnd.nextInt(256)) }
        return Bitmap.createBitmap(px, w, h, Bitmap.Config.ARGB_8888)
    }
}
