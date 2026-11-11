package com.fa26ai71.litert2spike

import android.app.Activity
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.concurrent.thread

/**
 * app_fps_protocol_v1 amendment 1, spike 6: LiteRT 2.3.2 CompiledModel on the A73 (headless, adb extras).
 *  model      file name under files/ (pushed by adb run-as), e.g. yolo11n_e5_544x960_fp16.tflite
 *  accel      gpu | npu | cpu
 *  precision  default | fp16 | fp32 | fp16_fp32acc (GPU)
 *  backend    auto | opencl | gl (GPU)
 *  mode       latency (warmup + iters on a constant input) | dump (every .bin float32 input in files/<inputs> -> <out>/<name>.bin)
 * Writes files/spike/<tag>.json (+ outputs for dump), then DONE_<tag>, and finishes. Never part of the app.
 */
class SpikeActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val x = intent
        val model = x.getStringExtra("model") ?: "model.tflite"
        val accel = x.getStringExtra("accel") ?: "gpu"
        val precision = x.getStringExtra("precision") ?: "default"
        val backend = x.getStringExtra("backend") ?: "auto"
        val mode = x.getStringExtra("mode") ?: "latency"
        val warmup = x.getIntExtra("warmup", 50)
        val iters = x.getIntExtra("iters", 300)
        val inputs = x.getStringExtra("inputs") ?: "inputs"
        val tag = x.getStringExtra("tag") ?: "${model.substringBefore('.')}_${accel}_${precision}_${backend}_$mode"
        val outDir = File(filesDir, "spike").apply { mkdirs() }
        thread(name = "spike") {
            val res = JSONObject().put("tag", tag).put("model", model).put("accel", accel).put("precision", precision)
                .put("backend", backend).put("mode", mode).put("litert", "2.3.2")
            try {
                run(File(filesDir, model), accel, precision, backend, mode, warmup, iters, File(filesDir, inputs), File(outDir, tag), res)
                res.put("ok", true)
            } catch (t: Throwable) {
                Log.e("Litert2Spike", "spike failed", t)
                res.put("ok", false).put("error", "${t.javaClass.name}: ${t.message}")
            }
            File(outDir, "$tag.json").writeText(res.toString(2))
            File(outDir, "DONE_$tag").writeText("ok")
            runOnUiThread { finish() }
        }
    }

    private fun options(accel: String, precision: String, backend: String): CompiledModel.Options {
        val a = when (accel) { "npu" -> Accelerator.NPU; "cpu" -> Accelerator.CPU; else -> Accelerator.GPU }
        val o = CompiledModel.Options(a)
        if (a == Accelerator.GPU) {
            o.gpuOptions = CompiledModel.GpuOptions(
                precision = when (precision) {
                    "fp16" -> CompiledModel.GpuOptions.Precision.FP16
                    "fp32" -> CompiledModel.GpuOptions.Precision.FP32
                    "fp16_fp32acc" -> CompiledModel.GpuOptions.Precision.FP16_WITH_FP32_ACCUM
                    else -> CompiledModel.GpuOptions.Precision.DEFAULT
                },
                backend = when (backend) {
                    "opencl" -> CompiledModel.GpuOptions.Backend.OPENCL
                    "gl" -> CompiledModel.GpuOptions.Backend.OPENGL
                    else -> CompiledModel.GpuOptions.Backend.AUTOMATIC
                },
            )
        }
        return o
    }

    private fun run(
        model: File, accel: String, precision: String, backend: String, mode: String, warmup: Int, iters: Int,
        inputDir: File, outDir: File, res: JSONObject,
    ) {
        require(model.isFile) { "model missing: $model" }
        val env = Environment.create(this)
        val t0 = SystemClock.elapsedRealtimeNanos()
        val cm = CompiledModel.create(model.absolutePath, options(accel, precision, backend), env)
        res.put("create_ms", (SystemClock.elapsedRealtimeNanos() - t0) / 1e6)
        val ins = cm.createInputBuffers(0)
        val outs = cm.createOutputBuffers(0)
        res.put("n_inputs", ins.size).put("n_outputs", outs.size)
        if (mode == "dump") {
            val files = inputDir.listFiles { f -> f.name.endsWith(".bin") }?.sortedBy { it.name } ?: emptyList()
            require(files.isNotEmpty()) { "no .bin inputs in $inputDir" }
            outDir.mkdirs()
            val ms = ArrayList<Double>()
            for (f in files) {
                ins[0].writeFloat(readFloats(f))
                val s = SystemClock.elapsedRealtimeNanos()
                cm.run(ins, outs)
                ms += (SystemClock.elapsedRealtimeNanos() - s) / 1e6
                writeFloats(File(outDir, f.name), outs[0].readFloat())
            }
            res.put("n_dumped", files.size).put("run_ms", stats(ms))
        } else {
            val n = ins[0].readFloat().size
            ins[0].writeFloat(FloatArray(n) { (it % 255) / 255f })
            repeat(warmup) { cm.run(ins, outs) }
            val ms = ArrayList<Double>(iters)
            repeat(iters) {
                val s = SystemClock.elapsedRealtimeNanos()
                cm.run(ins, outs)
                ms += (SystemClock.elapsedRealtimeNanos() - s) / 1e6
            }
            val o = outs[0].readFloat()
            res.put("run_ms", stats(ms)).put("output_len", o.size).put("output_head", JSONArray(o.take(8).map { it.toDouble() }))
        }
        ins.forEach { it.close() }
        outs.forEach { it.close() }
        cm.close()
        env.close()
    }

    private fun stats(ms: List<Double>): JSONObject {
        val s = ms.sorted()
        return JSONObject().put("n", s.size).put("p50", s[s.size / 2]).put("p95", s[(s.size * 95) / 100])
            .put("mean", s.average()).put("min", s.first())
    }

    private fun readFloats(f: File): FloatArray {
        val b = ByteBuffer.wrap(f.readBytes()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        return FloatArray(b.remaining()).also { b.get(it) }
    }

    private fun writeFloats(f: File, a: FloatArray) {
        val b = ByteBuffer.allocate(a.size * 4).order(ByteOrder.LITTLE_ENDIAN)
        b.asFloatBuffer().put(a)
        f.writeBytes(b.array())
    }
}
